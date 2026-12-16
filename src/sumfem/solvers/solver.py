"""Newton solver for discrete systems, built on DOLFINx's NonlinearProblem."""

from __future__ import annotations

import itertools
import typing
from collections.abc import Iterable, Mapping, Sequence

from mpi4py import MPI

from petsc4py import PETSc

import dolfinx
import dolfinx.fem
import dolfinx.fem.petsc
import numpy as np

from .. import symbolic
from ..discrete import bcs as discrete_bcs
from ..discrete import system as discrete_system
from ..symbolic.si import si_factor

__all__ = [
    "DEFAULT_PETSC_OPTIONS",
    "FACTORIZED_ABSOLUTE_TOLERANCES",
    "FACTORIZED_PETSC_OPTIONS",
    "NEWTON_TOLERANCES",
    "CondensingSolver",
    "Solver",
    "direct_solver_options",
]

NEWTON_TOLERANCES: Mapping[np.dtype, Mapping[str, float]] = {
    np.dtype(np.float64): {"snes_rtol": 1e-10, "snes_atol": 1e-12},
    np.dtype(np.float32): {"snes_rtol": 1e-5, "snes_atol": 1e-6},
}
"""Newton's tolerances in each precision of PETSc's real type, which
:data:`DEFAULT_PETSC_OPTIONS` takes from :data:`dolfinx.default_real_type`.
The absolute tolerance is in the units of the residual, SI unless the
equations are factorized, so a problem may need its own."""

DEFAULT_PETSC_OPTIONS: Mapping[str, typing.Any] = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    **NEWTON_TOLERANCES[np.dtype(dolfinx.default_real_type)],
    "snes_error_if_not_converged": True,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "ksp_error_if_not_converged": True,
}
"""Newton's method with a direct LU solve, raising if it fails to converge.
Options passed to :class:`Solver` are applied on top. The LU package is
chosen by :func:`direct_solver_options`, unless the options name one."""

_WITHOUT_LINE_SEARCH = frozenset(
    {"ksponly", "ksptransposeonly", "newtontr", "newtontrdc"}
)
"""SNES types that use no line search, for which the default one is dropped."""

FACTORIZED_ABSOLUTE_TOLERANCES: Mapping[np.dtype, float] = {
    np.dtype(np.float64): 1e-10,
    np.dtype(np.float32): 1e-3,
}
"""Newton's absolute tolerance for factorized equations, in each precision
of PETSc's real type. Their residuals are dimensionless, of size one, and
stall at round-off some thousand machine epsilons above zero, so the
absolute tolerance is well above that."""

FACTORIZED_PETSC_OPTIONS: Mapping[str, typing.Any] = {
    "snes_stol": 0.0,
    "snes_atol": FACTORIZED_ABSOLUTE_TOLERANCES[np.dtype(dolfinx.default_real_type)],
}
"""Defaults for factorized equations, on top of :data:`DEFAULT_PETSC_OPTIONS`.

Their residuals are dimensionless, and so are the unknowns that Newton
iterates on, see :class:`Solver`, so Newton converges on the residual alone,
with the absolute tolerance of :data:`FACTORIZED_ABSOLUTE_TOLERANCES`, and
the step-size test is off."""

# Unique PETSc options prefixes for solvers created without one
_prefix_counter = itertools.count()

_CONDENSED, _REST = "condensed", "rest"
"""The names of the splits of :class:`CondensingSolver`."""

_BLOCK_TOLERANCE = 1e-12
"""The largest entry outside the diagonal blocks of the condensed unknowns'
Jacobian, relative to its largest entry, that :class:`CondensingSolver`
accepts."""


def _has_package(name: str) -> bool:
    """Whether PETSc was built with an external package, e.g. ``"mumps"``."""
    return bool(PETSc.Sys.hasExternalPackage(name))


def direct_solver_options(comm: MPI.Intracomm) -> dict[str, typing.Any]:
    """PETSc options choosing the LU package, by what PETSc was built with.

    MUMPS is preferred, with null pivot detection so that systems with a
    null space, e.g. a pure Neumann problem, can be factorized. Without it,
    SuperLU_dist is used, and in serial without either, PETSc's own LU.

    Args:
        comm: The communicator of the system to solve.

    Raises:
        RuntimeError: In parallel, if PETSc has neither MUMPS nor
            SuperLU_dist, since PETSc's own LU runs in serial only.
    """
    if _has_package("mumps"):
        return {
            "pc_factor_mat_solver_type": "mumps",
            "mat_mumps_icntl_24": 1,
            "mat_mumps_icntl_25": 0,
        }
    if _has_package("superlu_dist"):
        return {"pc_factor_mat_solver_type": "superlu_dist"}
    if comm.size == 1:
        return {"pc_factor_mat_solver_type": "petsc"}
    raise RuntimeError(
        "PETSc has neither MUMPS nor SuperLU_dist, which an LU solve on "
        f"{comm.size} processes needs. Build PETSc with one of them, or pass "
        "an iterative solver in petsc_options."
    )


def _condensation_options(comm: MPI.Intracomm) -> dict[str, typing.Any]:
    """PETSc options that eliminate the split ``"condensed"`` before an LU solve.

    The Schur complement of the split ``"rest"`` is formed from the inverse
    of each block of the condensed split's block size, and solved by LU with
    the package of :func:`direct_solver_options`, see :class:`CondensingSolver`.

    Args:
        comm: The communicator of the system to solve.

    Returns:
        The options.
    """
    lu = direct_solver_options(comm)
    return {
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "schur",
        "pc_fieldsplit_schur_fact_type": "full",
        "pc_fieldsplit_schur_precondition": "selfp",
        f"fieldsplit_{_CONDENSED}_ksp_type": "preonly",
        f"fieldsplit_{_CONDENSED}_pc_type": "pbjacobi",
        f"fieldsplit_{_REST}_ksp_type": "preonly",
        f"fieldsplit_{_REST}_pc_type": "lu",
        f"fieldsplit_{_REST}_mat_schur_complement_ainv_type": "blockdiag",
        **{f"fieldsplit_{_REST}_{key}": value for key, value in lu.items()},
    }


def _off_block_coupling(matrix: PETSc.Mat, block_size: int) -> float:
    """The largest entry outside the diagonal blocks, relative to the largest entry.

    Args:
        matrix: A square matrix, of rows in blocks of ``block_size``.
        block_size: The size of the diagonal blocks.

    Returns:
        The largest magnitude of the entries outside the diagonal blocks over
        the largest magnitude of all entries, on all processes, zero for a
        zero matrix.
    """
    offsets, columns, values = matrix.getValuesCSR()
    first = matrix.getOwnershipRange()[0]
    rows = np.repeat(np.arange(first, first + len(offsets) - 1), np.diff(offsets))
    outside = rows // block_size != columns // block_size
    magnitudes = np.abs(values)
    comm = matrix.getComm().tompi4py()
    largest = comm.allreduce(magnitudes.max(initial=0.0), MPI.MAX)
    coupling = comm.allreduce(magnitudes[outside].max(initial=0.0), MPI.MAX)
    return coupling / largest if largest > 0 else 0.0


def _set_field_splits(
    problem: dolfinx.fem.petsc.NonlinearProblem,
    system: discrete_system.System,
    field_splits: Mapping[str, Sequence[symbolic.Field]],
) -> dict[str, PETSc.IS]:
    """Give a field-split preconditioner the index sets of groups of unknowns.

    Args:
        problem: The DOLFINx problem, of the monolithic kind.
        system: The discrete system.
        field_splits: The fields of each split, by its name.

    Returns:
        The index set of each split, by its name, in global rows.

    Raises:
        ValueError: If a split's field is not an unknown of the system, or an
            unknown is in no split or in two.
    """
    unknowns = system.symbolic.unknowns
    names = [f.name for f in unknowns]
    owner: dict[str, str] = {}
    for split, fields in field_splits.items():
        for field in fields:
            if not any(field is u for u in unknowns):
                raise ValueError(
                    f"The field {field.name!r} of the split {split!r} is not an "
                    f"unknown of the system, {names}."
                )
            if field.name in owner:
                raise ValueError(
                    f"The unknown {field.name!r} is in the splits "
                    f"{owner[field.name]!r} and {split!r}."
                )
            owner[field.name] = split
    missing = [name for name in names if name not in owner]
    if missing:
        raise ValueError(f"The unknowns {missing} are in no split.")
    # The monolithic layout gives each process a contiguous range of rows,
    # with its owned degrees of freedom of each unknown in turn
    sizes = [
        f.function_space.dofmap.index_map.size_local
        * f.function_space.dofmap.index_map_bs
        for f in system.solution
    ]
    block_sizes = [f.function_space.dofmap.index_map_bs for f in system.solution]
    first = problem.x.getOwnershipRange()[0] + np.concatenate(([0], np.cumsum(sizes)))
    comm = system.discretization.comm
    splits = []
    for split, fields in field_splits.items():
        positions = [names.index(f.name) for f in fields]
        indices = np.concatenate(
            [np.arange(first[k], first[k] + sizes[k]) for k in positions]
        )
        index_set = PETSc.IS().createGeneral(
            typing.cast(typing.Any, indices.astype(PETSc.IntType)),
            comm=typing.cast(typing.Any, comm),
        )
        split_block_sizes = {block_sizes[k] for k in positions}
        if len(split_block_sizes) == 1:
            index_set.setBlockSize(split_block_sizes.pop())
        splits.append((split, index_set))
    problem.solver.getKSP().getPC().setFieldSplitIS(*splits)
    return dict(splits)


def _set_nest_splits(
    problem: dolfinx.fem.petsc.NonlinearProblem,
    system: discrete_system.System,
    field_splits: Mapping[str, Sequence[symbolic.Field]],
) -> dict[str, PETSc.IS]:
    """Replace a field-split preconditioner's splits by groups of nest blocks.

    Args:
        problem: The DOLFINx problem, of the nest kind.
        system: The discrete system.
        field_splits: The fields of each split, by its name, each unknown in
            one split.

    Returns:
        The index set of each split, by its name, in global rows.
    """
    names = [f.name for f in system.symbolic.unknowns]
    nest_rows = problem.A.getNestISs()[0]
    block_sizes = [f.function_space.dofmap.index_map_bs for f in system.solution]
    comm = system.discretization.comm
    splits = []
    for split, fields in field_splits.items():
        positions = [names.index(f.name) for f in fields]
        indices = np.concatenate([nest_rows[k].getIndices() for k in positions])
        index_set = PETSc.IS().createGeneral(
            typing.cast(typing.Any, indices.astype(PETSc.IntType)),
            comm=typing.cast(typing.Any, comm),
        )
        split_block_sizes = {block_sizes[k] for k in positions}
        if len(split_block_sizes) == 1:
            index_set.setBlockSize(split_block_sizes.pop())
        splits.append((split, index_set))
    # The Schur complement needs exactly these splits, so drop those attached
    # to the nest blocks beforehand
    pc = problem.solver.getKSP().getPC()
    pc.reset()
    pc.setFieldSplitIS(*splits)
    return dict(splits)


def _like(vector: PETSc.Vec, value: float = 0.0) -> PETSc.Vec:
    """A vector of the layout of ``vector``, ghosts and blocks included."""
    result = vector.duplicate()
    layout = vector.getAttr("_blocks")
    if layout is not None:
        result.setAttr("_blocks", layout)
    result.set(value)
    return result


def _unknown_scales(
    problem: dolfinx.fem.petsc.NonlinearProblem, scales: Sequence[float]
) -> PETSc.Vec:
    """The SI scale of its unknown on each degree of freedom.

    Args:
        problem: The problem, whose unknowns are in block order.
        scales: The SI scale of each unknown.
    """
    u = problem.u
    functions = list(u) if isinstance(u, Sequence) else [u]
    filled = []
    for function, scale in zip(functions, scales, strict=True):
        constant = dolfinx.fem.Function(function.function_space)
        constant.x.array[:] = scale
        filled.append(constant)
    result = _like(problem.b)
    dolfinx.fem.petsc.assign(filled if isinstance(u, Sequence) else filled[0], result)
    return result


def _dirichlet_row_scaling(
    problem: dolfinx.fem.petsc.NonlinearProblem,
    bcs: Sequence[dolfinx.fem.DirichletBC],
    scales: Sequence[float],
) -> PETSc.Vec:
    """One over the SI scale of its unknown on each constrained row, one on
    the others.

    The rows are found by :func:`dolfinx.fem.petsc.set_bc` itself, so any
    layout of the problem, single, blocked or nested, is covered: setting
    ``g - x0`` with ``x0 = g`` zeroes exactly the constrained rows of a
    vector of ones.

    Args:
        problem: The problem, whose unknowns are in block order.
        bcs: The Dirichlet conditions.
        scales: The SI scale of each unknown.
    """
    blocked = isinstance(problem.F, Sequence)
    if blocked:
        spaces: typing.Any = dolfinx.fem.extract_function_spaces(problem.F)
        by_block = dolfinx.fem.bcs_by_block(spaces, bcs)
    else:
        by_block = [list(bcs)]
    rows, values, free = _like(problem.b, 1.0), _like(problem.b), _like(problem.b)
    for block, scale in enumerate(scales):
        conditions: typing.Any = (
            [c if b == block else [] for b, c in enumerate(by_block)]
            if blocked
            else by_block[0]
        )
        values.set(0.0)
        dolfinx.fem.petsc.set_bc(values, conditions)
        free.set(1.0)
        dolfinx.fem.petsc.set_bc(free, conditions, x0=values)
        # One minus free is exactly one on the constrained rows of the
        # block and zero elsewhere, so the rows there go from one to 1 / X
        # without the round-off of adding 1 / X - 1 to one
        free.scale(-1.0)
        free.shift(1.0)
        rows.axpy(-1.0, free)
        rows.axpy(1.0 / scale, free)
    for work in (values, free):
        work.destroy()
    return rows


def _scale_unknowns(
    problem: dolfinx.fem.petsc.NonlinearProblem, scales: PETSc.Vec, rows: PETSc.Vec
) -> None:
    """Let Newton iterate on the unknowns divided by their scales.

    The SNES iterate is then ``x / X``, from which the residual and the
    Jacobian are assembled at ``x``. The columns of the Jacobian are
    multiplied by ``X``, and the rows of the residual and the Jacobian by
    ``rows``: DOLFINx sets a constrained row to ``x - g`` and the identity,
    in SI values, which ``rows`` divides by ``X``. The Newton update is the
    same, since the system is only scaled, but every entry is now of the
    size of the factorized equations, and so are the norms of the residual
    and of the step.
    """
    # petsc4py's type hints do not cover the callbacks the getters return
    snes: typing.Any = problem.solver
    vector, (residual, residual_args, residual_kargs) = snes.getFunction()
    matrix, preconditioner, (jacobian, jacobian_args, jacobian_kargs) = (
        snes.getJacobian()
    )
    si = _like(problem.b)

    def scaled_residual(snes_: PETSc.SNES, x: PETSc.Vec, b: PETSc.Vec) -> None:
        si.pointwiseMult(x, scales)
        residual(snes_, si, b, *residual_args, **residual_kargs)
        b.pointwiseMult(b, rows)

    def scaled_jacobian(
        snes_: PETSc.SNES, x: PETSc.Vec, J: PETSc.Mat, P: PETSc.Mat
    ) -> None:
        si.pointwiseMult(x, scales)
        jacobian(snes_, si, J, P, *jacobian_args, **jacobian_kargs)
        J.diagonalScale(L=rows, R=scales)
        if P is not None and P.handle != J.handle:
            P.diagonalScale(L=rows, R=scales)

    snes.setFunction(scaled_residual, vector)
    snes.setJacobian(scaled_jacobian, matrix, preconditioner)


class Solver:
    """Solve a :class:`~sumfem.discrete.system.System`.

    Args:
        system: The discrete system.
        bcs: Dirichlet conditions, symbolic or as DOLFINx objects. Symbolic
            conditions must be on unknowns of the system.
        petsc_options: PETSc options for the SNES solver, on top of
            :data:`~sumfem.solvers.solver.DEFAULT_PETSC_OPTIONS`, and of
            :data:`~sumfem.solvers.solver.FACTORIZED_PETSC_OPTIONS` for
            factorized equations. An LU solve without
            ``pc_factor_mat_solver_type`` gets the package of
            :func:`~sumfem.solvers.solver.direct_solver_options`.
        petsc_options_prefix: Options prefix of the PETSc objects. Defaults
            to a unique prefix.
        kind: PETSc matrix and vector kind, e.g. ``"nest"`` for field-split
            preconditioning with one split per unknown.
        field_splits: The unknowns of each split of a field-split
            preconditioner, by the split's name, in the order of the splits,
            each unknown in one split; the splits of the fields of one block
            size take that block size. ``None`` for no splits. Needs a system
            of several unknowns and the default ``kind``. See
            :class:`CondensingSolver` for an exact elimination of a split.

    Raises:
        ValueError: If a boundary condition is not on an unknown, or the
            field splits do not cover the unknowns once each, or are given
            with another ``kind`` or a single unknown.

    Symbolic boundary values are evaluated before every solve and every
    Newton iteration, so they follow parameters, time and known coefficients, as
    in Irksome's DOLFINx backend.

    For factorized equations, Newton iterates on the unknowns divided by their
    scales, in SI, and the rows of the Dirichlet conditions are divided by the
    scale of their unknown, so that the whole system is dimensionless: the
    residual, the step and every entry of the Jacobian are of size one. This
    is a two-sided diagonal scaling of the Jacobian, a form of equilibration
    (`Habera and Zilian, 2026 <https://arxiv.org/abs/2601.06535>`_, Section 4.1). The
    Newton update is the same; the norms that stop Newton are not, nor are the
    pivots of an LU factorization. The functions of the unknowns hold SI values
    before and after a solve, which must go through :meth:`solve`, not the
    :attr:`nonlinear_problem`.
    """

    _system: discrete_system.System
    """The discrete system being solved."""

    _bcs: tuple[discrete_bcs.DirichletBC, ...]
    """The symbolic Dirichlet conditions, discretized."""

    _nonlinear_problem: dolfinx.fem.petsc.NonlinearProblem
    """The DOLFINx problem holding the PETSc objects."""

    _petsc_options: dict[str, typing.Any]
    """The PETSc options of the SNES solver, with the defaults."""

    _unknown_scales: PETSc.Vec | None
    """The SI scale of its unknown on each degree of freedom, for factorized
    equations, by which Newton's iterate is divided."""

    _index_sets: dict[str, PETSc.IS]
    """The global rows of each field split, by its name, empty without splits."""

    def __init__(
        self,
        system: discrete_system.System,
        bcs: Iterable[symbolic.DirichletBC | dolfinx.fem.DirichletBC] = (),
        petsc_options: Mapping[str, typing.Any] | None = None,
        petsc_options_prefix: str | None = None,
        kind: str | None = None,
        field_splits: Mapping[str, Sequence[symbolic.Field]] | None = None,
    ):
        symbolic_system = system.symbolic
        blocked = symbolic_system.blocked
        if field_splits is not None and (kind is not None or not blocked):
            raise ValueError(
                "Field splits of groups of unknowns need a system of several "
                "unknowns and the default kind."
            )
        discretized: list[discrete_bcs.DirichletBC] = []
        dolfinx_bcs: list[dolfinx.fem.DirichletBC] = []
        for bc in bcs:
            if isinstance(bc, symbolic.DirichletBC):
                if not any(bc.field is f for f in symbolic_system.unknowns):
                    raise ValueError(
                        f"The boundary condition on {bc.field.name!r} is not on a "
                        "field this system solves for, "
                        f"{[f.name for f in symbolic_system.unknowns]}."
                    )
                discrete_bc = discrete_bcs.DirichletBC(system.discretization, bc)
                discretized.append(discrete_bc)
                dolfinx_bcs.append(discrete_bc.dolfinx_bc)
            else:
                dolfinx_bcs.append(bc)
        self._system = system
        self._bcs = tuple(discretized)
        self._dolfinx_bcs = tuple(dolfinx_bcs)
        if petsc_options_prefix is None:
            petsc_options_prefix = f"sumfem_{next(_prefix_counter)}_"
        options = {
            **DEFAULT_PETSC_OPTIONS,
            **(FACTORIZED_PETSC_OPTIONS if symbolic_system.equation_scales else {}),
            **(petsc_options or {}),
        }
        # Only a line search method reads the default line search: PETSc
        # reports it as unused otherwise
        line_search_given = "snes_linesearch_type" in (petsc_options or {})
        if options["snes_type"] in _WITHOUT_LINE_SEARCH and not line_search_given:
            options.pop("snes_linesearch_type", None)
        # Only an LU solve needs a package, which the caller may have chosen
        if (
            options.get("pc_type") == "lu"
            and "pc_factor_mat_solver_type" not in options
        ):
            options = {**direct_solver_options(system.discretization.comm), **options}
        self._petsc_options = options
        # NonlinearProblem accepts compiled forms, which its type hints do
        # not cover.
        forms: typing.Any = (system.residual, system.jacobian, system.preconditioner)
        self._nonlinear_problem = dolfinx.fem.petsc.NonlinearProblem(
            forms[0],
            list(system.solution) if blocked else system.solution[0],
            J=forms[1],
            P=forms[2],
            bcs=dolfinx_bcs,
            petsc_options_prefix=petsc_options_prefix,
            petsc_options=options,
            kind=kind,
        )
        self._index_sets = {}
        if field_splits is not None:
            self._index_sets = _set_field_splits(
                self._nonlinear_problem, system, field_splits
            )
        # Newton iterates on unknowns divided by their scales when the
        # equations are, see _scale_unknowns
        self._unknown_scales = None
        if symbolic_system.equation_scales:
            scales = [
                field.scale * si_factor(field.unit)
                for field in symbolic_system.unknowns
            ]
            problem = self._nonlinear_problem
            self._unknown_scales = _unknown_scales(problem, scales)
            rows = _dirichlet_row_scaling(problem, self._dolfinx_bcs, scales)
            _scale_unknowns(problem, self._unknown_scales, rows)
        if any(bc.expression is not None for bc in self._bcs):
            # The callback must not refer to the solver: the cycle through
            # the SNES would leave the PETSc objects to the garbage
            # collector, whose collective destroy calls then run at
            # different times on different ranks and deadlock.
            discrete_bcs_ = self._bcs
            self._nonlinear_problem.set_update(lambda _iteration: _pack(discrete_bcs_))

    @property
    def system(self) -> discrete_system.System:
        """The discrete system being solved."""
        return self._system

    @property
    def petsc_options(self) -> dict[str, typing.Any]:
        """The PETSc options of the SNES solver: the defaults and those given."""
        return dict(self._petsc_options)

    @property
    def nonlinear_problem(self) -> dolfinx.fem.petsc.NonlinearProblem:
        """The DOLFINx problem, giving access to the PETSc objects.

        For factorized equations, its SNES iterates on scaled unknowns, see
        :class:`Solver`.
        """
        return self._nonlinear_problem

    @property
    def boundary_values(
        self,
    ) -> tuple[dolfinx.fem.Function | dolfinx.fem.Constant, ...]:
        """The functions or constants holding the prescribed boundary values."""
        return tuple(bc.g for bc in self._dolfinx_bcs)

    @property
    def iterations(self) -> int:
        """Newton iterations of the last solve."""
        return int(self._nonlinear_problem.solver.getIterationNumber())

    @property
    def converged(self) -> bool:
        """Whether the last solve converged."""
        reason: typing.Any = self._nonlinear_problem.solver.getConvergedReason()
        return int(reason) > 0

    @property
    def converged_to_tolerance(self) -> bool:
        """Whether the last solve stopped at a residual or step tolerance.

        Solving again from its result then changes nothing, unlike after a
        solve stopped at its iteration count, e.g. a smoother.
        """
        reason = self._nonlinear_problem.solver.getConvergedReason()
        return reason in _AT_TOLERANCE

    def pack_bcs(self) -> None:
        """Evaluate symbolic boundary values with the current values of their inputs."""
        _pack(self._bcs)

    def solve(self) -> tuple[dolfinx.fem.Function, ...]:
        """Solve the system, starting from the current values of the unknowns.

        Returns:
            The function of each unknown, in block order, holding the
            solution in SI units.

        Raises:
            ValueError: If a parameter of the system has no value.
        """
        system = self._system
        system.discretization.check_values(system.symbolic)
        self.pack_bcs()
        problem = self._nonlinear_problem
        scales = self._unknown_scales
        if scales is None:
            problem.solve()
        else:
            u = problem.u
            dolfinx.fem.petsc.assign(u, problem.x)
            problem.x.pointwiseDivide(problem.x, scales)
            problem.solver.solve(None, problem.x)
            problem.x.pointwiseMult(problem.x, scales)
            dolfinx.fem.petsc.assign(problem.x, u)
            for function in system.solution:
                function.x.scatter_forward()
        return system.solution


class CondensingSolver(Solver):
    r"""Newton's method that eliminates unknowns local to blocks before each solve.

    With the condensed unknowns :math:`y` first, the other unknowns :math:`x`,
    and the diagonal blocks :math:`D` of :math:`A_{yy}`, of the condensed
    unknowns' block size, a Newton step solves

    .. math::
       :label: solver-condensation

       \begin{aligned}
         \begin{pmatrix} A_{yy} & A_{yx} \\ A_{xy} & A_{xx} \end{pmatrix}
         \begin{pmatrix} \delta y \\ \delta x \end{pmatrix}
           &= -\begin{pmatrix} r_y \\ r_x \end{pmatrix}
       \end{aligned}

    in two stages, with :math:`S` factorized by LU with the package of
    :func:`~sumfem.solvers.solver.direct_solver_options`:

    .. math::
       :label: solver-condensation-stages

       \begin{aligned}
         S\, \delta x &= -r_x + A_{xy} D^{-1} r_y, \qquad
         S := A_{xx} - A_{xy} D^{-1} A_{yx}, \\
         \delta y &= -D^{-1} \left( r_y + A_{yx}\, \delta x \right).
       \end{aligned}

    The stages solve the Newton step exactly if :math:`A_{yy} = D`.

    Args:
        system: The discrete system.
        condensed: The unknowns :math:`y`.
        bcs: Dirichlet conditions, as for :class:`Solver`.
        petsc_options: PETSc options on top of those of the stages.
        petsc_options_prefix: Options prefix of the PETSc objects. Defaults
            to a unique prefix.
        kind: The PETSc matrix kind: ``None`` for the monolithic layout, or
            ``"nest"``.

    Raises:
        ValueError: If ``kind`` is neither ``None`` nor ``"nest"``; if a
            condensed field is not an unknown of the system; if the condensed
            fields differ in block size or are all the unknowns; or, with
            ``kind="nest"``, if there are several condensed fields or the
            system has a preconditioner form.
    """

    _coupling_errors: list[str]
    """The messages of the couplings between blocks found while solving."""

    def __init__(
        self,
        system: discrete_system.System,
        condensed: Sequence[symbolic.Field],
        bcs: Iterable[symbolic.DirichletBC | dolfinx.fem.DirichletBC] = (),
        petsc_options: Mapping[str, typing.Any] | None = None,
        petsc_options_prefix: str | None = None,
        kind: str | None = None,
    ):
        if kind not in (None, "nest"):
            raise ValueError(
                f"The kind {kind!r} is neither the monolithic default nor 'nest'."
            )
        unknowns = system.symbolic.unknowns
        names = [f.name for f in unknowns]
        for field in condensed:
            if not any(field is u for u in unknowns):
                raise ValueError(
                    f"The condensed field {field.name!r} is not an unknown of "
                    f"the system, {names}."
                )
        block_sizes = {
            system.solution[names.index(f.name)].function_space.dofmap.index_map_bs
            for f in condensed
        }
        if len(block_sizes) != 1:
            raise ValueError(
                f"The condensed fields {[f.name for f in condensed]} differ in "
                f"block size, {sorted(block_sizes)}."
            )
        rest = [u for u in unknowns if not any(u is f for f in condensed)]
        if not rest:
            raise ValueError(
                f"The condensed fields {[f.name for f in condensed]} are all the "
                "unknowns, which leaves no system to solve."
            )
        if kind == "nest" and len(condensed) != 1:
            raise ValueError(
                f"With the nest kind, the condensed fields "
                f"{[f.name for f in condensed]} must be a single field: PETSc "
                "does not invert the diagonal blocks of a nest of several."
            )
        if kind == "nest" and system.preconditioner is not None:
            raise ValueError(
                "With the nest kind, the system must have no preconditioner "
                "form, for which DOLFINx sets field splits of its own."
            )
        options = {
            **_condensation_options(system.discretization.comm),
            **(petsc_options or {}),
        }
        splits = {_CONDENSED: list(condensed), _REST: rest}
        super().__init__(
            system,
            bcs,
            options,
            petsc_options_prefix,
            kind=kind,
            field_splits=None if kind == "nest" else splits,
        )
        if kind == "nest":
            self._index_sets = _set_nest_splits(self._nonlinear_problem, system, splits)
        self._coupling_errors: list[str] = []
        _check_condensed_blocks(
            self._nonlinear_problem,
            self._index_sets[_CONDENSED],
            block_sizes.pop(),
            [f.name for f in condensed],
            self._coupling_errors,
        )

    def solve(self) -> tuple[dolfinx.fem.Function, ...]:
        """Solve the system, starting from the current values of the unknowns.

        Returns:
            The function of each unknown, in block order, holding the
            solution in SI units.

        Raises:
            ValueError: If a parameter of the system has no value, or
                :math:`A_{yy}` has an entry outside the blocks of :math:`D`.
        """
        self._coupling_errors.clear()
        try:
            return super().solve()
        except PETSc.Error:
            if not self._coupling_errors:
                raise
            message = self._coupling_errors[-1]
        raise ValueError(message)


def _check_condensed_blocks(
    problem: dolfinx.fem.petsc.NonlinearProblem,
    index_set: PETSc.IS,
    block_size: int,
    names: list[str],
    errors: list[str],
) -> None:
    """Check each Jacobian for couplings between the blocks of condensed unknowns.

    If an entry of the condensed unknowns' block outside its diagonal blocks
    exceeds :data:`_BLOCK_TOLERANCE` of its largest entry, the callback
    appends the error's message to ``errors`` and stops Newton, for the
    solver to raise. The callback holds neither the message nor the solver
    in its frame, so that the traceback keeps no problem alive.

    Args:
        problem: The DOLFINx problem, whose Jacobian callback is wrapped.
        index_set: The global rows of the condensed unknowns.
        block_size: The size of their blocks.
        names: The names of the condensed unknowns, for the error.
        errors: The messages of the errors found.
    """
    # petsc4py's type hints do not cover the callbacks the getters return
    snes: typing.Any = problem.solver
    matrix, preconditioner, (jacobian, jacobian_args, jacobian_kargs) = (
        snes.getJacobian()
    )

    def checked_jacobian(
        snes_: PETSc.SNES, x: PETSc.Vec, J: PETSc.Mat, P: PETSc.Mat
    ) -> None:
        jacobian(snes_, x, J, P, *jacobian_args, **jacobian_kargs)
        # The field split is built from the preconditioner's matrix
        block = (J if P is None else P).createSubMatrix(index_set, index_set)
        coupling = _off_block_coupling(block, block_size)
        block.destroy()
        if coupling > _BLOCK_TOLERANCE:
            errors.append(
                f"The equations of the condensed unknowns {names} couple their "
                f"blocks of size {block_size}: an entry outside the blocks is "
                f"{coupling:.1e} of the largest, so the elimination is not exact."
            )
            raise RuntimeError("The condensed unknowns couple their blocks.")

    snes.setJacobian(checked_jacobian, matrix, preconditioner)


_AT_TOLERANCE = {
    PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS,
    PETSc.SNES.ConvergedReason.CONVERGED_FNORM_RELATIVE,
    PETSc.SNES.ConvergedReason.CONVERGED_SNORM_RELATIVE,
}


def _pack(bcs: typing.Iterable[discrete_bcs.DirichletBC]) -> None:
    """Evaluate the symbolic values of boundary conditions."""
    for bc in bcs:
        bc.pack()
