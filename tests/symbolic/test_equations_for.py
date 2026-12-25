"""Selecting the equations of some fields from a residual.

The selection of a model is compared with the equations written in plain UFL,
with the other fields as data. The selections of all fields sum to the
model, and solving them in turn converges to the solution of the model.
"""

import numpy as np
import pytest
import ufl

from sumfem.discrete import DomainMaps, discretize
from sumfem.error_handling import ComponentError
from sumfem.models import Diffusion, RateReaction, Source
from sumfem.solvers import Solver
from sumfem.symbolic import Domain, Field, Functional, UFLResidual

DOMAIN = "box"
"""The name of the symbolic domain of both formulations, see ``compare``."""

CELLS = ["triangle", "tetrahedron"]
"""The cell types each comparison runs on."""


def create_first_equation(a, b, v, du=None):
    """The equation of ``a`` of a coupled pair, with cell and facet terms.

    Args:
        a: The first unknown.
        b: The second unknown.
        v: The test function of ``a``.
        du: The trial function of ``a``. Without it, the residual.

    Returns:
        The residual, or, with ``du``, its hand-written Jacobian in ``a``,
        which drops the conditional term.
    """
    F = (1 + b**2) * ufl.inner(ufl.grad(a), ufl.grad(v)) * ufl.dx + a * b * v * ufl.dx
    F += ufl.jump(a) * ufl.jump(v) * ufl.dS
    if du is not None:
        return ufl.derivative(F, a, du)
    return F + ufl.conditional(ufl.gt(b, 1), a, b) * v * ufl.dx


def create_second_equation(a, b, v):
    """The equation of ``b`` of a coupled pair, with cell and facet terms.

    Args:
        a: The first unknown.
        b: The second unknown.
        v: The test function of ``b``.

    Returns:
        The residual.
    """
    F = ufl.inner(ufl.grad(b), ufl.grad(v)) * ufl.dx - a * b * v * ufl.dx
    return F + ufl.avg(a) * ufl.jump(v) * ufl.dS


def create_pair(cell, ufl_functionspace, jacobian):
    """The coupled pair as a model on a mixed space, and its fields.

    Args:
        cell: The cell type.
        ufl_functionspace: The factory of plain UFL meshes and spaces.
        jacobian: Give the model a hand-written Jacobian, with the blocks of
            both equations in both unknowns.

    Returns:
        The model, and its fields of ``a`` and ``b``.
    """
    mesh, V = ufl_functionspace(cell)
    W = ufl.MixedFunctionSpace(V, V)
    a, b = ufl.Coefficient(V), ufl.Coefficient(V)
    va, vb = ufl.TestFunctions(W)
    F = create_first_equation(a, b, va) + create_second_equation(a, b, vb)
    J = None
    if jacobian:
        dua, dub = ufl.TrialFunctions(W)
        # The block of the first equation in b, which the selection drops
        J = create_first_equation(a, b, va, dua) + a * dub * va * ufl.dx
        J += ufl.derivative(create_second_equation(a, b, vb), [a, b], [dua, dub])
    model = UFLResidual(
        "model", F, [a, b], jacobian=J, names={DOMAIN: mesh, "a": a, "b": b}
    )
    return model, model.unknowns


@pytest.mark.parametrize("jacobian", [False, True])
@pytest.mark.parametrize("cell", CELLS)
def test_selection_is_the_equation_in_plain_ufl(
    cell, jacobian, ufl_functionspace, box, compare
):
    """The equation of ``a`` selected from the pair is its plain form with
    ``b`` as data. A hand-written Jacobian keeps its block in ``a``.
    """
    model, (a, b) = create_pair(cell, ufl_functionspace, jacobian)

    mesh, V = ufl_functionspace(cell)
    ah, bh, v = ufl.Coefficient(V), ufl.Coefficient(V), ufl.TestFunction(V)
    F = create_first_equation(ah, bh, v)
    J = create_first_equation(ah, bh, v, ufl.TrialFunction(V)) if jacobian else None
    plain = UFLResidual("plain", F, ah, jacobian=J, names={DOMAIN: mesh, "b": bh})
    data = plain.known_coefficients["plain.b"]

    compare(plain, [plain.field, data], model.equations_for([a]), [a, b], box(cell))


@pytest.mark.parametrize("cell", CELLS)
def test_selection_of_a_functional(cell, ufl_functionspace, box, compare):
    """The variation of an energy in ``a``, selected from its variation in
    both fields or taken from the energy, is the derivative in plain UFL with
    ``b`` as data.
    """
    domain = Domain(DOMAIN, cell)
    a = Field("a", domain, ("Lagrange", 1))
    b = Field("b", domain, ("Lagrange", 1))

    def create_energy(a, b):
        gradients = (1 + b**2) * ufl.inner(ufl.grad(a), ufl.grad(a))
        return (gradients / 2 + ufl.inner(ufl.grad(b), ufl.grad(b)) + a**2 * b) * ufl.dx

    class Energy(Functional):
        """The energy of the pair."""

        def functional(self):
            return create_energy(a, b)

    energy = Energy("energy")
    model = energy.to_residual([a, b])

    mesh, V = ufl_functionspace(cell)
    ah, bh = ufl.Coefficient(V), ufl.Coefficient(V)
    F = ufl.derivative(create_energy(ah, bh), ah, ufl.TestFunction(V))
    plain = UFLResidual("plain", F, ah, names={DOMAIN: mesh, "b": bh})
    data = plain.known_coefficients["plain.b"]

    compare(plain, [plain.field, data], model.equations_for([a]), [a, b], box(cell))
    compare(plain, [plain.field, data], energy.equations_for([a]), [a, b], box(cell))


def create_reaction_diffusion(domain):
    """Two species that diffuse and react, ``a <-> b``, with a source of ``a``.

    Args:
        domain: The domain of the species.

    Returns:
        The model, and the fields of ``a`` and ``b``.
    """
    a = Field("a", domain, ("Lagrange", 1))
    b = Field("b", domain, ("Lagrange", 1))
    model = (
        Diffusion("diffusion_a", a, 1.0)
        + Diffusion("diffusion_b", b, 1.0 + a**2)
        + RateReaction("reaction", {a: 1}, {b: 1}, rate=a - 0.5 * b)
        + RateReaction("decay", {b: 1}, {}, rate=b)
        + Source("source", a, 1.0)
    )
    return model, a, b


@pytest.mark.parametrize("cell", CELLS)
def test_selections_sum_to_the_model(cell, box, same_assembly):
    """The selections of each field sum to the model: the summands keep their
    terms in each equation, and the derived Jacobian has all blocks again.
    """
    model, a, b = create_reaction_diffusion(Domain(DOMAIN, cell))
    first, second = model.equations_for([a]), model.equations_for([b])
    assert [m.name for m in first.components] == [
        "diffusion_a",
        "reaction",
        "source",
    ]
    assert [m.name for m in second.components] == [
        "diffusion_b",
        "reaction",
        "decay",
    ]
    assert first.equations == (a,) and first.fields == (a, b)
    assert model.equations_for([a, b]).equations == (a, b)

    summed = first + second
    disc = discretize([model, summed], DomainMaps({DOMAIN: box(cell)}))
    rng = np.random.default_rng(seed=disc.comm.rank)
    for field in (a, b):
        function = disc.function(field)
        function.x.array[:] = rng.uniform(0.5, 1.5, function.x.array.size)
        function.x.scatter_forward()
    same_assembly(disc[model], disc[summed])


def test_selection_errors():
    """A selection needs a field, and an equation for each field given."""
    model, a, b = create_reaction_diffusion(Domain(DOMAIN, "triangle"))
    c = Field("c", a.domain, ("Lagrange", 1))
    with pytest.raises(ComponentError, match="at least one field"):
        model.equations_for([])
    with pytest.raises(ComponentError, match="at least one field"):
        model.to_jacobian().equations_for([])
    with pytest.raises(ComponentError, match=r"no equation for \['c'\]"):
        model.equations_for([a, c])


def test_segregated_solve_reaches_the_coupled_solution(box):
    """Solving for ``a`` with ``b`` fixed, then for ``b`` with ``a`` fixed,
    converges to the solution of the coupled model.
    """
    model, a, b = create_reaction_diffusion(Domain(DOMAIN, "triangle"))
    stages = [model.equations_for([a]), model.equations_for([b])]
    disc = discretize([model, *stages], DomainMaps({DOMAIN: box("triangle", 8)}))
    Solver(disc[model]).solve()
    coupled = [disc.function(f).x.array.copy() for f in (a, b)]

    for f in (a, b):
        disc.function(f).x.array[:] = 0.0
    solvers = [Solver(disc[stage]) for stage in stages]
    for _ in range(100):
        previous = [disc.function(f).x.array.copy() for f in (a, b)]
        for solver in solvers:
            solver.solve()
        change = max(
            np.max(np.abs(disc.function(f).x.array - old))
            for f, old in zip((a, b), previous)
        )
        if disc.comm.allreduce(change, op=max) < 1e-12:
            break
    else:
        pytest.fail("The segregated solve did not converge.")
    for f, expected in zip((a, b), coupled):
        np.testing.assert_allclose(disc.function(f).x.array, expected, atol=1e-10)


def test_jacobian_selection_drops_empty_summands():
    """A summand without rows or columns in the fields drops out of the
    selected Jacobian, which is a zero form only when every summand does.
    """
    domain = Domain(DOMAIN, "triangle")
    a = Field("a", domain, ("Lagrange", 1))
    b = Field("b", domain, ("Lagrange", 1))
    rows_of_a = Diffusion("rows_of_a", a, 1.0).to_jacobian()
    rows_of_b = Diffusion("rows_of_b", b, 1.0).to_jacobian()
    columns_of_b = Diffusion("columns_of_b", a, 1.0 + b**2).to_jacobian([b])

    selected = (rows_of_a + rows_of_b + columns_of_b).equations_for([a])
    assert [m.name for m in selected.components] == ["rows_of_a"]

    zero = (rows_of_b + columns_of_b).equations_for([a])
    assert isinstance(zero.form, ufl.ZeroBaseForm)
    assert zero.form.arguments() == (a.v, a.du)
