"""Output and archived metadata of simulations."""

import json
import pathlib

from mpi4py import MPI

import dolfinx.mesh
import numpy as np
import pytest
import sympy.physics.units as syu
import ufl

from sumfem import models
from sumfem.discrete import DomainMaps, MeshData, discretize
from sumfem.solvers import BDF, CondensingSolver, Output, Simulation, Solver
from sumfem.symbolic import (
    Clock,
    DirichletBC,
    Domain,
    Field,
    Parameter,
    Residual,
    UnitError,
)


def shared_directory(tmp_path: pathlib.Path) -> pathlib.Path:
    """One directory for all processes, which write output collectively."""
    return pathlib.Path(MPI.COMM_WORLD.bcast(str(tmp_path), root=0))


def test_output_and_metadata(toy, square, tmp_path):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1), unit=syu.K)
    mean = Field("mean", domain, "Real")
    target = Parameter("target", domain, default=0.25, unit=syu.K, doc="Mean of c")

    class MeanConstraint(Residual):
        """Fix the mean of c with a Lagrange multiplier."""

        def residual(self):
            dx = domain.dx()
            return mean * c.v * dx + (c - target) * mean.v * dx

    model = (
        toy.Accumulation("dc", c)
        + toy.Diffusion("d", c)
        + toy.Source("s", c, f=1.0)
        + MeanConstraint("m")
    )
    directory = shared_directory(tmp_path) / "run"
    disc = discretize([], DomainMaps({"cell": square()}))
    clock = Clock(domain, dt=0.5)
    output = Output(directory)
    Simulation(disc, model, clock=clock, scheme=BDF(1), output=output).run(num_steps=2)
    MPI.COMM_WORLD.barrier()

    assert (directory / "c.bp").is_dir()
    scalars = np.loadtxt(directory / "real_fields.csv", delimiter=",", skiprows=1)
    # The initial values and both steps
    np.testing.assert_allclose(scalars[:, 0], [0.0, 0.5, 1.0])
    assert scalars[-1, 1] == float(disc.fields["mean"].x.array[0])

    metadata = json.loads((directory / "metadata.json").read_text())
    assert {"dolfinx", "ufl", "sumfem", "python"} <= set(metadata["versions"])
    assert metadata["parameters"]["target"] == {
        "value": 0.25,
        "unit": "kelvin",
        "doc": "Mean of c",
    }
    assert metadata["parameters"]["d.k"]["value"] == 1.0
    assert metadata["model"]["unknowns"] == ["c", "mean"]
    assert metadata["model"]["summands"] == ["dc", "d", "s", "m"]
    assert metadata["time"] == {
        "t0": 0.0,
        "dt": 0.5,
        "scheme": {"type": "BDF", "order": 1},
        "time_scale": 0.5,
    }
    assert metadata["meshes"]["cell"]["cell_type"] == "triangle"


def test_output_stays_open_across_runs(toy, square, sides, tmp_path):
    """Runs in parts, with a change of step, write one output until closed."""
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1))
    mean = Field("mean", domain, "Real")

    class MeanOf(Residual):
        """The mean of c, as a Real field."""

        def residual(self):
            return (mean - c) * mean.v * domain.dx()

    model = toy.Accumulation("dc", c) + toy.Diffusion("d", c) + MeanOf("m")
    directory = shared_directory(tmp_path) / "parts"
    disc = discretize([], DomainMaps({"cell": square()}))
    clock = Clock(domain, dt=0.5)
    bcs = [DirichletBC(c, sides, 1.0)]
    with Simulation(
        disc, model, bcs, clock=clock, scheme=BDF(2), output=Output(directory)
    ) as simulation:
        simulation.run(num_steps=2)
        # The real fields so far are written after every run
        MPI.COMM_WORLD.barrier()
        rows = np.loadtxt(directory / "real_fields.csv", delimiter=",", skiprows=1)
        np.testing.assert_allclose(rows[:, 0], [0.0, 0.5, 1.0])
        disc.set({clock.dt: 0.25})
        simulation.run(num_steps=2)
    MPI.COMM_WORLD.barrier()
    rows = np.loadtxt(directory / "real_fields.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(rows[:, 0], [0.0, 0.5, 1.0, 1.25, 1.5])
    adios2 = pytest.importorskip("adios2")
    with adios2.FileReader(str(directory / "c.bp")) as reader:
        assert reader.num_steps() == 5


def test_output_writes_only_the_chosen_fields(toy, square, sides, tmp_path):
    domain = Domain("cell", "triangle")
    a = Field("a", domain, ("Lagrange", 1))
    b = Field("b", domain, ("Lagrange", 1))
    model = (
        toy.Diffusion("da", a)
        + toy.Source("sa", a, f=1.0)
        + toy.Diffusion("db", b)
        + toy.Source("sb", b, f=a)
    )
    directory = shared_directory(tmp_path) / "chosen"
    disc = discretize([], DomainMaps({"cell": square()}))
    bcs = [DirichletBC(a, sides, 0.0), DirichletBC(b, sides, 0.0)]
    output = Output(directory, fields=("b",))
    clock = Clock(domain, dt=1.0)
    Simulation(disc, model, bcs, clock=clock, output=output).run(num_steps=1)
    MPI.COMM_WORLD.barrier()
    assert (directory / "b.bp").is_dir()
    assert not (directory / "a.bp").exists()


def test_simulation_checks_units_on_request(toy, square, sides):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1))
    # A dimensionless source against a Laplacian, per square metre
    model = toy.Diffusion("d", c) + toy.Source("s", c, f=1.0)
    bcs = [DirichletBC(c, sides, 0.0)]
    clock = Clock(domain, dt=1.0)
    Simulation(discretize([], DomainMaps({"cell": square()})), model, bcs, clock=clock)
    with pytest.raises(UnitError, match="equation for 'c'"):
        Simulation(
            discretize([], DomainMaps({"cell": square()})),
            model,
            bcs,
            clock=clock,
            check_units=True,
        )


def create_transient_corrected_scheme():
    """Create a transient corrected two-point scheme on a warped square.

    The least-squares gradient ``G`` of the cell values ``u`` corrects the
    two-point fluxes on the facets that are not orthogonal to the segments
    between the centroids. The coefficients have units, so that the
    equations can be factorized.

    Returns:
        The model, its two unknowns, and the domain maps.
    """
    mesh = dolfinx.mesh.create_unit_square(
        MPI.COMM_WORLD, 6, 6, diagonal=dolfinx.mesh.DiagonalType.crossed
    )
    points = mesh.geometry.x
    points[:, 0] += (
        0.05 * np.sin(2 * np.pi * points[:, 0]) ** 2 * np.sin(np.pi * points[:, 1])
    )
    marked = MeshData.from_locators(
        mesh, {1: {"Boundary": lambda x: np.full(x.shape[1], True)}}, boundary=True
    )
    square = Domain.from_mesh("square", mesh)
    x = ufl.SpatialCoordinate(square)
    u = Field("u", square, ("DG", 0), unit=syu.K)
    G = Field("G", square, ("DG", 0, (2,)), unit=syu.K / syu.m)
    length = Parameter("length", square, default=1.0, unit=syu.m)
    kappa = Parameter("kappa", square, default=0.1, unit=syu.m**2 / syu.s)
    rate = Parameter("rate", square, default=1.0, unit=syu.K / syu.s)
    g = Parameter("g", square, default=0.5, unit=syu.K)
    centroids = square.centroids
    misfit = models.LeastSquaresMisfit(
        "fit", G, u, centroids
    ) + models.LeastSquaresDirichletMisfit("fit_boundary", G, u, centroids, g)
    model = (
        models.Accumulation("accumulation", u)
        + models.Source("source", u, rate * ufl.sin(3 * x[0] / length))
        + models.TwoPointFlux("two_point", u, kappa)
        + models.TwoPointDirichlet("two_point_boundary", u, kappa, g)
        + models.NonOrthogonalCorrection("correction", u, G, kappa, centroids)
        + models.NonOrthogonalDirichletCorrection(
            "correction_boundary", u, G, kappa, centroids
        )
        + misfit.to_residual([G])
    )
    return model, u, G, DomainMaps({square: marked})


@pytest.mark.parametrize("factorize_equations", [False, True])
def test_condensing_the_gradients_takes_the_same_steps(factorize_equations, tmp_path):
    """Condensing the least-squares gradients eliminates them exactly, so the
    steps of the simulation are those of LU on the whole system, and the
    metadata records the condensation."""
    model, u, G, maps = create_transient_corrected_scheme()
    directory = shared_directory(tmp_path)
    solutions, solvers = [], []
    for condensed in ((), (G,)):
        disc = discretize([], maps)
        clock = Clock(u.domain, dt=0.1)
        simulation = Simulation(
            disc,
            model,
            clock=clock,
            scheme=BDF(2),
            factorize_equations=factorize_equations,
            condensed=condensed,
            output=Output(directory / f"condensed_{len(condensed)}", fields=("u",)),
        )
        with simulation:
            simulation.run(num_steps=3)
        solvers.append(simulation.solver)
        solutions.append([disc.function(f).x.array.copy() for f in (u, G)])
    assert type(solvers[0]) is Solver
    assert type(solvers[1]) is CondensingSolver
    for got, expected in zip(solutions[1], solutions[0], strict=True):
        assert np.allclose(
            got, expected, rtol=1e-10, atol=1e-12 * np.abs(expected).max()
        )

    MPI.COMM_WORLD.barrier()
    metadata = json.loads((directory / "condensed_1" / "metadata.json").read_text())
    assert metadata["model"]["condensed"] == ["G"]
    assert metadata["petsc_options"]["pc_type"] == "fieldsplit"
    plain = json.loads((directory / "condensed_0" / "metadata.json").read_text())
    assert plain["model"]["condensed"] == []
    assert plain["petsc_options"]["pc_type"] == "lu"


def test_field_splits_reach_the_solver(tmp_path):
    """A field-split preconditioner with LU on each split makes GMRES solve
    each step to its tolerance, so the steps are those of LU on the whole
    system, and the metadata records the splits."""
    model, u, G, maps = create_transient_corrected_scheme()
    directory = shared_directory(tmp_path)
    iterative = {
        "ksp_type": "gmres",
        "ksp_rtol": 1e-13,
        "ksp_atol": 0.0,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "multiplicative",
        "fieldsplit_values_pc_type": "lu",
        "fieldsplit_gradient_pc_type": "lu",
    }
    splits = {"values": [u], "gradient": [G]}
    solutions = []
    for name, options, field_splits in (
        ("lu", None, None),
        ("split", iterative, splits),
    ):
        disc = discretize([], maps)
        simulation = Simulation(
            disc,
            model,
            clock=Clock(u.domain, dt=0.1),
            scheme=BDF(2),
            petsc_options=options,
            field_splits=field_splits,
            output=Output(directory / name, fields=("u",)),
        )
        with simulation:
            simulation.run(num_steps=3)
        solutions.append([disc.function(f).x.array.copy() for f in (u, G)])
    for got, expected in zip(solutions[1], solutions[0], strict=True):
        assert np.allclose(
            got, expected, rtol=1e-10, atol=1e-12 * np.abs(expected).max()
        )

    MPI.COMM_WORLD.barrier()
    metadata = json.loads((directory / "split" / "metadata.json").read_text())
    assert metadata["model"]["field_splits"] == {"values": ["u"], "gradient": ["G"]}
    plain = json.loads((directory / "lu" / "metadata.json").read_text())
    assert plain["model"]["field_splits"] is None

    with pytest.raises(ValueError, match="no other splits"):
        Simulation(
            discretize([], maps),
            model,
            clock=Clock(u.domain, dt=0.1),
            scheme=BDF(2),
            condensed=[G],
            field_splits=splits,
        )


def test_run_until_stops_when_the_criterion_holds(toy, square, sides):
    """A run stops at the first step where the criterion holds, or raises."""
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1))
    model = toy.Accumulation("dc", c) + toy.Diffusion("d", c)
    disc = discretize([], DomainMaps({"cell": square()}))
    clock = Clock(domain)
    bcs = [DirichletBC(c, sides, 1.0)]
    calls = []

    def third_step(t: float, step: int) -> bool:
        calls.append((t, step))
        return step == 3

    with Simulation(disc, model, bcs, clock=clock, scheme=BDF(1)) as simulation:
        steps = [0.1, 0.2, 0.4, 0.8]
        assert simulation.run_until(third_step, steps) == 3
        np.testing.assert_allclose(calls, [(0.1, 1), (0.3, 2), (0.7, 3)])
        assert float(disc.value(clock.t)) == pytest.approx(0.7)
        assert float(disc.value(clock.dt)) == pytest.approx(0.4)
        # The steps run out before the criterion holds again
        with pytest.raises(RuntimeError, match="does not hold after the 2 steps"):
            simulation.run_until(lambda t, step: False, [0.5, 0.5])
        assert float(disc.value(clock.t)) == pytest.approx(1.7)
        assert simulation.steps_taken == 5
