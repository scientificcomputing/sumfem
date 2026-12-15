"""Binding systems to meshes and solving them."""

from mpi4py import MPI

import dolfinx
import dolfinx.fem
import dolfinx.mesh
import numpy as np
import pytest
import sympy.physics.units as syu
import ufl

from sumfem.discrete import DomainMaps, MeshData, counterpart, discretize
from sumfem.models import Source
from sumfem.post_processing import error, norm
from sumfem.solvers import Solver
from sumfem.symbolic import (
    DirichletBC,
    Domain,
    Field,
    Parameter,
    Residual,
    Subdomain,
    SystemBuildError,
    UnitError,
    build_system,
)


def quadratic(x):
    """1 + x^2 + 2 y^2, with Laplacian 6, exact in degree-2 spaces."""
    return 1 + x[0] ** 2 + 2 * x[1] ** 2


def integral(function):
    mesh = function.function_space.mesh
    local = dolfinx.fem.assemble_scalar(dolfinx.fem.form(function * ufl.dx))
    return mesh.comm.allreduce(local, op=MPI.SUM)


@pytest.mark.parametrize("cell", ["triangle", "quadrilateral"])
def test_poisson_from_a_sum_of_models_is_exact(toy, square, sides, cell):
    domain = Domain("cell", cell)
    c = Field("c", domain, ("Lagrange", 2))
    model = toy.Diffusion("diffusion", c) + toy.Source("source", c, f=-6.0)
    disc = discretize([model], DomainMaps({"cell": square(cell)}))
    solver = Solver(disc[model], [DirichletBC(c, sides, quadratic)])
    (solution,) = solver.solve()
    assert solution is disc.fields["c"]
    assert error(solution, quadratic) < 1e-10


def test_fields_with_the_same_element_keep_their_own_conditions(toy, square, sides):
    # Both fields share element and mesh. Their conditions must not mix.
    domain = Domain("cell", "triangle")
    a = Field("a", domain, ("Lagrange", 2))
    b = Field("b", domain, ("Lagrange", 2))
    model = (
        toy.Diffusion("da", a)
        + toy.Source("sa", a, f=-6.0)
        + toy.Diffusion("db", b)
        + toy.Source("sb", b, f=-12.0)
    )
    disc = discretize([model], DomainMaps({"cell": square()}))
    bcs = [
        DirichletBC(a, sides, quadratic),
        DirichletBC(b, sides, lambda x: 2 * quadratic(x)),
    ]
    sol_a, sol_b = Solver(disc[model], bcs).solve()
    assert disc.function_space(a) is not disc.function_space(b)
    assert error(sol_a, quadratic) < 1e-10
    assert error(sol_b, lambda x: 2 * quadratic(x)) < 1e-10


def test_fields_on_disjoint_submeshes(toy):
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    tdim = mesh.topology.dim
    left_cells = dolfinx.mesh.locate_entities(mesh, tdim, lambda x: x[0] <= 0.5 + 1e-10)
    right_cells = dolfinx.mesh.locate_entities(
        mesh, tdim, lambda x: x[0] >= 0.5 - 1e-10
    )
    meshes = {}
    for name, cells in (("left", left_cells), ("right", right_cells)):
        submesh = dolfinx.mesh.create_submesh(mesh, tdim, cells)[0]
        meshes[name] = MeshData.from_locators(
            submesh,
            {tdim - 1: {"Boundary": lambda x: np.full(x.shape[1], True)}},
            boundary=True,
        )
    left, right = Domain("left", "triangle"), Domain("right", "triangle")
    a = Field("a", left, ("Lagrange", 2))
    b = Field("b", right, ("Lagrange", 3))
    model = (
        toy.Diffusion("da", a)
        + toy.Source("sa", a, f=-6.0)
        + toy.Diffusion("db", b)
        + toy.Source("sb", b, f=-6.0)
    )
    disc = discretize([model], DomainMaps(meshes))
    bcs = [DirichletBC(a, "Boundary", quadratic), DirichletBC(b, "Boundary", quadratic)]
    sol_a, sol_b = Solver(disc[model], bcs).solve()
    assert error(sol_a, quadratic) < 1e-10
    assert error(sol_b, quadratic) < 1e-10


def test_parameters_change_without_recompiling(toy, square, sides, monkeypatch):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1))
    model = toy.Diffusion("diffusion", c) + toy.Source("source", c, f=1.0)
    system = build_system(model)
    disc = discretize([system], DomainMaps({"cell": square()}))
    solver = Solver(disc[system], [DirichletBC(c, sides, 0.0)])
    (solution,) = solver.solve()
    unit_k = solution.x.array.copy()
    disc.set({"diffusion.k": 2.0})
    solver.solve()
    np.testing.assert_allclose(solution.x.array, unit_k / 2, atol=1e-13)
    # The parameter is a Real-space function, the same on every process
    values = solution.function_space.mesh.comm.allgather(disc.value("diffusion.k"))
    assert all(v == 2.0 for v in values)

    # Binding the system again, even to another discretization, reuses the
    # compiled forms
    compiled = []
    original = dolfinx.fem.compile_form
    monkeypatch.setattr(
        dolfinx.fem,
        "compile_form",
        lambda *a, **k: compiled.append(1) or original(*a, **k),
    )
    (discretize([system], DomainMaps({"cell": square()})))[system]
    assert compiled == []


def test_parameters_without_value_are_reported(toy, square, sides):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1))
    f = Parameter("f", domain)
    model = toy.Diffusion("d", c) + toy.Source("s", c, f=f)
    disc = discretize([model], DomainMaps({"cell": square()}))
    solver = Solver(disc[model], [DirichletBC(c, sides, 0.0)])
    assert not disc.has_value(f)
    with pytest.raises(ValueError, match=r"\['f'\] have no value"):
        solver.solve()
    disc.set({f: 1.0})
    solver.solve()


def test_values_are_stored_in_si_units(toy, square, sides):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1), unit=syu.mol / syu.liter)
    length = Parameter("length", domain, default=5.0, unit=syu.cm)
    disc = discretize([c, length], DomainMaps({"cell": square()}))
    np.testing.assert_allclose(disc[length].x.array, 0.05)
    assert disc.value(length) == pytest.approx(5.0)
    disc.set({length: 3 * syu.mm})
    assert disc.value(length) == pytest.approx(0.3)
    np.testing.assert_allclose(disc[length].x.array, 0.003)
    with pytest.raises(ValueError, match="dimension"):
        disc.set({length: 3 * syu.second})
    # Field values are given in the field's unit, mol/L, and stored in mol/m^3
    disc.set({c: 2.0})
    np.testing.assert_allclose(disc.fields["c"].x.array, 2000.0)
    bc = disc[DirichletBC(c, sides, 1.5)]
    np.testing.assert_allclose(bc.function.x.array, 1500.0)


def test_marked_integrals_use_the_named_cells(square):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("DG", 0))

    class IndicatorProjection(Residual):
        def residual(self):
            return c * c.v * domain.dx() - c.v * domain.dx("LeftHalf")

    projection = IndicatorProjection("p")
    disc = discretize([projection], DomainMaps({"cell": square()}))
    (solution,) = Solver(disc[projection]).solve()
    assert integral(solution) == pytest.approx(0.5)


def test_markers_from_gmsh_physical_groups(toy):
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        if MPI.COMM_WORLD.rank == 0:
            gmsh.model.add("rectangle")
            surface = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
            gmsh.model.occ.synchronize()
            left = [
                tag
                for dim, tag in gmsh.model.getBoundary([(2, surface)], oriented=False)
                if np.isclose(gmsh.model.occ.getCenterOfMass(dim, tag)[0], 0.0)
            ]
            gmsh.model.addPhysicalGroup(2, [surface], name="Domain")
            gmsh.model.addPhysicalGroup(1, left, name="Inlet")
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.25)
            gmsh.model.mesh.generate(2)
        data = dolfinx.io.gmsh.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2)
    finally:
        gmsh.finalize()
    marked = MeshData.from_gmsh(data)
    assert set(marked.markers[1]) == {"Inlet"} and set(marked.markers[2]) == {"Domain"}

    # gmsh meshes use equispaced coordinate elements, unlike the domain default
    with pytest.raises(ValueError, match="lagrange_variant"):
        DomainMaps({"cell": marked}).mesh(Domain("cell", "triangle"))
    domain = Domain.from_mesh("cell", marked.mesh)
    equispaced = Domain("other", "triangle", lagrange_variant="equispaced")
    assert domain.ufl_coordinate_element() == equispaced.ufl_coordinate_element()
    c = Field("c", domain, ("Lagrange", 1))
    diffusion = toy.Diffusion("d", c)
    disc = discretize([diffusion], DomainMaps({domain: marked}))
    # c = 1 on the inlet with no flux elsewhere gives c = 1 everywhere
    (solution,) = Solver(disc[diffusion], [DirichletBC(c, "Inlet", 1.0)]).solve()
    np.testing.assert_allclose(solution.x.array, 1.0, atol=1e-10)


def test_runtime_boundary_values_follow_parameters(toy, square, sides):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 2))
    g = Parameter("g", domain, default=1.0)
    x = ufl.SpatialCoordinate(domain)
    model = toy.Diffusion("d", c) + toy.Source("s", c, f=-6.0 * g)
    disc = discretize([model], DomainMaps({"cell": square()}))
    solver = Solver(disc[model], [DirichletBC(c, sides, g * quadratic(x))])
    (solution,) = solver.solve()
    assert error(solution, quadratic) < 1e-10
    # The boundary value is evaluated again before the next solve
    disc.set({g: 3.0})
    solver.solve()
    assert error(solution, lambda x: 3 * quadratic(x)) < 1e-10


def test_expression_evaluates_symbolic_expressions(square):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1))
    scale = Parameter("scale", domain, default=2.0)
    x = ufl.SpatialCoordinate(domain)
    disc = discretize([scale * c + x[0]], DomainMaps({"cell": square()}))
    disc.set({c: 1.0})
    expr = disc[scale * c + x[0]]
    mesh = disc.maps.mesh(domain)
    local = dolfinx.fem.assemble_scalar(dolfinx.fem.form(expr * ufl.dx(domain=mesh)))
    assert mesh.comm.allreduce(local, op=MPI.SUM) == pytest.approx(2.5)
    with pytest.raises(ValueError, match="argument"):
        disc[c.v]


def test_mesh_must_match_the_domain(toy, square):
    domain = Domain("cell", "quadrilateral")
    c = Field("c", domain, ("Lagrange", 1))
    with pytest.raises(ValueError, match="coordinate element"):
        discretize([toy.Diffusion("d", c)], DomainMaps({"cell": square("triangle")}))
    with pytest.raises(KeyError, match="No mesh for domain 'other'"):
        DomainMaps({"cell": square()}).mesh(Domain("other", "triangle"))


def test_time_derivatives_need_a_scheme(toy, square):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1))
    model = toy.Accumulation("dcdt", c) + toy.Diffusion("d", c)
    disc = discretize([model], DomainMaps({"cell": square()}))
    with pytest.raises(SystemBuildError, match="time derivative"):
        disc[model]


def test_boundary_condition_errors(toy, square):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1))
    known = Field("known", domain, ("Lagrange", 1))
    model = toy.Diffusion("d", c) + toy.Source("s", c, f=known)
    disc = discretize([model], DomainMaps({"cell": square()}))
    problem = disc[model]
    with pytest.raises(KeyError, match="no marker 'Nowhere'"):
        Solver(problem, [DirichletBC(c, "Nowhere", 0.0)])
    with pytest.raises(ValueError, match="not on a field this system solves for"):
        Solver(problem, [DirichletBC(known, "Left", 0.0)])


def test_factorized_solve_matches_the_dimensional_solve(square, sides):
    # Concentrations of order 1e3 mol/m^3 diffusing with D = 1e-9 m^2/s give
    # residual entries of order 1e-6, far from one
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 2), unit=syu.mol / syu.m**3, scale=1e3)
    c0 = 1e3

    class Diffusion(Residual):
        def residual(self):
            D = self.parameter("D", domain, default=1e-9, unit=syu.m**2 / syu.s)
            r = self.parameter(
                "r", domain, default=-6e-9 * c0, unit=syu.mol / (syu.m**3 * syu.s)
            )
            dx = domain.dx()
            return ufl.inner(D * ufl.grad(c), ufl.grad(c.v)) * dx - r * c.v * dx

    def exact(x):
        return c0 * quadratic(x)

    solutions = {}
    for factorize in (False, True):
        model = Diffusion("d")
        disc = discretize([model], DomainMaps({"cell": square()}))
        problem = counterpart(model, disc, factorize_equations=factorize)
        (solution,) = Solver(problem, [DirichletBC(c, sides, exact)]).solve()
        assert solution is disc.fields["c"]
        assert set(disc.fields) == {"c"}
        assert error(solution, exact) < 1e-10 * c0
        solutions[factorize] = solution.x.array.copy()
    np.testing.assert_allclose(solutions[True], solutions[False], rtol=1e-10)
    # Only the equation is scaled, so c is the unknown in both solves
    assert problem.symbolic.unknowns == (c,)
    assert set(problem.symbolic.equation_scales) == {"c"}


def test_units_are_checked_on_request(toy, square):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1), unit=syu.K)
    # The source has the wrong unit for an equation in kelvin
    source = Parameter("q", domain, default=1.0, unit=syu.W)
    model = toy.Diffusion("d", c) + toy.Source("s", c, f=source)
    disc = discretize([model], DomainMaps({"cell": square()}))
    disc[model]
    with pytest.raises(UnitError, match="equation for 'c'"):
        counterpart(model, disc, check_units=True)


def test_max_quadrature_degree_bounds_estimated_degrees(square):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1))

    class Exponential(Residual):
        """``(exp(c), v)``, whose estimated quadrature degree is above one."""

        def __init__(self, name, degree=None):
            super().__init__(name)
            self.degree = degree

        def residual(self):
            return ufl.exp(c) * c.v * domain.dx(degree=self.degree)

    def residual(model, **options):
        disc = discretize([model], DomainMaps({domain: square()}), **options)
        disc.set({c: lambda x: x[0] + 2 * x[1]})
        problem = disc[model]
        return dolfinx.fem.assemble_vector(problem.residual).array.copy()

    estimated = residual(Exponential("e"))
    bounded = residual(Exponential("e"), max_quadrature_degree=1)
    explicit = residual(Exponential("e", degree=1))
    np.testing.assert_allclose(bounded, explicit, rtol=1e-14)
    assert not np.allclose(bounded, estimated, rtol=1e-6)
    # An explicit degree is kept under a bound
    kept = residual(Exponential("e", degree=3), max_quadrature_degree=1)
    np.testing.assert_allclose(kept, residual(Exponential("e", degree=3)), rtol=1e-14)
    with pytest.raises(ValueError, match="non-negative"):
        discretize([], DomainMaps({domain: square()}), max_quadrature_degree=-1)


@pytest.mark.parametrize("bound", [None, 3])
def test_the_jacobian_is_the_derivative_of_the_integrated_residual(square, bound):
    """``(exp(u), v)`` is not integrated exactly, and UFL estimates a lower
    degree for it than for its Jacobian ``(exp(u) du, v)``. Both get the
    residual's degree, bounded, so the Jacobian's action matches central
    differences of the assembled residual. Without a bound, the residual is
    assembled as DOLFINx assembles it."""
    domain = Domain("cell", "triangle")
    u = Field("u", domain, ("Lagrange", 1))

    class Exponential(Residual):
        """``(exp(u), v)``."""

        def residual(self):
            return ufl.exp(u) * u.v * domain.dx()

    model = Exponential("e")
    disc = discretize(
        [model], DomainMaps({domain: square()}), max_quadrature_degree=bound
    )
    function = disc.function(u)
    function.interpolate(lambda x: 3 * (x[0] + 2 * x[1]))
    problem = disc[model]
    owned = function.function_space.dofmap.index_map.size_local

    def assemble_residual():
        """The residual on the owned degrees of freedom."""
        b = dolfinx.fem.assemble_vector(problem.residual)
        b.scatter_reverse(dolfinx.la.InsertMode.add)
        return b.array[:owned].copy()

    direction = dolfinx.fem.Function(function.function_space)
    rng = np.random.default_rng(seed=5 + 100 * disc.comm.rank)
    direction.x.array[:owned] = rng.uniform(-1.0, 1.0, owned)
    direction.x.scatter_forward()
    J = dolfinx.fem.assemble_matrix(problem.jacobian)
    J.scatter_reverse()
    # The columns have the ghosts of the sparsity pattern, not of the space
    x = dolfinx.la.vector(J.index_map(1))
    x.array[:owned] = direction.x.array[:owned]
    x.scatter_forward()
    product = dolfinx.la.vector(J.index_map(0))
    J.mult(x, product)
    action = product.array[:owned].copy()
    state, eps = function.x.array.copy(), 1e-6
    differences = []
    for sign in (1.0, -1.0):
        function.x.array[:] = state + sign * eps * direction.x.array
        differences.append(assemble_residual())
    function.x.array[:] = state
    centered = (differences[0] - differences[1]) / (2 * eps)
    error = disc.comm.allreduce(np.sum((action - centered) ** 2))
    norm = disc.comm.allreduce(np.sum(action**2))
    assert np.sqrt(error / norm) < 1e-8
    if bound is None:
        v = ufl.TestFunction(function.function_space)
        plain = dolfinx.fem.form(ufl.exp(function) * v * ufl.dx)
        b = dolfinx.fem.assemble_vector(plain)
        b.scatter_reverse(dolfinx.la.InsertMode.add)
        np.testing.assert_allclose(assemble_residual(), b.array[:owned], rtol=1e-14)


def test_meshes_are_given_by_domain_or_name(square):
    domain = Domain("cell", "triangle")
    marked = square()
    by_domain = DomainMaps({domain: marked})
    by_name = DomainMaps({"cell": marked})
    assert by_domain.mesh(domain) is by_name.mesh(domain) is marked.mesh
    with pytest.raises(ValueError, match="given twice"):
        DomainMaps({domain: marked, "cell": marked})
    # A mesh given for a domain is checked at once, one given by name on use
    quadrilateral = Domain("cell", "quadrilateral")
    with pytest.raises(ValueError, match="coordinate element"):
        DomainMaps({quadrilateral: marked})
    with pytest.raises(ValueError, match="coordinate element"):
        by_name.mesh(quadrilateral)


def test_assemble_scalar_integrates_over_markers(square):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1))
    disc = discretize([c], DomainMaps({"cell": square()}))
    disc.set({c: lambda x: x[0]})
    left = 1.0 * domain.ds("Left")
    mean = c * domain.dx()
    assert disc.assemble_scalar(left) == pytest.approx(1.0)
    assert disc.assemble_scalar(mean) == pytest.approx(0.5)
    # The discretized functional follows the current values
    disc.set({c: 2.0})
    assert disc.assemble_scalar(mean) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="test or trial"):
        disc.assemble_scalar(c.v * domain.dx())


def test_a_subdomain_unites_the_entities_of_its_markers(square):
    """A subdomain of two facet markers lives on the submesh of both, and its
    measure integrates over both or over one of them."""
    domain = Domain("cell", "triangle")
    sides = Subdomain("sides", domain, 1, ("Left", "Bottom"))
    assert sides.parent_markers == ("Left", "Bottom")
    with pytest.raises(ValueError, match="parent_markers"):
        sides.marker
    s = Field("s", sides, ("Lagrange", 1))
    disc = discretize([s], DomainMaps({"cell": square()}))
    disc.set({s: 1.0})
    assert disc.assemble_scalar(s * sides.dx()) == pytest.approx(2.0)
    assert disc.assemble_scalar(s * sides.dx("Left")) == pytest.approx(1.0)


def test_a_subdomain_of_points_lives_on_a_point_submesh():
    """A subdomain of dimension zero takes the parent's marked vertices, and a
    field on it has a dof per point."""
    mesh = dolfinx.mesh.create_unit_interval(MPI.COMM_WORLD, 4)
    ends = {0: {"Ends": lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)}}
    marked = MeshData.from_locators(mesh, ends, boundary=True)
    line = Domain("line", "interval")
    ends_domain = Subdomain("ends", line, 0, "Ends")
    assert ends_domain.cell_name == "point" and ends_domain.tdim == 0
    p = Field("p", ends_domain, ("DG", 0))
    disc = discretize([p], DomainMaps({line: marked}))
    space = disc.function(p).function_space
    assert space.mesh.topology.dim == 0
    assert space.dofmap.index_map.size_global == 2


def test_unmarked_boundary_facets_are_found(square, sides):
    mesh_data = square()
    assert len(mesh_data.unmarked_boundary_facets(sides)) == 0
    unmarked = mesh_data.unmarked_boundary_facets(sides[1:])
    np.testing.assert_array_equal(unmarked, mesh_data.entities(1, sides[0]))


def test_fields_are_set_from_symbolic_expressions(square):
    """An initial condition from coordinates, parameters and other fields."""
    domain = Domain("cell", "triangle")
    a = Field("a", domain, ("Lagrange", 2))
    b = Field("b", domain, ("Lagrange", 2, (2,)))
    k = Parameter("k", domain, default=3.0)
    x = ufl.SpatialCoordinate(domain)
    disc = discretize([a, b, k], DomainMaps({"cell": square()}))
    disc.set({a: k * x[0] ** 2})
    disc.set({b: ufl.as_vector((a, x[1]))})
    mesh = disc.function(a).function_space.mesh
    X = ufl.SpatialCoordinate(mesh)
    assert norm(disc.function(b) - ufl.as_vector((3.0 * X[0] ** 2, X[1]))) < 1e-12


def test_symbolic_values_are_checked(square):
    domain = Domain("cell", "triangle")
    a = Field("a", domain, ("Lagrange", 1))
    k = Parameter("k", domain, default=1.0)
    x = ufl.SpatialCoordinate(domain)
    disc = discretize([a, k], DomainMaps({"cell": square()}))
    with pytest.raises(ValueError, match="shape"):
        disc.set({a: x})
    with pytest.raises(TypeError, match="number or an array"):
        disc.set({k: x[0]})


def test_a_discretization_holds_what_is_declared(toy, square, sides):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1))
    other = Field("other", domain, ("Lagrange", 1))
    model = toy.Diffusion("d", c)
    disc = discretize([model], DomainMaps({"cell": square()}))
    assert c in disc and "d.k" in disc.parameters and other not in disc
    with pytest.raises(KeyError, match="not held"):
        disc.set({other: 1.0})
    with pytest.raises(KeyError, match="not held"):
        disc[toy.Diffusion("e", other)]
    # A later addition keeps what is held
    function = disc.function(c)
    disc.add(other)
    assert disc.function(c) is function and other in disc
    with pytest.raises(TypeError, match="Cannot declare"):
        disc.add("model")


def test_indexing_gives_kept_discrete_counterparts(toy, square, sides):
    domain = Domain("cell", "triangle")
    c = Field("c", domain, ("Lagrange", 1))
    model = toy.Diffusion("d", c) + toy.Source("s", c, f=1.0)
    disc = discretize(model, DomainMaps({"cell": square()}))
    system = disc[model]
    assert disc[model] is system and system.symbolic.unknowns == (c,)
    assert disc[c] is disc["c"] is system.solution[0]
    functional = c * domain.dx()
    assert disc[functional] is disc[functional]
    # Options give another counterpart, not kept
    assert counterpart(model, disc, field_order=[c]) is not system


def test_discretizations_on_the_same_maps_share_submeshes(toy):
    omega = Domain("omega", "tetrahedron")
    gamma = Subdomain("gamma", omega, 2, "Bottom")
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    bottom = {2: {"Bottom": lambda x: np.isclose(x[2], 0.0)}}
    maps = DomainMaps({omega: MeshData.from_locators(mesh, bottom, boundary=True)})
    s = Field("s", gamma, ("Lagrange", 1))
    first = discretize(toy.Diffusion("d", s), maps)
    second = discretize(s, maps)
    assert first.function(s) is not second.function(s)
    assert first.function(s).function_space.mesh is maps.mesh(gamma)
    assert second.function(s).function_space.mesh is maps.mesh(gamma)


RECTANGLE = (3.0, 2.0, 2.0)
"""The length and the height of the rectangle of :func:`create_split_rectangle`,
and where it is split, off its middle, so that the areas of the region, of
the rest and of the whole, and the length of the interface, differ."""


def create_split_rectangle() -> MeshData:
    """Create a rectangle split into an electrode and a channel.

    Returns:
        The mesh, see ``RECTANGLE``, with the cell markers ``"Electrode"``
        left of the split and ``"Channel"`` right of it.
    """
    length, height, split = RECTANGLE
    mesh = dolfinx.mesh.create_rectangle(
        MPI.COMM_WORLD, [[0.0, 0.0], [length, height]], [6, 4]
    )
    eps = 1e-10
    return MeshData.from_locators(
        mesh,
        {
            2: {
                "Electrode": lambda x: x[0] <= split + eps,
                "Channel": lambda x: x[0] >= split - eps,
            }
        },
    )


def test_an_indicator_is_one_on_its_cells():
    """The area of the region, the area of the union of both markers, and,
    with the ghosts on the other side of a process boundary, the length of
    the interface."""
    length, height, split = RECTANGLE
    domain = Domain("rectangle", "triangle")
    electrode = domain.indicator("Electrode")
    both = domain.indicator("Electrode", "Channel")
    u = Field("u", domain, ("DG", 0))
    models = [Source("electrode", u, electrode), Source("both", u, both)]
    disc = discretize(models, DomainMaps({domain: create_split_rectangle()}))
    assert disc.assemble_scalar(electrode * domain.dx()) == pytest.approx(
        split * height
    )
    assert disc.assemble_scalar(both * domain.dx()) == pytest.approx(length * height)
    jump = electrode("+") - electrode("-")
    assert disc.assemble_scalar(jump**2 * domain.dS()) == pytest.approx(height)
    with pytest.raises(TypeError, match="cannot be set"):
        disc.set({electrode: 2.0})


def test_a_piecewise_expression_keeps_a_value_that_is_infinite_outside_its_region():
    """A porosity of one in the channel makes ``1 / (1 - porosity)`` infinite
    there: the sum written with the indicators multiplies it by zero, not a
    number, and the piecewise expression does not take it."""
    length, height, split = RECTANGLE
    domain = Domain("rectangle", "triangle")
    porosity = domain.piecewise({"Electrode": 0.5, "Channel": 1.0})
    electrode, channel = domain.indicator("Electrode"), domain.indicator("Channel")
    values = {
        "piecewise": domain.piecewise(
            {"Electrode": 1.0 / (1.0 - porosity), "Channel": 3.0}
        ),
        "sum": electrode / (1.0 - porosity) + channel * 3.0,
    }
    u = Field("u", domain, ("DG", 0))
    models = [Source(f"source_{name}", u, v) for name, v in values.items()]
    disc = discretize(models, DomainMaps({domain: create_split_rectangle()}))
    totals = {name: disc.assemble_scalar(v * domain.dx()) for name, v in values.items()}
    assert np.isnan(totals["sum"])
    assert totals["piecewise"] == pytest.approx(
        2.0 * split * height + 3.0 * (length - split) * height
    )


def check_centroids(domain, marked):
    """Check the centroids of a domain on its mesh, discretized.

    On every owned cell, each coordinate is the mean of that coordinate of
    the vertices; on every interior facet, ghosts included, the jump of the
    centroids is that of the coordinates interpolated into piecewise
    constants.

    Args:
        domain: The domain.
        marked: Its mesh, of a degree-one geometry, whose nodes are the
            vertices.
    """
    mesh = marked.mesh
    centroids = domain.centroids
    u = Field("u", domain, ("DG", 0))
    source = sum(centroids[axis] for axis in range(domain.gdim))
    disc = discretize([Source("source", u, source)], DomainMaps({domain: marked}))
    space = dolfinx.fem.functionspace(mesh, ("DG", 0))
    v = ufl.TestFunction(space)
    owned = mesh.topology.index_map(mesh.topology.dim).size_local
    volumes = dolfinx.fem.assemble_vector(dolfinx.fem.form(v * ufl.dx)).array
    nodes = mesh.geometry.dofmaps[0][:owned]
    means = mesh.geometry.x[nodes].mean(axis=1)
    cells = space.dofmap.list[:owned, 0]
    for axis in range(domain.gdim):
        form = dolfinx.fem.form(disc[centroids[axis]] * v * ufl.dx)
        values = dolfinx.fem.assemble_vector(form).array[cells] / volumes[cells]
        assert values == pytest.approx(means[:, axis], abs=1e-14)
    exact = dolfinx.fem.Function(
        dolfinx.fem.functionspace(mesh, ("DG", 0, (mesh.geometry.dim,)))
    )
    exact.interpolate(lambda x: x[: mesh.geometry.dim])
    exact.x.scatter_forward()
    jump = centroids("+") - centroids("-")
    exact_jump = exact("+") - exact("-")
    assert disc.assemble_scalar(ufl.dot(jump, jump) * domain.dS()) == pytest.approx(
        integral_over_facets(ufl.dot(exact_jump, exact_jump), mesh)
    )


def integral_over_facets(integrand, mesh):
    """The integral of an expression over the interior facets, over all processes.

    Args:
        integrand: The expression, of the mesh.
        mesh: The mesh.

    Returns:
        The integral.
    """
    form = dolfinx.fem.form(integrand * ufl.dS(domain=mesh))
    return mesh.comm.allreduce(dolfinx.fem.assemble_scalar(form), op=MPI.SUM)


def create_distorted_box(box, cell):
    """A unit box whose cells differ, as its x grows with x and y.

    Args:
        box: The factory of unit boxes.
        cell: The cell type.

    Returns:
        The mesh.
    """
    marked = box(cell, n=3)
    points = marked.mesh.geometry.x
    points[:, 0] += 0.2 * points[:, 0] ** 2 * (1.0 + points[:, 1])
    return marked


@pytest.mark.parametrize(
    "cell", ["interval", "triangle", "tetrahedron", "quadrilateral", "hexahedron"]
)
def test_the_centroids_are_the_means_of_the_vertices(cell, box):
    """The centroids of the domain, in pure UFL from the vertices of each
    cell, cached; on the distorted quadrilaterals and hexahedra, the image of
    the center of the reference cell, as the coordinates interpolated into
    piecewise constants are."""
    domain = Domain("box", cell)
    assert domain.centroids is domain.centroids
    check_centroids(domain, create_distorted_box(box, cell))


@pytest.mark.parametrize(
    "regions, message",
    [
        ({"Electrode": 1.0, "Channel": 2.0}, None),
        ({"Electrode": 1.0}, "[1-9][0-9]* cells are in none of them and 0 in several"),
        (
            {"Electrode": 1.0, ("Electrode", "Channel"): 2.0},
            "0 cells are in none of them and [1-9][0-9]* in several",
        ),
    ],
)
def test_regions_that_must_cover_the_domain_are_checked_on_its_mesh(regions, message):
    """The discretization accepts only regions that hold every cell once.

    - The electrode and the channel cover the rectangle, so the check passes.
    - The electrode alone leaves out the channel's cells.
    - The electrode and the whole rectangle hold the electrode's cells twice.
    - Without ``cover``, the discretization does not check the same regions.
    """
    domain = Domain("rectangle", "triangle")
    u = Field("u", domain, ("DG", 0))
    covering = Source("covering", u, domain.piecewise(regions, cover=True))
    assert domain.coverings == (
        tuple((k,) if isinstance(k, str) else k for k in regions),
    )
    maps = DomainMaps({domain: create_split_rectangle()})
    if message is None:
        discretize([covering], maps)
        return
    with pytest.raises(ValueError, match=message):
        discretize([covering], maps)
    other = Domain("rectangle", "triangle")
    uncovered = Source(
        "partial", Field("u", other, ("DG", 0)), other.piecewise(regions)
    )
    discretize([uncovered], DomainMaps({other: create_split_rectangle()}))


def test_an_indicator_needs_its_markers_on_the_mesh(square):
    domain = Domain("square", "triangle")
    u = Field("u", domain, ("DG", 0))
    model = Source("source", u, domain.indicator("Electrode"))
    with pytest.raises(KeyError, match="Electrode"):
        discretize([model], DomainMaps({domain: square()}))


@pytest.mark.parametrize("element", [("Lagrange", 3), ("N1curl", 2)])
def test_expressions_of_a_subdomain_and_its_parent_are_interpolated(element):
    """A field of the electrode set from a parameter of the whole rectangle,
    and an expression of both interpolated into a function of the
    electrode's mesh, as for output."""
    domain = Domain("rectangle", "triangle")
    electrode = Subdomain("electrode", domain, 2, "Electrode")
    c = Field("c", electrode, ("Lagrange", 3))
    k = Parameter("k", domain, default=2.0)
    disc = discretize([c, k], DomainMaps({domain: create_split_rectangle()}))
    x = ufl.SpatialCoordinate(electrode)
    disc.set({c: k * x[0] ** 3 + x[1] ** 2})
    mesh = disc.function(c).function_space.mesh
    X = ufl.SpatialCoordinate(mesh)
    exact = 2.0 * X[0] ** 3 + X[1] ** 2
    assert norm(disc.function(c) - exact) < 1e-12
    if element[0] == "Lagrange":
        expr, expected = c / (c + k), exact / (exact + 2.0)
    else:
        expr, expected = k * ufl.grad(c), 2.0 * ufl.grad(exact)
    space = dolfinx.fem.functionspace(mesh, element)
    function, interpolant = dolfinx.fem.Function(space), dolfinx.fem.Function(space)
    disc.interpolate(expr, function)
    interpolant.interpolate(
        dolfinx.fem.Expression(expected, space.element.interpolation_points)
    )
    assert norm(function - interpolant) < 1e-12
