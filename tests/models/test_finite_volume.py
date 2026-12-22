"""The finite volume models of piecewise constants against plain UFL, and
their convergence.

Each model is compared with its terms written in plain UFL, on fields of
piecewise constants and a diffusivity constant in each cell, so that it
jumps between cells. The convergence tests solve with the models. The hybrid
scheme has a second unknown on each facet, of the Crouzeix-Raviart element.
"""

from mpi4py import MPI

import basix.ufl
import dolfinx.fem.petsc
import dolfinx.la
import dolfinx.mesh
import numpy as np
import pytest
import sympy.physics.units as syu
import ufl
from basix.ufl import element

from sumfem.discrete import DomainMaps, MeshData, discretize
from sumfem.error_handling import ComponentError
from sumfem.models import (
    HybridDiffusion,
    LeastSquaresDirichletMisfit,
    LeastSquaresMisfit,
    LeastSquaresNeumannMisfit,
    NonOrthogonalCorrection,
    NonOrthogonalDirichletCorrection,
    Reaction,
    Source,
    TwoPointDirichlet,
    TwoPointFlux,
)
from sumfem.post_processing import norm
from sumfem.solvers import Solver
from sumfem.symbolic import (
    DirichletBC,
    Domain,
    Field,
    KnownCoefficient,
    Parameter,
    UFLResidual,
    build_system,
)

from ..conftest import SIDES


def test_two_point_flux_with_its_correction(
    cell,
    box,
    compare,
    simplex_domain,
    create_dg_space,
    create_diffusivity_values,
    create_diffusivity,
):
    """The two-point fluxes of piecewise constants and the non-orthogonal
    correction, with the least-squares gradient, a second unknown: a boundary
    value on the left side, and a zero normal derivative fitted on the other
    marked sides.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh, V = create_dg_space(cell, 0)
    Q = ufl.FunctionSpace(mesh, element("DG", cell, 0, shape=(gdim,)))
    W = ufl.MixedFunctionSpace(V, Q)
    uh, Gh = ufl.Coefficient(V), ufl.Coefficient(Q)
    w, v = ufl.TestFunctions(W)
    domain = simplex_domain
    kappa_h, kappa = create_diffusivity(mesh, domain)
    c_h = ufl.Coefficient(Q)
    xh, n, area = (
        ufl.SpatialCoordinate(mesh),
        ufl.FacetNormal(mesh),
        ufl.FacetArea(mesh),
    )
    g = 1 + xh[gdim - 1]
    delta = gdim / (gdim + 1) * ufl.CellVolume(mesh) / area
    T = 1 / (delta("+") / kappa_h("+") + delta("-") / kappa_h("-"))
    between = c_h("-") - c_h("+")
    k = n("+") - between / ufl.dot(between, n("+"))
    k_b = n - (xh - c_h) / ufl.dot(xh - c_h, n)
    kappa_T = (delta("+") + delta("-")) * T
    F = (T * ufl.jump(uh) - kappa_T * ufl.dot(k, ufl.avg(Gh))) * ufl.jump(w) * ufl.dS
    F += (kappa_h / delta * (uh - g) - kappa_h * ufl.dot(k_b, Gh)) * w * ufl.ds(1)
    difference = uh("-") - uh("+")
    J = (
        (
            (ufl.dot(between, Gh("+")) - difference) ** 2
            + (ufl.dot(between, Gh("-")) - difference) ** 2
        )
        / (2 * ufl.dot(between, between) * area("+"))
        * ufl.dS
    )
    to_b = xh - c_h
    J += (
        (ufl.dot(to_b, Gh) - (g - uh)) ** 2
        / (2 * ufl.dot(to_b, to_b) * area)
        * ufl.ds(1)
    )
    walls = SIDES[1:] if gdim > 1 else SIDES[1:2]
    ids = tuple(range(2, 2 + len(walls)))
    J += ufl.dot(n, Gh) ** 2 / (2 * area) * ufl.ds(ids)
    F += ufl.derivative(J, Gh, v)
    names = {simplex_domain.name: mesh, "kappa": kappa_h, "centroids": c_h}
    sides = {1: "Left", **dict(zip(ids, walls, strict=True))}
    plain = UFLResidual("plain", F, [uh, Gh], names=names, markers={"ds": sides})

    u = Field("u", domain, ("DG", 0))
    G = Field("G", domain, ("DG", 0, (gdim,)))
    centroids = KnownCoefficient("centroids", domain, ("DG", 0, (gdim,)))
    x = ufl.SpatialCoordinate(domain)
    value, left = 1 + x[gdim - 1], ("Left",)
    misfit = (
        LeastSquaresMisfit("c", G, u, centroids)
        + LeastSquaresDirichletMisfit("c_left", G, u, centroids, value, left)
        + LeastSquaresNeumannMisfit("c_walls", G, walls)
    )
    model = (
        TwoPointFlux("a", u, kappa)
        + TwoPointDirichlet("a_left", u, kappa, value, left)
        + NonOrthogonalCorrection("b", u, G, kappa, centroids)
        + NonOrthogonalDirichletCorrection("b_left", u, G, kappa, centroids, left)
        + misfit.to_residual([G])
    )
    plain_values, model_values = create_diffusivity_values(plain, kappa, domain)
    plain_values["plain.centroids"] = ufl.SpatialCoordinate(plain.unknowns[0].domain)
    model_values[centroids] = x
    compare(
        plain, plain.unknowns, model, [u, G], box(cell), [(plain_values, model_values)]
    )


@pytest.mark.parametrize("components", [False, True])
def test_the_least_squares_gradient_of_a_linear_field_between_walls_is_exact(
    components, box
):
    """The field x, with its values on the left and right sides and walls at
    the bottom and top, where its normal derivative vanishes, as the fit
    takes it there: the gradient is (1, 0) in every cell, the corners too.
    The gradient is a field of vectors, or a vector of the fields of its
    components."""
    domain = Domain("square", "triangle")
    u = Field("u", domain, ("DG", 0))
    if components:
        unknowns = [Field(f"G_{i}", domain, ("DG", 0)) for i in range(2)]
        G = ufl.as_vector(unknowns)
    else:
        G = Field("G", domain, ("DG", 0, (2,)))
        unknowns = [G]
    centroids = KnownCoefficient("centroids", domain, ("DG", 0, (2,)))
    x = ufl.SpatialCoordinate(domain)
    misfit = (
        LeastSquaresMisfit("gradient", G, u, centroids)
        + LeastSquaresDirichletMisfit("ends", G, u, centroids, x[0], ("Left", "Right"))
        + LeastSquaresNeumannMisfit("walls", G, ("Bottom", "Top"))
    )
    residual = misfit.to_residual(unknowns)
    disc = discretize([residual], DomainMaps({domain: box("triangle")}))
    disc.set({centroids: x})
    disc.function(u).interpolate(lambda p: p[0])
    solution = Solver(disc[residual]).solve()
    values = np.column_stack([g.x.array for g in solution]).reshape(-1, 2)
    assert np.allclose(values, [1.0, 0.0], atol=1e-12)


def test_the_least_squares_gradient_takes_a_normal_derivative_on_the_walls(box):
    """A linear field, with its values on the left and right sides and its
    normal derivative at the bottom and top: the fitted gradient is the
    field's gradient in every cell, the corners too."""
    domain = Domain("square", "triangle")
    u = Field("u", domain, ("DG", 0))
    G = Field("G", domain, ("DG", 0, (2,)))
    centroids = KnownCoefficient("centroids", domain, ("DG", 0, (2,)))
    x = ufl.SpatialCoordinate(domain)
    exact = x[0] + 2 * x[1]
    derivative = ufl.dot(ufl.grad(exact), ufl.FacetNormal(domain))
    misfit = (
        LeastSquaresMisfit("gradient", G, u, centroids)
        + LeastSquaresDirichletMisfit("ends", G, u, centroids, exact, ("Left", "Right"))
        + LeastSquaresNeumannMisfit("walls", G, ("Bottom", "Top"), derivative)
    )
    residual = misfit.to_residual([G])
    disc = discretize([residual], DomainMaps({domain: box("triangle")}))
    disc.set({centroids: x, u: exact})
    Solver(disc[residual]).solve()
    error = disc.function(G) - disc[ufl.grad(exact)]
    mesh = disc.function(G).function_space.mesh
    squared = dolfinx.fem.form(ufl.inner(error, error) * ufl.dx(domain=mesh))
    total = mesh.comm.allreduce(dolfinx.fem.assemble_scalar(squared), op=MPI.SUM)
    assert np.sqrt(total) < 1e-12


@pytest.mark.parametrize("correct", [True, False])
def test_two_point_fluxes_converge_on_skewed_meshes_only_when_corrected(
    correct, create_exact_solution
):
    """Diffusion and reaction of piecewise constants across a jump, on crossed
    meshes sheared at the jump and compressed on its left: with the correction
    the error falls at first order, without it the rate falls."""
    kappa_left, kappa_right = 0.1, 0.01
    domain = Domain("square", "triangle")
    kappa = KnownCoefficient("kappa", domain, ("DG", 0))
    centroids = KnownCoefficient("centroids", domain, ("DG", 0, (2,)))
    u = Field("u", domain, ("DG", 0))
    x = ufl.SpatialCoordinate(domain)
    exact = create_exact_solution(x, kappa, kappa_left)
    source = -ufl.div(kappa * ufl.grad(exact)) + exact
    model = (
        Reaction("reaction", {u: 1}, {}, forward_rate=1.0)
        + Source("source", u, source)
        + TwoPointFlux("two_point", u, kappa)
        + TwoPointDirichlet("two_point_boundary", u, kappa, exact)
    )
    if correct:
        G = Field("G", domain, ("DG", 0, (2,)))
        misfit = LeastSquaresMisfit(
            "gradient", G, u, centroids
        ) + LeastSquaresDirichletMisfit("gradient_boundary", G, u, centroids, exact)
        model = (
            model
            + NonOrthogonalCorrection("correction", u, G, kappa, centroids)
            + NonOrthogonalDirichletCorrection(
                "correction_boundary", u, G, kappa, centroids
            )
            + misfit.to_residual([G])
        )
    halves = ufl.conditional(ufl.lt(x[0], 0.5), kappa_left, kappa_right)
    errors = []
    for n in (16, 32, 64):
        mesh = dolfinx.mesh.create_unit_square(
            MPI.COMM_WORLD, n, n, diagonal=dolfinx.mesh.DiagonalType.crossed
        )
        p = mesh.geometry.x
        left = p[:, 0] < 0.5
        p[left, 0] += 0.05 * np.sin(2 * np.pi * p[left, 0])
        p[:, 1] += 0.05 * np.sin(np.pi * p[:, 1]) * np.sin(2 * np.pi * p[:, 0])
        disc = discretize([model], DomainMaps({domain: MeshData(mesh)}))
        known = {kappa: halves, centroids: x}
        disc.set({c: value for c, value in known.items() if c in disc})
        solution = Solver(disc[model]).solve()[0]
        y = ufl.SpatialCoordinate(mesh)
        errors.append(
            norm(solution - create_exact_solution(y, disc[kappa], kappa_left))
        )
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert (rates.min() > 1 - 0.15) == correct


@pytest.mark.parametrize("cell", ["triangle", "tetrahedron"])
def test_hybrid_diffusion(
    cell,
    box,
    compare,
    simplex_domain,
    create_dg_space,
    create_diffusivity,
    create_diffusivity_values,
):
    """The hybrid diffusion of SUSHI: the diffusion of the Crouzeix-Raviart
    facet unknowns, and the squares of the cells' remainders at their
    centroids, weighted on each facet of each cell and varied in both
    unknowns. Plain UFL takes the centroids as a coefficient set to x."""
    gdim = ufl.Cell(cell).topological_dimension
    mesh, V = create_dg_space(cell, 0)
    Lam = ufl.FunctionSpace(mesh, element("CR", cell, 1))
    Q = ufl.FunctionSpace(mesh, element("DG", cell, 0, shape=(gdim,)))
    W = ufl.MixedFunctionSpace(V, Lam)
    uh, lh = ufl.Coefficient(V), ufl.Coefficient(Lam)
    w, mu = ufl.TestFunctions(W)
    kappa_h, kappa = create_diffusivity(mesh, simplex_domain)
    c_h = ufl.Coefficient(Q)
    xh = ufl.SpatialCoordinate(mesh)
    alpha = 1.5
    delta = gdim / (gdim + 1) * ufl.CellVolume(mesh) / ufl.FacetArea(mesh)
    remainder = lh + ufl.dot(ufl.grad(lh), c_h - xh) - uh
    squared = alpha * kappa_h / delta * remainder**2 / 2
    J = (squared("+") + squared("-")) * ufl.dS + squared * ufl.ds
    F = kappa_h * ufl.dot(ufl.grad(lh), ufl.grad(mu)) * ufl.dx
    F += ufl.derivative(J, uh, w) + ufl.derivative(J, lh, mu)
    names = {simplex_domain.name: mesh, "kappa": kappa_h, "centroids": c_h}
    plain = UFLResidual("plain", F, [uh, lh], names=names)

    u = Field("u", simplex_domain, ("DG", 0))
    lam = Field("u_F", simplex_domain, ("CR", 1))
    model = HybridDiffusion("hybrid", u, lam, kappa, stabilization=alpha)
    plain_values, model_values = create_diffusivity_values(plain, kappa, simplex_domain)
    plain_values["plain.centroids"] = ufl.SpatialCoordinate(plain.unknowns[0].domain)
    compare(
        plain,
        plain.unknowns,
        model,
        [u, lam],
        box(cell),
        [(plain_values, model_values)],
    )


def create_hybrid_problem(domain, kappa, value):
    """Create the hybrid diffusion with a boundary value on the whole boundary.

    Args:
        domain: The symbolic domain, of simplices.
        kappa: The diffusivity.
        value: The boundary value.

    Returns:
        The cell and facet unknowns, the model and its boundary condition.
    """
    u = Field("u", domain, ("DG", 0))
    lam = Field("u_F", domain, ("CR", 1))
    model = HybridDiffusion("hybrid", u, lam, kappa)
    return u, lam, model, DirichletBC(lam, "Boundary", value)


def create_skewed_mesh(n, tdim):
    """Create a unit square of crossed triangles or a unit cube, skewed inside.

    The boundary and, in two dimensions, the line x = 1/2 stay in place.

    Args:
        n: The number of cells along each side.
        tdim: The dimension, two or three.

    Returns:
        The mesh data, with the whole boundary marked ``"Boundary"``.
    """
    if tdim == 2:
        mesh = dolfinx.mesh.create_unit_square(
            MPI.COMM_WORLD, n, n, diagonal=dolfinx.mesh.DiagonalType.crossed
        )
    else:
        mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n)
    p = mesh.geometry.x
    bumps = np.prod(np.sin(np.pi * p[:, :tdim]), axis=1)
    p[:, 0] += 0.05 * np.sin(2 * np.pi * p[:, 0]) ** 2 * bumps
    p[:, 1] += 0.05 * np.sin(2 * np.pi * p[:, 1]) * bumps
    boundary = {"Boundary": lambda x: np.full(x.shape[1], True)}
    return MeshData.from_locators(mesh, {tdim - 1: boundary}, boundary=True)


@pytest.mark.parametrize("tdim", [2, 3])
def test_hybrid_diffusion_is_exact_for_piecewise_linear_solutions(tdim):
    """A solution linear on each side of a jump of the diffusivity at x = 1/2,
    continuous with its flux, on a skewed mesh that fits the jump: the cell
    unknowns are its values at the centroids, and the facet unknowns its
    values at the centers of the facets, to round-off."""
    kappa_left, kappa_right = 1.0, 0.1
    domain = Domain("box", "triangle" if tdim == 2 else "tetrahedron")
    kappa = KnownCoefficient("kappa", domain, ("DG", 0))
    x = ufl.SpatialCoordinate(domain)
    left = ufl.lt(x[0], 0.5)
    exact_x = ufl.conditional(left, x[0], 0.5 + kappa_left / kappa_right * (x[0] - 0.5))
    exact = exact_x + 2 * x[1] - x[tdim - 1]
    u, lam, model, bc = create_hybrid_problem(domain, kappa, exact)
    disc = discretize([model, bc], DomainMaps({domain: create_skewed_mesh(4, tdim)}))
    disc.set({kappa: ufl.conditional(left, kappa_left, kappa_right)})
    Solver(disc[model], [bc]).solve()
    for field in (u, lam):
        function = disc.function(field)
        expected = dolfinx.fem.Function(function.function_space)
        expected.interpolate(
            dolfinx.fem.Expression(
                disc[exact], function.function_space.element.interpolation_points
            )
        )
        assert np.allclose(function.x.array, expected.x.array, atol=1e-11)


def test_hybrid_diffusion_of_scaled_fields_builds_with_factorized_equations():
    """The variation of the stabilization is a derivative along the test
    functions, which the scaling of each equation divides by its scale: the
    system evaluates the derivative first. The scaled solution of a linear
    field stays exact."""
    concentration = syu.mol / syu.m**3
    domain = Domain("box", "triangle")
    u = Field("u", domain, ("DG", 0), unit=concentration, scale=1e3)
    lam = Field("u_F", domain, ("CR", 1), unit=concentration, scale=1e3)
    kappa = Parameter("kappa", domain, default=2.0, unit=syu.m**2 / syu.second)
    x = ufl.SpatialCoordinate(domain)
    exact = 1e3 * (1.0 + x[0] - 0.5 * x[1])
    model = HybridDiffusion("hybrid", u, lam, kappa)
    bc = DirichletBC(lam, "Boundary", exact)
    system = build_system(model, check_units=True, factorize_equations=True)
    disc = discretize([system, bc], DomainMaps({domain: create_skewed_mesh(4, 2)}))
    Solver(disc[system], [bc]).solve()
    function = disc.function(u)
    expected = dolfinx.fem.Function(function.function_space)
    expected.interpolate(
        dolfinx.fem.Expression(
            disc[exact], function.function_space.element.interpolation_points
        )
    )
    assert np.allclose(function.x.array, expected.x.array, rtol=1e-10)


def test_hybrid_diffusion_converges_across_a_jump(create_exact_solution):
    """Diffusion and reaction of the hybrid scheme across a jump, on skewed
    crossed meshes that fit it: the error of the cell unknowns falls at first
    order without any correction."""
    kappa_left, kappa_right = 0.1, 0.01
    domain = Domain("square", "triangle")
    kappa = KnownCoefficient("kappa", domain, ("DG", 0))
    x = ufl.SpatialCoordinate(domain)
    exact = create_exact_solution(x, kappa, kappa_left)
    u, lam, model, bc = create_hybrid_problem(domain, kappa, exact)
    model = (
        model
        + Reaction("reaction", {u: 1}, {}, forward_rate=1.0)
        + Source("source", u, -ufl.div(kappa * ufl.grad(exact)) + exact)
    )
    halves = ufl.conditional(ufl.lt(x[0], 0.5), kappa_left, kappa_right)
    errors = []
    for n in (16, 32, 64):
        disc = discretize([model, bc], DomainMaps({domain: create_skewed_mesh(n, 2)}))
        disc.set({kappa: halves})
        solution = Solver(disc[model], [bc]).solve()[0]
        y = ufl.SpatialCoordinate(disc.function(u).function_space.mesh)
        errors.append(
            norm(solution - create_exact_solution(y, disc[kappa], kappa_left))
        )
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert rates.min() > 1 - 0.15


def create_cellwise(form):
    """Assemble a form linear in a piecewise constant test function.

    Args:
        form: The form, with the test function of a space of piecewise constants.

    Returns:
        The value of each cell, ghosts included.
    """
    vector = dolfinx.fem.assemble_vector(dolfinx.fem.form(form))
    vector.scatter_reverse(dolfinx.la.InsertMode.add)
    vector.scatter_forward()
    return vector.array


def solve_plain(a, L, bcs=()):
    """Solve a linear problem of plain DOLFINx with the LU of MUMPS, which pivots.

    Args:
        a: The bilinear form.
        L: The linear form.
        bcs: The Dirichlet conditions.

    Returns:
        The solution.
    """
    options = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    }
    problem = dolfinx.fem.petsc.LinearProblem(
        a, L, bcs=list(bcs), petsc_options_prefix="plain_", petsc_options=options
    )
    return problem.solve()


def create_hybrid_source_problem(tdim, stabilization, rate):
    """Solve the hybrid diffusion with a reaction and a source constant in cells.

    The diffusivity jumps at x = 1/2, the facet unknowns vanish on the
    boundary, and the mesh is skewed.

    Args:
        tdim: The dimension, two or three.
        stabilization: The constant ``alpha``, or ``None`` for a known
            coefficient of piecewise constants, set before the solve to the
            values that the caller computes from the mesh.
        rate: The rate of the reaction of the cell unknowns, zero for none.

    Returns:
        The discretization, the cell and facet unknowns, the diffusivity, the
        source and the stabilization.
    """
    domain = Domain("box", "triangle" if tdim == 2 else "tetrahedron")
    kappa = KnownCoefficient("kappa", domain, ("DG", 0))
    f = KnownCoefficient("f", domain, ("DG", 0))
    alpha = stabilization
    if alpha is None:
        alpha = KnownCoefficient("alpha", domain, ("DG", 0))
    u = Field("u", domain, ("DG", 0))
    lam = Field("u_F", domain, ("CR", 1))
    model = HybridDiffusion("hybrid", u, lam, kappa, stabilization=alpha) + Source(
        "source", u, f
    )
    if rate > 0:
        model = model + Reaction("reaction", {u: 1}, {}, forward_rate=rate)
    bc = DirichletBC(lam, "Boundary", 0.0)
    disc = discretize(
        [model, bc], DomainMaps({domain: create_skewed_mesh(6 // (tdim - 1), tdim)})
    )
    x = ufl.SpatialCoordinate(domain)
    disc.set({kappa: ufl.conditional(ufl.lt(x[0], 0.5), 1.0, 10.0)})
    disc.set({f: 1 + x[0] * x[1] + x[tdim - 1] ** 2})
    return disc, model, bc, u, lam, kappa, f, alpha


@pytest.mark.parametrize("tdim", [2, 3])
@pytest.mark.parametrize("alpha", [1.0, 4.0])
def test_hybrid_facet_unknowns_are_the_crouzeix_raviart_solution(tdim, alpha):
    """In pure diffusion with a source constant in each cell, the facet
    unknowns are the solution of the Crouzeix-Raviart element for any
    stabilization, and each cell unknown exceeds the facet unknowns at its
    centroid by |K| f_K / W_K, :eq:`fv-hybrid-crouzeix-raviart`. Plain DOLFINx
    solves the Crouzeix-Raviart problem."""
    disc, model, bc, u, lam, kappa, f, _ = create_hybrid_source_problem(
        tdim, alpha, 0.0
    )
    Solver(disc[model], [bc]).solve()
    cells, facets = disc.function(u), disc.function(lam)
    kappa_h, f_h = disc.function(kappa), disc.function(f)

    space = facets.function_space
    mesh = space.mesh
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    mesh.topology.create_connectivity(tdim - 1, tdim)
    boundary = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    zero = dolfinx.fem.dirichletbc(
        0.0, dolfinx.fem.locate_dofs_topological(space, tdim - 1, boundary), space
    )
    crouzeix_raviart = solve_plain(
        kappa_h * ufl.dot(ufl.grad(trial), ufl.grad(test)) * ufl.dx,
        f_h * test * ufl.dx,
        [zero],
    )
    owned = space.dofmap.index_map.size_local
    assert np.allclose(
        facets.x.array[:owned], crouzeix_raviart.x.array[:owned], rtol=1e-10, atol=1e-14
    )

    constants = cells.function_space
    at_centroids = dolfinx.fem.Function(constants)
    at_centroids.interpolate(
        dolfinx.fem.Expression(crouzeix_raviart, constants.element.interpolation_points)
    )
    w = ufl.TestFunction(constants)
    delta = tdim / (tdim + 1) * ufl.CellVolume(mesh) / ufl.FacetArea(mesh)
    weight = alpha * kappa_h / delta
    W = create_cellwise(
        (weight * w)("+") * ufl.dS + (weight * w)("-") * ufl.dS + weight * w * ufl.ds
    )
    volumes = create_cellwise(w * ufl.dx)
    expected = at_centroids.x.array + volumes * f_h.x.array / W
    owned = constants.dofmap.index_map.size_local
    assert np.allclose(cells.x.array[:owned], expected[:owned], rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("tdim", [2, 3])
@pytest.mark.parametrize("rate", [0.0, 50.0])
def test_hybrid_diffusion_is_the_lowest_order_mixed_method(tdim, rate):
    """With the stabilization of :eq:`fv-hybrid-raviart-thomas` in each cell,
    the hybrid diffusion with a reaction and a source constant in each cell is
    the mixed method of the lowest-order Raviart-Thomas element: its cell
    unknowns are the mixed method's, and its reconstructed flux the mixed
    flux, to round-off. Plain DOLFINx solves the mixed method."""
    disc, model, bc, u, lam, kappa, f, alpha = create_hybrid_source_problem(
        tdim, None, rate
    )
    cells = disc.function(u)
    constants = cells.function_space
    mesh = constants.mesh
    x = ufl.SpatialCoordinate(mesh)
    centroids = dolfinx.fem.Function(
        dolfinx.fem.functionspace(mesh, ("DG", 0, (tdim,)))
    )
    centroids.interpolate(
        dolfinx.fem.Expression(x, centroids.function_space.element.interpolation_points)
    )
    w = ufl.TestFunction(constants)
    delta = tdim / (tdim + 1) * ufl.CellVolume(mesh) / ufl.FacetArea(mesh)
    moments = create_cellwise(ufl.dot(x - centroids, x - centroids) * w * ufl.dx)
    volumes = create_cellwise(w * ufl.dx)
    areas = create_cellwise(
        (w / delta)("+") * ufl.dS + (w / delta)("-") * ufl.dS + w / delta * ufl.ds
    )
    alpha_h = disc.function(alpha)
    alpha_h.x.array[:] = tdim**2 * volumes**2 / (moments * areas)
    Solver(disc[model], [bc]).solve()
    facets = disc.function(lam)
    kappa_h, f_h = disc.function(kappa), disc.function(f)

    cell_name = mesh.basix_cell().name
    mixed = dolfinx.fem.functionspace(
        mesh,
        basix.ufl.mixed_element(
            [element("RT", cell_name, 1), element("DG", cell_name, 0)]
        ),
    )
    sigma, p = ufl.TrialFunctions(mixed)
    tau, q = ufl.TestFunctions(mixed)
    a = (
        ufl.dot(sigma, tau) / kappa_h
        - p * ufl.div(tau)
        - ufl.div(sigma) * q
        - rate * p * q
    ) * ufl.dx
    solution = solve_plain(a, -f_h * q * ufl.dx)
    flux, pressure = solution.sub(0).collapse(), solution.sub(1).collapse()

    owned = constants.dofmap.index_map.size_local
    assert np.allclose(
        cells.x.array[:owned], pressure.x.array[:owned], rtol=1e-10, atol=1e-14
    )
    source = f_h - rate * cells
    reconstructed = -kappa_h * ufl.grad(facets) + source / tdim * (x - centroids)
    difference = norm(reconstructed - flux)
    assert difference < 1e-10 * norm(flux)


@pytest.mark.parametrize(
    ("cell_element", "facet_element"),
    [(("DG", 1), ("CR", 1)), (("DG", 0), ("Lagrange", 1)), (("DG", 0), ("DG", 1))],
)
def test_hybrid_diffusion_refuses_other_elements(cell_element, facet_element):
    """The cell unknowns are piecewise constant, and the facet unknowns of the
    Crouzeix-Raviart element of degree one."""
    domain = Domain("square", "triangle")
    u = Field("u", domain, cell_element)
    lam = Field("u_F", domain, facet_element)
    with pytest.raises(ComponentError):
        HybridDiffusion("hybrid", u, lam, 1.0)


def test_hybrid_diffusion_refuses_other_domains_and_shapes():
    """The two unknowns share a domain, and the unknowns, the diffusivity and
    the stabilization are scalar."""
    domain = Domain("square", "triangle")
    u = Field("u", domain, ("DG", 0))
    lam = Field("u_F", domain, ("CR", 1))
    other = Field("u_F", Domain("other", "triangle"), ("CR", 1))
    with pytest.raises(ComponentError, match="same domain"):
        HybridDiffusion("hybrid", u, other, 1.0)
    with pytest.raises(ComponentError, match="diffusivity"):
        HybridDiffusion("hybrid", u, lam, ufl.Identity(2))
    with pytest.raises(ComponentError, match="stabilization"):
        HybridDiffusion("hybrid", u, lam, 1.0, stabilization=ufl.as_vector([1.0, 1.0]))
