"""The facet models of discontinuous fields against plain UFL, and their convergence.

Each model is compared with its terms written in plain UFL, on fields of a
discontinuous element and a diffusivity constant in each cell, so that it
jumps between cells. The convergence tests solve with the models.
"""

from mpi4py import MPI

import dolfinx.mesh
import numpy as np
import pytest
import ufl
from basix.ufl import element

from sumfem.discrete import DomainMaps, MeshData, discretize
from sumfem.models import (
    BoundaryFlux,
    ConservativeAdvection,
    ConvectiveAdvection,
    Diffusion,
    DivergenceCorrection,
    InflowBoundary,
    InteriorUpwinding,
    LeastSquaresDirichletMisfit,
    LeastSquaresMisfit,
    LeastSquaresNeumannMisfit,
    NitscheDirichlet,
    NonOrthogonalCorrection,
    NonOrthogonalDirichletCorrection,
    Outflow,
    Reaction,
    Source,
    TwoPointDirichlet,
    TwoPointFlux,
    UpwindFlux,
    WeightedInteriorPenalty,
)
from sumfem.post_processing import norm
from sumfem.solvers import Solver
from sumfem.symbolic import Domain, Field, KnownCoefficient, UFLResidual

from ..conftest import SIDES

CELLS = ["interval", "triangle", "tetrahedron"]
"""The cell types of the comparisons: simplices, where FFCx evaluates the cell
volume of the sizes and distances of the models."""

DOMAIN = "box"
"""The name of the symbolic domain of both formulations, see ``compare``."""


def create_dg_space(cell, degree, shape=()):
    """Create a plain UFL mesh and a space of discontinuous Lagrange elements on it.

    Args:
        cell: The cell type.
        degree: The degree of the elements.
        shape: The value shape.

    Returns:
        The mesh and the space.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(gdim,)))
    return mesh, ufl.FunctionSpace(mesh, element("DG", cell, degree, shape=shape))


def create_diffusivity(mesh, domain):
    """Create a diffusivity constant in each cell for both formulations.

    Args:
        mesh: The plain UFL mesh.
        domain: The symbolic domain of the model.

    Returns:
        The plain coefficient and the model's known coefficient.
    """
    cell = mesh.ufl_cell().cellname
    kappa_h = ufl.Coefficient(ufl.FunctionSpace(mesh, element("DG", cell, 0)))
    return kappa_h, KnownCoefficient("kappa", domain, ("DG", 0))


def create_diffusivity_values(plain, kappa, domain):
    """Create the values of the diffusivity of both formulations.

    Args:
        plain: The ``UFLResidual``, whose diffusivity is named ``"kappa"``.
        kappa: The model's known coefficient.
        domain: The symbolic domain of the model.

    Returns:
        The values of each, an expression of the coordinates interpolated into
        each cell, so that it jumps between cells.
    """
    xh = ufl.SpatialCoordinate(plain.unknowns[0].domain)
    x = ufl.SpatialCoordinate(domain)
    return {"plain.kappa": 1 + 3 * xh[0] ** 2}, {kappa: 1 + 3 * x[0] ** 2}


@pytest.mark.parametrize("cell", CELLS)
def test_weighted_interior_penalty(cell, box, compare):
    """The weighted averages and the penalty of a diffusivity that jumps."""
    mesh, V = create_dg_space(cell, 2)
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    domain = Domain(DOMAIN, cell)
    kappa_h, kappa = create_diffusivity(mesh, domain)
    kp, km = kappa_h("+"), kappa_h("-")
    n, h = (
        ufl.FacetNormal(mesh)("+"),
        ufl.avg(ufl.CellVolume(mesh) / ufl.FacetArea(mesh)),
    )
    flux_u = (km * kp * ufl.grad(uh)("+") + kp * km * ufl.grad(uh)("-")) / (kp + km)
    flux_w = (km * kp * ufl.grad(w)("+") + kp * km * ufl.grad(w)("-")) / (kp + km)
    gamma = kp * km / (kp + km)
    F = (
        10.0 * gamma / h * ufl.jump(uh) * ufl.jump(w)
        - ufl.dot(flux_u, n) * ufl.jump(w)
        - ufl.dot(flux_w, n) * ufl.jump(uh)
    ) * ufl.dS
    plain = UFLResidual("plain", F, uh, names={DOMAIN: mesh, "kappa": kappa_h})

    u = Field("u", domain, ("DG", 2))
    model = WeightedInteriorPenalty("a", u, kappa, 10.0)
    compare(
        plain,
        [plain.field],
        model,
        [u],
        box(cell),
        [create_diffusivity_values(plain, kappa, domain)],
    )


@pytest.mark.parametrize("cell", CELLS)
def test_nitsche_dirichlet(cell, box, compare):
    """Nitsche's terms of a boundary value on marked facets."""
    gdim = ufl.Cell(cell).topological_dimension
    mesh, V = create_dg_space(cell, 1)
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    domain = Domain(DOMAIN, cell)
    kappa_h, kappa = create_diffusivity(mesh, domain)
    xh, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    g, h = 1 + xh[gdim - 1], ufl.CellVolume(mesh) / ufl.FacetArea(mesh)
    flux_u, flux_w = (
        kappa_h * ufl.dot(ufl.grad(uh), n),
        kappa_h * ufl.dot(ufl.grad(w), n),
    )
    F = (5.0 * kappa_h / h * (uh - g) * w - flux_u * w - (uh - g) * flux_w) * ufl.ds(1)
    names = {DOMAIN: mesh, "kappa": kappa_h}
    plain = UFLResidual("plain", F, uh, names=names, markers={"ds": {1: "Left"}})

    u = Field("u", domain, ("DG", 1))
    x = ufl.SpatialCoordinate(domain)
    model = NitscheDirichlet("a", u, kappa, 1 + x[gdim - 1], 5.0, markers=("Left",))
    compare(
        plain,
        [plain.field],
        model,
        [u],
        box(cell),
        [create_diffusivity_values(plain, kappa, domain)],
    )


@pytest.mark.parametrize("cell", CELLS)
def test_upwinding_in_convective_form(cell, box, compare):
    """Upwinding on the interior facets and the inflow of a boundary value, by
    a velocity that varies in space and enters through the left side.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh, V = create_dg_space(cell, 1)
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    xh, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    beta_h = ufl.as_vector([1.0 + i + xh[i] for i in range(gdim)])
    flux = ufl.dot(ufl.avg(beta_h), n("+"))
    g, flux_b = 1 + xh[gdim - 1], ufl.dot(beta_h, n)
    F = (
        0.5 * abs(flux) * ufl.jump(uh) * ufl.jump(w) - flux * ufl.jump(uh) * ufl.avg(w)
    ) * ufl.dS
    F += 0.5 * (abs(flux_b) - flux_b) * (uh - g) * w * ufl.ds(1)
    plain = UFLResidual(
        "plain", F, uh, names={DOMAIN: mesh}, markers={"ds": {1: "Left"}}
    )

    domain = Domain(DOMAIN, cell)
    u = Field("u", domain, ("DG", 1))
    x = ufl.SpatialCoordinate(domain)
    beta = ufl.as_vector([1.0 + i + x[i] for i in range(gdim)])
    model = InteriorUpwinding("a", u, beta) + InflowBoundary(
        "b", u, beta, 1 + x[gdim - 1], markers=("Left",)
    )
    compare(plain, [plain.field], model, [u], box(cell))


@pytest.mark.parametrize("cell", CELLS)
def test_upwind_flux(cell, box, compare):
    """The upwind flux of the conservative form on the interior facets."""
    gdim = ufl.Cell(cell).topological_dimension
    mesh, V = create_dg_space(cell, 1)
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    xh = ufl.SpatialCoordinate(mesh)
    beta_h = ufl.as_vector([1.0 + i + xh[i] for i in range(gdim)])
    flux = ufl.dot(ufl.avg(beta_h), ufl.FacetNormal(mesh)("+"))
    F = (flux * ufl.avg(uh) + 0.5 * abs(flux) * ufl.jump(uh)) * ufl.jump(w) * ufl.dS
    plain = UFLResidual("plain", F, uh, names={DOMAIN: mesh})

    domain = Domain(DOMAIN, cell)
    u = Field("u", domain, ("DG", 1))
    x = ufl.SpatialCoordinate(domain)
    model = UpwindFlux("a", u, ufl.as_vector([1.0 + i + x[i] for i in range(gdim)]))
    compare(plain, [plain.field], model, [u], box(cell))


@pytest.mark.parametrize("cell", CELLS)
def test_two_point_flux_with_its_correction(cell, box, compare):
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
    domain = Domain(DOMAIN, cell)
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
    names = {DOMAIN: mesh, "kappa": kappa_h, "centroids": c_h}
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


def test_the_least_squares_gradient_of_a_linear_field_between_walls_is_exact(box):
    """The field x, with its values on the left and right sides and walls at
    the bottom and top, where its normal derivative vanishes, as the fit
    takes it there: the gradient is (1, 0) in every cell, the corners too."""
    domain = Domain("square", "triangle")
    u = Field("u", domain, ("DG", 0))
    G = Field("G", domain, ("DG", 0, (2,)))
    centroids = KnownCoefficient("centroids", domain, ("DG", 0, (2,)))
    x = ufl.SpatialCoordinate(domain)
    misfit = (
        LeastSquaresMisfit("gradient", G, u, centroids)
        + LeastSquaresDirichletMisfit("ends", G, u, centroids, x[0], ("Left", "Right"))
        + LeastSquaresNeumannMisfit("walls", G, ("Bottom", "Top"))
    )
    residual = misfit.to_residual([G])
    disc = discretize([residual], DomainMaps({domain: box("triangle")}))
    disc.set({centroids: x})
    disc.function(u).interpolate(lambda p: p[0])
    (gradient,) = Solver(disc[residual]).solve()
    values = gradient.x.array.reshape(-1, 2)
    assert np.allclose(values, [1.0, 0.0], atol=1e-12)


@pytest.mark.parametrize("velocity", ["constant", "diverging", "piecewise"])
def test_the_divergence_correction_makes_the_conservative_form_convective(
    velocity, box, same_assembly
):
    """The conservative form with its upwind flux, outflow and inflow, and the
    correction of the divergence, equals the convective form with its
    upwinding and inflow: by summation by parts, their difference is the
    divergence in the cells and the jumps of the normal component across the
    facets. For a constant velocity, without either, one with divergence, and
    a piecewise constant one, whose normal component jumps; each is tangential
    to the bottom and the top and enters through the left side."""
    domain = Domain("square", "triangle")
    u = Field("u", domain, ("DG", 1))
    x = ufl.SpatialCoordinate(domain)
    known = {}
    if velocity == "constant":
        beta = ufl.as_vector((2.0, 0.0))
    elif velocity == "diverging":
        beta = ufl.as_vector((2.0 + x[0], x[1] * (1 - x[1])))
    else:
        beta = KnownCoefficient("beta", domain, ("DG", 0, (2,)))
        known = {beta: ufl.as_vector((2.0 + x[0] + x[1], 0.0))}
    g, n = 1 + x[1], ufl.FacetNormal(domain)
    convective = (
        ConvectiveAdvection("cells", u, beta)
        + InteriorUpwinding("facets", u, beta)
        + InflowBoundary("inflow", u, beta, g, markers=("Left",))
    )
    conservative = (
        ConservativeAdvection("cells", u, beta)
        + UpwindFlux("facets", u, beta)
        + Outflow("outflow", u, beta, ("Right",))
        + BoundaryFlux("inflow", u, -ufl.dot(beta, n) * g, ("Left",))
        + DivergenceCorrection("divergence", u, beta)
    )
    maps = DomainMaps({domain: box("triangle")})
    discretizations = [
        discretize([model], maps) for model in (convective, conservative)
    ]
    values = np.random.default_rng(seed=MPI.COMM_WORLD.rank).uniform(
        0.5, 1.5, discretizations[0].function(u).x.array.size
    )
    for disc in discretizations:
        disc.set(known)
        disc.function(u).x.array[:] = values
        disc.function(u).x.scatter_forward()
    same_assembly(discretizations[0][convective], discretizations[1][conservative])


def create_exact_solution(x, kappa, kappa_left):
    """Create a solution that varies along a jump at x = 1/2, continuous with its flux.

    Args:
        x: The spatial coordinates.
        kappa: The diffusivity, constant on each half.
        kappa_left: The diffusivity of the left half.

    Returns:
        The solution.
    """
    return ufl.sin(ufl.pi * x[1]) * (1 + kappa_left * (x[0] - 0.5) / kappa)


@pytest.mark.parametrize("correct", [True, False])
def test_two_point_fluxes_converge_on_skewed_meshes_only_when_corrected(correct):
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


def test_weighted_interior_penalty_converges_across_a_jump():
    """Diffusion and reaction of a field of degree one across a jump, with the
    weighted interior penalty and Nitsche's terms: rate two."""
    kappa_left, kappa_right = 0.1, 0.01
    domain = Domain("square", "triangle")
    kappa = KnownCoefficient("kappa", domain, ("DG", 0))
    u = Field("u", domain, ("DG", 1))
    x = ufl.SpatialCoordinate(domain)
    exact = create_exact_solution(x, kappa, kappa_left)
    source = -ufl.div(kappa * ufl.grad(exact)) + exact
    model = (
        Diffusion("diffusion", u, kappa)
        + Reaction("reaction", {u: 1}, {}, forward_rate=1.0)
        + Source("source", u, source)
        + WeightedInteriorPenalty("interior", u, kappa, 10.0)
        + NitscheDirichlet("boundary", u, kappa, exact, 10.0)
    )
    halves = ufl.conditional(ufl.lt(x[0], 0.5), kappa_left, kappa_right)
    errors = []
    for n in (8, 16, 32):
        mesh = dolfinx.mesh.create_unit_square(
            MPI.COMM_WORLD, n, n, diagonal=dolfinx.mesh.DiagonalType.crossed
        )
        disc = discretize([model], DomainMaps({domain: MeshData(mesh)}))
        disc.set({kappa: halves})
        solution = Solver(disc[model]).solve()[0]
        y = ufl.SpatialCoordinate(mesh)
        errors.append(
            norm(solution - create_exact_solution(y, disc[kappa], kappa_left))
        )
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert rates.min() > 2 - 0.15
