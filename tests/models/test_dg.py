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

from sumfem.discrete import DomainMaps, MeshData, discretize
from sumfem.models import (
    BoundaryFlux,
    ConservativeAdvection,
    ConvectiveAdvection,
    Diffusion,
    DivergenceCorrection,
    InflowBoundary,
    InteriorConsistency,
    InteriorPenalty,
    InteriorSymmetry,
    InteriorUpwinding,
    NitscheDirichlet,
    NitscheSymmetry,
    Outflow,
    Reaction,
    Source,
    UpwindFlux,
    WeightedInteriorPenalty,
)
from sumfem.post_processing import norm
from sumfem.solvers import Solver
from sumfem.symbolic import Domain, Field, KnownCoefficient, UFLResidual

ALL_CELLS = ["interval", "triangle", "tetrahedron", "quadrilateral", "hexahedron"]
"""The cells of the penalties, whose cell size works on any cell."""


def create_plain_facet_size(mesh):
    """Create the cell volume over the facet area in plain UFL.

    On simplices, ``CellVolume`` over ``FacetArea``. FFCx evaluates neither
    on other cells, so there the ratio of the volumes of the cell and the
    facet, from the determinants of their Jacobians.

    Args:
        mesh: The plain UFL mesh.

    Returns:
        The size, an expression of the facets.
    """
    if mesh.ufl_cell().is_simplex:
        return ufl.CellVolume(mesh) / ufl.FacetArea(mesh)
    cell = abs(ufl.JacobianDeterminant(mesh)) * ufl.geometry.ReferenceCellVolume(mesh)
    facet = abs(ufl.geometry.FacetJacobianDeterminant(mesh)) * (
        ufl.geometry.ReferenceFacetVolume(mesh)
    )
    return cell / facet


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_weighted_interior_penalty(
    cell,
    box,
    compare,
    simplex_domain,
    create_dg_space,
    create_diffusivity_values,
    create_diffusivity,
):
    """The weighted averages and the penalty of a diffusivity that jumps."""
    mesh, V = create_dg_space(cell, 2)
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    domain = simplex_domain
    kappa_h, kappa = create_diffusivity(mesh, domain)
    kp, km = kappa_h("+"), kappa_h("-")
    n, h = ufl.FacetNormal(mesh)("+"), ufl.avg(create_plain_facet_size(mesh))
    flux_u = (km * kp * ufl.grad(uh)("+") + kp * km * ufl.grad(uh)("-")) / (kp + km)
    flux_w = (km * kp * ufl.grad(w)("+") + kp * km * ufl.grad(w)("-")) / (kp + km)
    gamma = kp * km / (kp + km)
    F = (
        10.0 * gamma / h * ufl.jump(uh) * ufl.jump(w)
        - ufl.dot(flux_u, n) * ufl.jump(w)
        - ufl.dot(flux_w, n) * ufl.jump(uh)
    ) * ufl.dS
    plain = UFLResidual(
        "plain", F, uh, names={simplex_domain.name: mesh, "kappa": kappa_h}
    )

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


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_nitsche_dirichlet(
    cell,
    box,
    compare,
    simplex_domain,
    create_dg_space,
    create_diffusivity_values,
    create_diffusivity,
):
    """Nitsche's terms of a boundary value on marked facets."""
    gdim = ufl.Cell(cell).topological_dimension
    mesh, V = create_dg_space(cell, 1)
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    domain = simplex_domain
    kappa_h, kappa = create_diffusivity(mesh, domain)
    xh, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    g, h = 1 + xh[gdim - 1], create_plain_facet_size(mesh)
    flux_u, flux_w = (
        kappa_h * ufl.dot(ufl.grad(uh), n),
        kappa_h * ufl.dot(ufl.grad(w), n),
    )
    F = (5.0 * kappa_h / h * (uh - g) * w - flux_u * w - (uh - g) * flux_w) * ufl.ds(1)
    names = {simplex_domain.name: mesh, "kappa": kappa_h}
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


def test_symmetric_interior_penalty(
    cell,
    box,
    compare,
    simplex_domain,
    create_dg_space,
    create_diffusivity_values,
    create_diffusivity,
):
    """The interior terms with their default weight, the symmetric interior penalty."""
    mesh, V = create_dg_space(cell, 2)
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    domain = simplex_domain
    kappa_h, kappa = create_diffusivity(mesh, domain)
    n = ufl.FacetNormal(mesh)("+")
    h = ufl.avg(ufl.CellVolume(mesh) / ufl.FacetArea(mesh))
    F = (
        10.0 * ufl.avg(kappa_h) / h * ufl.jump(uh) * ufl.jump(w)
        - ufl.dot(ufl.avg(kappa_h * ufl.grad(uh)), n) * ufl.jump(w)
        - ufl.dot(ufl.avg(kappa_h * ufl.grad(w)), n) * ufl.jump(uh)
    ) * ufl.dS
    names = {simplex_domain.name: mesh, "kappa": kappa_h}
    plain = UFLResidual("plain", F, uh, names=names)

    u = Field("u", domain, ("DG", 2))
    model = (
        InteriorPenalty("p", u, ufl.avg(kappa), 10.0)
        + InteriorConsistency("c", u, kappa)
        + InteriorSymmetry("s", u, kappa)
    )
    compare(
        plain,
        [plain.field],
        model,
        [u],
        box(cell),
        [create_diffusivity_values(plain, kappa, domain)],
    )


def test_interior_symmetry_of_another_quantity(
    cell,
    box,
    compare,
    simplex_domain,
    create_dg_space,
    create_diffusivity_values,
    create_diffusivity,
):
    """The jumps of a quantity other than the field, against the averaged flux."""
    mesh, V = create_dg_space(cell, 1)
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    domain = simplex_domain
    kappa_h, kappa = create_diffusivity(mesh, domain)
    n = ufl.FacetNormal(mesh)("+")
    qh = uh**2 + ufl.SpatialCoordinate(mesh)[0]
    flux_w = ufl.avg(kappa_h * ufl.grad(w))
    F = -ufl.jump(qh) * ufl.dot(flux_w, n) * ufl.dS
    names = {simplex_domain.name: mesh, "kappa": kappa_h}
    plain = UFLResidual("plain", F, uh, names=names)

    u = Field("u", domain, ("DG", 1))
    q = u**2 + ufl.SpatialCoordinate(domain)[0]
    model = InteriorSymmetry("a", u, kappa, quantity=q)
    compare(
        plain,
        [plain.field],
        model,
        [u],
        box(cell),
        [create_diffusivity_values(plain, kappa, domain)],
    )


def test_nitsche_symmetry_of_another_quantity(
    cell,
    box,
    compare,
    simplex_domain,
    create_dg_space,
    create_diffusivity_values,
    create_diffusivity,
):
    """A quantity other than the field, less its boundary value, against the flux."""
    gdim = ufl.Cell(cell).topological_dimension
    mesh, V = create_dg_space(cell, 1)
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    domain = simplex_domain
    kappa_h, kappa = create_diffusivity(mesh, domain)
    xh, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    qh, g = uh**2 + xh[0], 1 + xh[gdim - 1]
    F = -(qh - g) * kappa_h * ufl.dot(ufl.grad(w), n) * ufl.ds(1)
    names = {simplex_domain.name: mesh, "kappa": kappa_h}
    plain = UFLResidual("plain", F, uh, names=names, markers={"ds": {1: "Left"}})

    u = Field("u", domain, ("DG", 1))
    x = ufl.SpatialCoordinate(domain)
    q, value = u**2 + x[0], 1 + x[gdim - 1]
    model = NitscheSymmetry("a", u, kappa, value, ("Left",), quantity=q)
    compare(
        plain,
        [plain.field],
        model,
        [u],
        box(cell),
        [create_diffusivity_values(plain, kappa, domain)],
    )


def test_upwinding_in_convective_form(
    cell, box, compare, simplex_domain, create_dg_space
):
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
        "plain", F, uh, names={simplex_domain.name: mesh}, markers={"ds": {1: "Left"}}
    )

    domain = simplex_domain
    u = Field("u", domain, ("DG", 1))
    x = ufl.SpatialCoordinate(domain)
    beta = ufl.as_vector([1.0 + i + x[i] for i in range(gdim)])
    model = InteriorUpwinding("a", u, beta) + InflowBoundary(
        "b", u, beta, 1 + x[gdim - 1], markers=("Left",)
    )
    compare(plain, [plain.field], model, [u], box(cell))


def test_upwind_flux(cell, box, compare, simplex_domain, create_dg_space):
    """The upwind flux of the conservative form on the interior facets."""
    gdim = ufl.Cell(cell).topological_dimension
    mesh, V = create_dg_space(cell, 1)
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    xh = ufl.SpatialCoordinate(mesh)
    beta_h = ufl.as_vector([1.0 + i + xh[i] for i in range(gdim)])
    flux = ufl.dot(ufl.avg(beta_h), ufl.FacetNormal(mesh)("+"))
    F = (flux * ufl.avg(uh) + 0.5 * abs(flux) * ufl.jump(uh)) * ufl.jump(w) * ufl.dS
    plain = UFLResidual("plain", F, uh, names={simplex_domain.name: mesh})

    domain = simplex_domain
    u = Field("u", domain, ("DG", 1))
    x = ufl.SpatialCoordinate(domain)
    model = UpwindFlux("a", u, ufl.as_vector([1.0 + i + x[i] for i in range(gdim)]))
    compare(plain, [plain.field], model, [u], box(cell))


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


def create_distorted_square(n):
    """Create a unit square of bilinear quadrilaterals, not parallelograms.

    The vertices move by a smooth field that vanishes on the boundary and on
    the line x = 1/2, so the cells there still have facets on it.

    Args:
        n: The number of cells in each direction, even.

    Returns:
        The mesh.
    """
    mesh = dolfinx.mesh.create_unit_square(
        MPI.COMM_WORLD, n, n, dolfinx.mesh.CellType.quadrilateral
    )
    x = mesh.geometry.x
    bump = np.sin(2 * np.pi * x[:, 0]) * np.sin(2 * np.pi * x[:, 1])
    x[:, 0] += 0.3 / n * bump
    x[:, 1] += 0.3 / n * bump
    return mesh


@pytest.mark.parametrize("cell", ["triangle", "quadrilateral"])
def test_weighted_interior_penalty_converges_across_a_jump(cell, create_exact_solution):
    """Diffusion and reaction of a field of degree one across a jump, with the
    weighted interior penalty and Nitsche's terms: rate two, also on distorted
    quadrilaterals, where the size of the cells varies within them."""
    kappa_left, kappa_right = 0.1, 0.01
    domain = Domain("square", cell)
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
        if cell == "triangle":
            mesh = dolfinx.mesh.create_unit_square(
                MPI.COMM_WORLD, n, n, diagonal=dolfinx.mesh.DiagonalType.crossed
            )
        else:
            mesh = create_distorted_square(n)
        disc = discretize([model], DomainMaps({domain: MeshData(mesh)}))
        disc.set({kappa: halves})
        solution = Solver(disc[model]).solve()[0]
        y = ufl.SpatialCoordinate(mesh)
        errors.append(
            norm(solution - create_exact_solution(y, disc[kappa], kappa_left))
        )
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert rates.min() > 2 - 0.15
