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
    Stokes,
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


def create_plain_stress(viscosity, u):
    """Create the viscous stress of a velocity in plain UFL.

    Args:
        viscosity: The dynamic viscosity.
        u: The velocity.

    Returns:
        The stress ``2 mu epsilon(u)``.
    """
    return 2 * viscosity * ufl.sym(ufl.grad(u))


def create_stress_flux(viscosity):
    """Create the viscous flux of the stress, as the models take it.

    Args:
        viscosity: The dynamic viscosity.

    Returns:
        The flux ``F(u, grad_u) = 2 mu sym(grad_u)``.
    """
    return lambda u, grad_u: 2 * viscosity * ufl.sym(grad_u)


def create_diffusive_flux(diffusivity):
    """Create the viscous flux of a scalar diffusivity, as the models take it.

    Args:
        diffusivity: The diffusivity.

    Returns:
        The flux ``F(u, grad_u) = kappa grad_u``.
    """
    return lambda u, grad_u: diffusivity * grad_u


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_weighted_interior_stress_penalty(
    cell,
    box,
    compare,
    simplex_domain,
    create_dg_space,
    create_diffusivity_values,
    create_diffusivity,
):
    """The weighted averages of the viscous stress, and the penalty, of a
    viscosity that jumps: the symmetry term from the homogeneity tensor is the
    consistency term with its arguments swapped."""
    gdim = ufl.Cell(cell).topological_dimension
    mesh, V = create_dg_space(cell, 2, shape=(gdim,))
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    domain = simplex_domain
    mu_h, mu = create_diffusivity(mesh, domain)
    mp, mm = mu_h("+"), mu_h("-")
    n, h = ufl.FacetNormal(mesh)("+"), ufl.avg(create_plain_facet_size(mesh))

    def average(v):
        """The average of the stress weighted by the other side's viscosity."""
        stress = create_plain_stress(mu_h, v)
        return (mm * stress("+") + mp * stress("-")) / (mp + mm)

    gamma = mp * mm / (mp + mm)
    F = (
        10.0 * gamma / h * ufl.inner(ufl.jump(uh), ufl.jump(w))
        - ufl.inner(ufl.dot(average(uh), n), ufl.jump(w))
        - ufl.inner(ufl.dot(average(w), n), ufl.jump(uh))
    ) * ufl.dS
    plain = UFLResidual(
        "plain", F, uh, names={simplex_domain.name: mesh, "kappa": mu_h}
    )

    u = Field("u", domain, ("DG", 2, (gdim,)))
    model = WeightedInteriorPenalty("a", u, mu, 10.0, flux=create_stress_flux(mu))
    compare(
        plain,
        [plain.field],
        model,
        [u],
        box(cell),
        [create_diffusivity_values(plain, mu, domain)],
    )


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_nitsche_stress_dirichlet(
    cell,
    box,
    compare,
    simplex_domain,
    create_dg_space,
    create_diffusivity_values,
    create_diffusivity,
):
    """Nitsche's terms of a boundary velocity with the viscous stress: the
    symmetry term from the homogeneity tensor is the consistency term with its
    arguments swapped."""
    gdim = ufl.Cell(cell).topological_dimension
    mesh, V = create_dg_space(cell, 1, shape=(gdim,))
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    domain = simplex_domain
    mu_h, mu = create_diffusivity(mesh, domain)
    xh, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    g = ufl.as_vector([1 + (i + 1) * xh[gdim - 1] for i in range(gdim)])
    h = create_plain_facet_size(mesh)
    F = (
        5.0 * mu_h / h * ufl.inner(uh - g, w)
        - ufl.inner(ufl.dot(create_plain_stress(mu_h, uh), n), w)
        - ufl.inner(uh - g, ufl.dot(create_plain_stress(mu_h, w), n))
    ) * ufl.ds(1)
    names = {simplex_domain.name: mesh, "kappa": mu_h}
    plain = UFLResidual("plain", F, uh, names=names, markers={"ds": {1: "Left"}})

    u = Field("u", domain, ("DG", 1, (gdim,)))
    x = ufl.SpatialCoordinate(domain)
    value = ufl.as_vector([1 + (i + 1) * x[gdim - 1] for i in range(gdim)])
    flux = create_stress_flux(mu)
    model = NitscheDirichlet("a", u, mu, value, 5.0, markers=("Left",), flux=flux)
    compare(
        plain,
        [plain.field],
        model,
        [u],
        box(cell),
        [create_diffusivity_values(plain, mu, domain)],
    )


def create_skew_matrix(gdim):
    """Create a matrix that is not symmetric, but for intervals.

    Args:
        gdim: The dimension.

    Returns:
        The matrix with ones on the diagonal and ``(i - j) / 2`` off it.
    """
    return ufl.as_matrix(
        [[1.0 if i == j else (i - j) / 2 for j in range(gdim)] for i in range(gdim)]
    )


def test_nonlinear_flux_takes_the_homogeneity_tensor(
    cell,
    box,
    compare,
    simplex_domain,
    create_dg_space,
    create_diffusivity_values,
    create_diffusivity,
):
    """The symmetry terms of the flux ``kappa (1 + u^2) K grad(u)``, with ``K``
    not symmetric: the adjoint flux is ``kappa (1 + q^2) K^T grad(w)``, at the
    field inside and at the boundary value on the boundary, not the flux of
    the test function."""
    gdim = ufl.Cell(cell).topological_dimension
    mesh, V = create_dg_space(cell, 2)
    uh, w = ufl.Coefficient(V), ufl.TestFunction(V)
    domain = simplex_domain
    kappa_h, kappa = create_diffusivity(mesh, domain)
    K = create_skew_matrix(gdim)
    kp, km = kappa_h("+"), kappa_h("-")
    xh, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    h = create_plain_facet_size(mesh)
    g = 1 + xh[gdim - 1]

    def average(v):
        """The average weighted by the other side's diffusivity."""
        return (km * v("+") + kp * v("-")) / (kp + km)

    flux_u = kappa_h * (1 + uh**2) * ufl.dot(K, ufl.grad(uh))
    adjoint = kappa_h * (1 + uh**2) * ufl.dot(K.T, ufl.grad(w))
    boundary_adjoint = kappa_h * (1 + g**2) * ufl.dot(K.T, ufl.grad(w))
    gamma = kp * km / (kp + km)
    F = (
        10.0 * gamma / ufl.avg(h) * ufl.jump(uh) * ufl.jump(w)
        - ufl.dot(average(flux_u), n("+")) * ufl.jump(w)
        - ufl.dot(average(adjoint), n("+")) * ufl.jump(uh)
    ) * ufl.dS + (
        5.0 * kappa_h / h * (uh - g) * w
        - ufl.dot(flux_u, n) * w
        - ufl.dot(boundary_adjoint, n) * (uh - g)
    ) * ufl.ds(1)
    names = {simplex_domain.name: mesh, "kappa": kappa_h}
    plain = UFLResidual("plain", F, uh, names=names, markers={"ds": {1: "Left"}})

    u = Field("u", domain, ("DG", 2))
    value = 1 + ufl.SpatialCoordinate(domain)[gdim - 1]

    def flux(v, grad_v):
        """The nonlinear, anisotropic flux."""
        return kappa * (1 + v**2) * ufl.dot(K, grad_v)

    model = WeightedInteriorPenalty("a", u, kappa, 10.0, flux=flux) + NitscheDirichlet(
        "b", u, kappa, value, 5.0, markers=("Left",), flux=flux
    )
    compare(
        plain,
        [plain.field],
        model,
        [u],
        box(cell),
        [create_diffusivity_values(plain, kappa, domain)],
    )


def test_stokes_flux_adds_the_pressure_on_the_facets(
    cell,
    box,
    compare,
    simplex_domain,
    create_dg_space,
    create_diffusivity_values,
    create_diffusivity,
):
    """Discontinuous Stokes flow with the facet terms of
    :meth:`Stokes.viscous_flux`: its pressure adds the averaged pressure
    against the normal jumps of the test function, and the pressure against
    its normal component on the boundary."""
    gdim = ufl.Cell(cell).topological_dimension
    mesh, V = create_dg_space(cell, 2, shape=(gdim,))
    _, Q = create_dg_space(cell, 1)
    Q = ufl.FunctionSpace(mesh, Q.ufl_element())
    uh, ph = ufl.Coefficient(V), ufl.Coefficient(Q)
    w, r = ufl.TestFunctions(ufl.MixedFunctionSpace(V, Q))
    domain = simplex_domain
    mu_h, mu = create_diffusivity(mesh, domain)
    mp, mm = mu_h("+"), mu_h("-")
    xh, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    h = create_plain_facet_size(mesh)
    g = ufl.as_vector([1 + (i + 1) * xh[gdim - 1] for i in range(gdim)])
    identity = ufl.Identity(gdim)

    def average(v):
        """The average weighted by the other side's viscosity."""
        return (mm * v("+") + mp * v("-")) / (mp + mm)

    stress_u = create_plain_stress(mu_h, uh) - ph * identity
    stress_w = create_plain_stress(mu_h, w)
    gamma = mp * mm / (mp + mm)
    F = (
        ufl.inner(create_plain_stress(mu_h, uh), ufl.sym(ufl.grad(w))) * ufl.dx
        - ph * ufl.div(w) * ufl.dx
        - ufl.div(uh) * r * ufl.dx
        + (
            10.0 * gamma / ufl.avg(h) * ufl.inner(ufl.jump(uh), ufl.jump(w))
            - ufl.inner(ufl.dot(average(stress_u), n("+")), ufl.jump(w))
            - ufl.inner(ufl.dot(average(stress_w), n("+")), ufl.jump(uh))
        )
        * ufl.dS
        + (
            5.0 * mu_h / h * ufl.inner(uh - g, w)
            - ufl.inner(ufl.dot(stress_u, n), w)
            - ufl.inner(uh - g, ufl.dot(stress_w, n))
        )
        * ufl.ds(1)
    )
    names = {simplex_domain.name: mesh, "kappa": mu_h, "u": uh, "p": ph}
    plain = UFLResidual("plain", F, [uh, ph], names=names, markers={"ds": {1: "Left"}})

    u = Field("u", domain, ("DG", 2, (gdim,)))
    p = Field("p", domain, ("DG", 1))
    x = ufl.SpatialCoordinate(domain)
    value = ufl.as_vector([1 + (i + 1) * x[gdim - 1] for i in range(gdim)])
    flow = Stokes("flow", u, p, mu)
    flux = flow.viscous_flux
    model = (
        flow
        + WeightedInteriorPenalty("interior", u, mu, 10.0, flux=flux)
        + NitscheDirichlet("wall", u, mu, value, 5.0, markers=("Left",), flux=flux)
    )
    compare(
        plain,
        plain.unknowns,
        model,
        [u, p],
        box(cell),
        [create_diffusivity_values(plain, mu, domain)],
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
        + InteriorConsistency("c", u, create_diffusive_flux(kappa))
        + InteriorSymmetry("s", u, create_diffusive_flux(kappa))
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
    model = InteriorSymmetry("a", u, create_diffusive_flux(kappa), quantity=q)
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
    flux = create_diffusive_flux(kappa)
    model = NitscheSymmetry("a", u, flux, value, ("Left",), quantity=q)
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
