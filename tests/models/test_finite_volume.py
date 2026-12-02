"""The finite volume models of piecewise constants against plain UFL, and
their convergence.

Each model is compared with its terms written in plain UFL, on fields of
piecewise constants and a diffusivity constant in each cell, so that it
jumps between cells. The convergence test solves with the models.
"""

from mpi4py import MPI

import dolfinx.mesh
import numpy as np
import pytest
import ufl
from basix.ufl import element

from sumfem.discrete import DomainMaps, MeshData, discretize
from sumfem.models import (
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
from sumfem.symbolic import Domain, Field, KnownCoefficient, UFLResidual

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
