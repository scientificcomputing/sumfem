"""Convergence of the finite volume transport of an ion at a closed boundary.

On a closed boundary, the ion has no flux, so its diffusion carries back
whatever its drift carries across. Where the drift crosses the boundary, by
migration, the normal derivative of the concentration does not vanish, and
the fit of the least-squares gradient takes it from this balance.
"""

from mpi4py import MPI

import dolfinx.fem
import numpy as np
import scipy.constants
import ufl

from sumfem.discrete import DomainMaps, discretize
from sumfem.electrochemistry import Electrolyte, FiniteVolumeNernstPlanck, Ion, Region
from sumfem.models import Source
from sumfem.solvers import Solver
from sumfem.symbolic import Domain, Field, KnownCoefficient, build_system

from ..conftest import create_unit_box

DECAY = 2.0
"""The rate of decay of the concentration towards the top, in 1/m."""


def create_errors(cells: int) -> tuple[float, float]:
    """Solve the transport of an ion that migrates across a closed bottom.

    The potential drives the ion towards the bottom, and the concentration
    decays away from it at the rate that makes its diffusion carry back
    what migration carries, so that the ion has no flux across any line of
    constant y. The source follows from the exact concentration and
    potential. The other sides are inlets with the exact value.

    Args:
        cells: The number of cells along each side of the unit square.

    Returns:
        The L2 norms of the errors of the cell values, at the centroids, and
        of the least-squares gradient.
    """
    F = scipy.constants.physical_constants["Faraday constant"][0]
    R, T, D, z = scipy.constants.R, 298.15, 1.0, 1
    domain = Domain("square", "triangle")
    c = Field("c", domain, ("DG", 0))
    G = Field("G", domain, ("DG", 0, (2,)))
    phi = Field("phi", domain, ("Lagrange", 1))
    centroids = KnownCoefficient("centroids", domain, ("DG", 0, (2,)))
    electrolyte = Electrolyte("e", domain, [Ion("A", z, D, c), Ion("B", -1, 1.0)])
    x = ufl.SpatialCoordinate(domain)
    exact = (1 + x[0] ** 2) * ufl.exp(-DECAY * x[1])
    potential = DECAY * R * T / (z * F) * x[1]
    drift = -z * F / (R * T) * D * ufl.grad(potential)
    flux = -D * ufl.grad(exact) + drift * exact
    model = FiniteVolumeNernstPlanck(
        "A",
        electrolyte["A"],
        electrolyte,
        phi,
        [Region()],
        G,
        centroids,
        inlet=("Left", "Right", "Top"),
        inlet_value=exact,
        closed=("Bottom",),
    ) + Source("source", c, ufl.div(flux))
    system = build_system(model)
    disc = discretize(
        [system], DomainMaps({domain: create_unit_box("triangle", cells)})
    )
    disc.set({centroids: x, phi: potential})
    Solver(disc[system]).solve()
    c_h, G_h = disc.function(c), disc.function(G)
    space = c_h.function_space
    at_centroids = dolfinx.fem.Function(space)
    at_centroids.interpolate(
        dolfinx.fem.Expression(disc[exact], space.element.interpolation_points)
    )
    gradient = G_h - disc[ufl.grad(exact)]

    def norm(squared: ufl.core.expr.Expr) -> float:
        """The square root of the integral of a square over the mesh."""
        form = dolfinx.fem.form(squared * ufl.dx(domain=space.mesh))
        return np.sqrt(
            space.mesh.comm.allreduce(dolfinx.fem.assemble_scalar(form), op=MPI.SUM)
        )

    return norm((c_h - at_centroids) ** 2), norm(ufl.inner(gradient, gradient))


def test_a_closed_boundary_keeps_the_gradient_first_order():
    """The cell values and the least-squares gradient converge at first
    order, with the fit taking the normal derivative of the balance of
    diffusion and migration on the closed bottom."""
    errors = np.array([create_errors(cells) for cells in (8, 16, 32)])
    rates = np.log2(errors[:-1] / errors[1:])
    assert np.all(rates > 0.8)
