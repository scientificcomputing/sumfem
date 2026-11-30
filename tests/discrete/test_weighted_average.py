"""The weighted-average method of Ern, Stephansen and Zunino across a jump.

The method in plain UFL, ``tests/ufl_files/weighted_average.py``, with a
diffusivity ``K`` that jumps between the left and the right half of the unit
square. The plain DG0 diffusivity of the file is replaced by a known
coefficient in DG0, set after discretization by interpolating the
diffusivity of each half. Its interior facet terms take ``K("+")`` and
``K("-")``, the values of the two cells of each facet.

The manufactured solution has a boundary layer at the outflow, scaled by
``K_L / K``: since ``cos(pi x)`` vanishes at ``x = 1/2``, both the solution
and its flux ``K du/dx`` are continuous across the jump.
"""

import pathlib
import runpy

from mpi4py import MPI

import dolfinx.mesh
import numpy as np
import pytest
import ufl

from sumfem.discrete import DomainMaps, MeshData, discretize
from sumfem.post_processing import error
from sumfem.solvers import Solver
from sumfem.symbolic import Domain, KnownCoefficient, UFLResidual

UFL_FILE = pathlib.Path(__file__).parents[1] / "ufl_files" / "weighted_average.py"
"""The method in plain UFL, with discontinuous elements of degree one."""

KAPPA_L = 0.1
"""The diffusivity of the left half."""

SPEED = 0.1
"""The speed of the flow, upwards."""

WIDTH = 0.1
"""The width of the boundary layer of the manufactured solution at y = 1."""

REACTION = 0.1
"""The reaction coefficient."""

PENALTY = 10.0
"""The penalty constant."""


def create_exact_solution(x, kappa):
    """Create the manufactured solution, continuous with its flux across the jump.

    Args:
        x: The spatial coordinates.
        kappa: The diffusivity, constant on each half.

    Returns:
        The solution, scaled by ``K_L / K``.
    """
    layer = (1 - ufl.exp((x[1] - 1) / WIDTH)) / (1 - np.exp(-2 / WIDTH))
    solution = ufl.cos(ufl.pi * x[0]) * (layer + 0.5 * ufl.sin(ufl.pi * x[1]))
    return KAPPA_L / kappa * solution


@pytest.mark.parametrize("contrast", [10.0, 0.1])
def test_the_weighted_average_problem_converges_across_a_jump(contrast):
    """The rate of degree plus one, as without a jump, for a right half of
    larger or smaller diffusivity, where the mesh resolves the flow on both
    sides."""
    plain = runpy.run_path(str(UFL_FILE))
    domain = Domain("square", "triangle")
    kappa = KnownCoefficient("kappa", domain, ("DG", 0))
    x = ufl.SpatialCoordinate(domain)
    beta = ufl.as_vector((0.0, SPEED))
    exact = create_exact_solution(x, kappa)
    source = (
        -ufl.div(kappa * ufl.grad(exact))
        + ufl.dot(beta, ufl.grad(exact))
        + REACTION * exact
    )
    values = {
        "kappa": kappa,
        "f": source,
        "g": exact,
        "beta": beta,
        "mu": ufl.as_ufl(REACTION),
        "alpha": ufl.as_ufl(PENALTY),
    }
    model = UFLResidual(
        "weighted_average",
        plain["residual"],
        plain["u"],
        domains={plain["mesh"]: domain},
        terminals={plain[name]: value for name, value in values.items()},
    )

    halves = ufl.conditional(ufl.lt(x[0], 0.5), KAPPA_L, KAPPA_L * contrast)
    errors = []
    # Even numbers of cells, so that the line between the halves lies on facets
    for n in (16, 32, 64):
        mesh = dolfinx.mesh.create_unit_square(
            MPI.COMM_WORLD, n, n, diagonal=dolfinx.mesh.DiagonalType.crossed
        )
        disc = discretize([model], DomainMaps({domain: MeshData(mesh)}))
        disc.set({kappa: halves})
        (solution,) = Solver(disc[model]).solve()
        y = ufl.SpatialCoordinate(mesh)
        errors.append(error(solution, create_exact_solution(y, disc[kappa])))
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert rates.min() > 2 - 0.15
