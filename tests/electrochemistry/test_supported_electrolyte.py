"""A supporting electrolyte with a manufactured solution."""

from mpi4py import MPI

import dolfinx.mesh
import numpy as np
import ufl

from sumfem.discrete import DomainMaps, MeshData, discretize
from sumfem.electrochemistry import (
    ElectrolyteConduction,
    Ion,
    NernstPlanck,
    Region,
    SupportedElectrolyte,
)
from sumfem.models import Source
from sumfem.post_processing import error
from sumfem.solvers import Solver
from sumfem.symbolic import DirichletBC, Domain, Field

POROSITY = 0.8
"""The porosity, whose Bruggeman factor corrects conduction and diffusion."""

CONDUCTIVITY = 2.0
"""The conductivity of the solution."""

IONS = {"V2": (2, 0.1), "V3": (3, 0.2)}
"""The charge and diffusivity of each ion, large enough for a smooth solution."""


def create_square(n: int) -> MeshData:
    """Create a unit square of n x n cells, with its boundary marked.

    Args:
        n: The number of cells along each side.

    Returns:
        The mesh data, with the facet marker ``"Boundary"``.
    """
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, n, n)
    return MeshData.from_locators(
        mesh, {1: {"Boundary": lambda x: np.full(x.shape[1], True)}}, boundary=True
    )


def create_exact(x):
    """Create the manufactured potential and concentrations.

    Args:
        x: The spatial coordinate.

    Returns:
        The exact solution of each unknown, by name.
    """
    return {
        "phi": 0.1 * ufl.sin(ufl.pi * x[0]) * ufl.cos(ufl.pi * x[1]),
        "V2": 1.0 + 0.5 * ufl.sin(ufl.pi * x[0]) * x[1] ** 2,
        "V3": 2.0 + x[0] * ufl.cos(ufl.pi * x[1]),
    }


def create_velocity(x):
    """Create a velocity with divergence, which advects V2+.

    Args:
        x: The spatial coordinate.

    Returns:
        The velocity.
    """
    return ufl.as_vector((1.0 + x[0], 0.5 * x[1]))


def solve(n: int) -> dict[str, float]:
    """Solve the supported electrolyte's equations for the manufactured solution.

    The potential solves :math:`-\\nabla \\cdot (f \\kappa \\nabla \\phi) = s`.
    V2+ solves :math:`\\nabla \\cdot (-f D \\nabla c + \\mathbf{u} c) = s`, and
    V3+ the same without flow. The sources follow from the exact solution,
    without migration, and the exact solution gives the Dirichlet
    conditions on the whole boundary.

    Args:
        n: The number of cells along each side.

    Returns:
        The L2 error of each unknown, by name.
    """
    domain = Domain("square", "triangle")
    x = ufl.SpatialCoordinate(domain)
    exact = create_exact(x)
    u = create_velocity(x)
    phi = Field("phi", domain, ("Lagrange", 2))
    fields = {name: Field(f"c_{name}", domain, ("Lagrange", 2)) for name in IONS}
    ions = [Ion(name, *IONS[name], field) for name, field in fields.items()]
    electrolyte = SupportedElectrolyte("e", domain, ions, conductivity=CONDUCTIVITY)
    region = Region(porosity=POROSITY)
    f = POROSITY**1.5

    model = ElectrolyteConduction("charge", phi, electrolyte, region)
    model += Source(
        "charge_source",
        phi,
        source=-ufl.div(f * CONDUCTIVITY * ufl.grad(exact["phi"])),
    )
    for name, c in fields.items():
        velocity = u if name == "V2" else None
        model += NernstPlanck(
            name, electrolyte[name], electrolyte, phi, (region,), velocity=velocity
        )
        flux = -f * IONS[name][1] * ufl.grad(exact[name])
        if velocity is not None:
            flux += velocity * exact[name]
        model += Source(f"{name}_source", c, source=ufl.div(flux))

    unknowns = {"phi": phi, **fields}
    bcs = [DirichletBC(v, "Boundary", exact[name]) for name, v in unknowns.items()]
    disc = discretize([model], DomainMaps({"square": create_square(n)}))
    Solver(disc[model], bcs).solve()
    return {
        name: error(disc.function(field), lambda y, name=name: create_exact(y)[name])
        for name, field in unknowns.items()
    }


def test_a_supported_electrolyte_converges_without_migration():
    """Quadratic elements converge at third order in the L2 norm for every
    unknown. Migration, or a current of diffusion, in the models would
    break the sources, which have none, and stop the convergence."""
    coarse, fine = solve(4), solve(8)
    for name in coarse:
        rate = np.log2(coarse[name] / fine[name])
        assert rate > 2.8, (name, coarse[name], fine[name], rate)
