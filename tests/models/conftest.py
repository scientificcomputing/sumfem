"""Fixtures of the tests of the discontinuous Galerkin and finite volume models."""

import pytest
import ufl
from basix.ufl import element

from sumfem.symbolic import Domain, KnownCoefficient


@pytest.fixture(params=["interval", "triangle", "tetrahedron"])
def cell(request):
    """The cell type of a comparison: a simplex, where FFCx evaluates the cell
    volume of the sizes and distances of the models."""
    return request.param


@pytest.fixture
def simplex_domain(cell):
    """The symbolic domain of the model, whose name the plain UFL residual
    maps to its mesh, see ``compare``."""
    return Domain("box", cell)


@pytest.fixture
def create_dg_space():
    """The creator of a plain UFL mesh and a space of discontinuous elements."""

    def create(cell, degree, shape=()):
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
        space = element("DG", cell, degree, shape=shape)
        return mesh, ufl.FunctionSpace(mesh, space)

    return create


@pytest.fixture
def create_diffusivity():
    """The creator of a diffusivity constant in each cell for both formulations."""

    def create(mesh, domain):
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

    return create


@pytest.fixture
def create_diffusivity_values():
    """The creator of the values of the diffusivity of both formulations."""

    def create(plain, kappa, domain):
        """Create the values of the diffusivity of both formulations.

        Args:
            plain: The ``UFLResidual``, whose diffusivity is named ``"kappa"``.
            kappa: The model's known coefficient.
            domain: The symbolic domain of the model.

        Returns:
            The values of each, an expression of the coordinates interpolated
            into each cell, so that it jumps between cells.
        """
        xh = ufl.SpatialCoordinate(plain.unknowns[0].domain)
        x = ufl.SpatialCoordinate(domain)
        return {"plain.kappa": 1 + 3 * xh[0] ** 2}, {kappa: 1 + 3 * x[0] ** 2}

    return create


@pytest.fixture
def create_exact_solution():
    """The creator of a solution across a jump of the diffusivity at x = 1/2."""

    def create(x, kappa, kappa_left):
        """Create a solution that varies along a jump at x = 1/2, continuous
        with its flux.

        Args:
            x: The spatial coordinates.
            kappa: The diffusivity, constant on each half.
            kappa_left: The diffusivity of the left half.

        Returns:
            The solution.
        """
        return ufl.sin(ufl.pi * x[1]) * (1 + kappa_left * (x[0] - 0.5) / kappa)

    return create
