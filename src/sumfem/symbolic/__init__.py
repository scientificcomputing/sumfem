"""The symbolic description of variational problems, without mesh data.

- :class:`Domain`: a symbolic description of a type of mesh, with named
  markers.
- :class:`Cartesian`, :class:`Cylindrical`, :class:`Spherical` and
  :class:`Weighted`: coordinate systems of domains, which weight their
  integrals, e.g. for axisymmetric or radially symmetric bodies.
- :class:`Field`, :class:`Parameter`, :class:`KnownCoefficient`: the named
  objects residuals and functionals are written with, with units, and the
  :class:`Indicator` of marked cells, from :meth:`Domain.indicator`, which
  :meth:`Domain.piecewise` builds expressions with a value per region from,
  and the :class:`CellCentroid` coordinates of :attr:`Domain.centroids`,
  which the discretization fills from the mesh.
- :class:`Residual`: a reusable contribution to a residual, summed with
  ``+`` into a :class:`ResidualSum`.
- :class:`Functional`: a reusable contribution to a scalar functional,
  summed into a :class:`FunctionalSum`, whose variation is a residual.
- :class:`UFLResidual`: a residual from plain UFL forms, as written for
  DOLFINx.
- :func:`build_system`: turns a residual into blocked residual and
  Jacobian forms, optionally in dimensionless form.
- :func:`Dt` and :class:`Clock`: semi-discrete transient terms.
- :class:`DirichletBC`: boundary conditions by marker name.
- :func:`check_units`, :func:`equation_scales` and :func:`pi_groups`:
  dimensional analysis with ``ufl_units``, and physical constants such as
  :data:`BOLTZMANN`, :data:`FARADAY` and :data:`GAS_CONSTANT`, and
  :func:`boltzmann_constant` for forms.
"""

from ..error_handling import ComponentError, SystemBuildError
from .bcs import DirichletBC
from .components import (
    Component,
    ExpressionOrDefault,
    ExpressionOrValue,
    Functional,
    FunctionalSum,
    Jacobian,
    JacobianSum,
    Residual,
    ResidualSum,
    expression_or_parameter,
    input_or_parameter,
)
from .constants import BOLTZMANN, FARADAY, GAS_CONSTANT, boltzmann_constant
from .coordinates import (
    Cartesian,
    CoordinateSystem,
    Cylindrical,
    Spherical,
    Weighted,
    apply_coordinates,
)
from .coupling import Sequential
from .domains import Domain, Subdomain
from .expressions import as_expr
from .system import System, build_system
from .terminals import (
    CellCentroid,
    Field,
    Indicator,
    KnownCoefficient,
    Parameter,
    value_at_defaults,
)
from .time import Clock, Dt
from .transfer import Assignment, Interpolation, Transfer, Transferable
from .ufl_forms import UFLResidual
from .units import (
    PiGroup,
    UnitError,
    check_units,
    equation_dimensions,
    equation_scales,
    pi_groups,
)

__all__ = [
    "BOLTZMANN",
    "FARADAY",
    "GAS_CONSTANT",
    "Cartesian",
    "CoordinateSystem",
    "Cylindrical",
    "Spherical",
    "Weighted",
    "apply_coordinates",
    "ComponentError",
    "SystemBuildError",
    "Dt",
    "Clock",
    "Component",
    "Functional",
    "ExpressionOrDefault",
    "ExpressionOrValue",
    "expression_or_parameter",
    "input_or_parameter",
    "FunctionalSum",
    "Jacobian",
    "JacobianSum",
    "ResidualSum",
    "DirichletBC",
    "Subdomain",
    "Sequential",
    "Transfer",
    "Assignment",
    "Interpolation",
    "Transferable",
    "UFLResidual",
    "Domain",
    "Field",
    "KnownCoefficient",
    "Indicator",
    "CellCentroid",
    "Residual",
    "Parameter",
    "PiGroup",
    "System",
    "UnitError",
    "as_expr",
    "boltzmann_constant",
    "build_system",
    "check_units",
    "equation_dimensions",
    "equation_scales",
    "pi_groups",
    "value_at_defaults",
]
