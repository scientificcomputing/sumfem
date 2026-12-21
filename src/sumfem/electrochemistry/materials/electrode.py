"""Porous electrodes, and the regions of a cell filled with electrolyte.

:class:`PorousMedium` is a porous electrode filled with electrolyte: its
porosity, the conductivity of its solid, its specific area and its resistance
to the flow. :class:`PorousElectrode` is one of carbon fibers, whose
resistance to the flow follows from the fibers. A :class:`Region` is a part of
a cell filled with electrolyte, the pores of an electrode or a free channel,
with the porosity that weights storage and corrects transport.
"""

from __future__ import annotations

import dataclasses

import sympy.physics.units as syu
import ufl

from sumfem.models import bruggeman, ergun_coefficient, kozeny_carman
from sumfem.symbolic import Domain, ExpressionOrDefault, expression_or_parameter

__all__ = ["PorousElectrode", "PorousMedium", "Region"]


@dataclasses.dataclass(frozen=True)
class Region:
    """Cells filled with electrolyte: free electrolyte, or an electrode's pores.

    Attributes:
        markers: Cell markers of the region. Empty for the whole domain.
        porosity: Porosity of a porous electrode. Defaults to one, for free
            electrolyte.
        bruggeman_exponent: Exponent of the Bruggeman correction of
            transport in the pores.
    """

    markers: tuple[str, ...] = ()
    porosity: ufl.core.expr.Expr | float = 1.0
    bruggeman_exponent: float = 1.5

    @property
    def storage(self) -> ufl.core.expr.Expr | float:
        """Volume fraction of electrolyte, the porosity."""
        return self.porosity

    @property
    def transport(self) -> ufl.core.expr.Expr | float:
        r"""Correction factor :math:`f` of the diffusivities, :math:`\varepsilon^b`.

        Bruggeman's correction, one in free electrolyte, with porosity one.
        A measured tortuosity :math:`\tau` gives the factor of the pores
        instead as

        .. math::
           :label: region-tortuosity-factor

           f = \frac{\varepsilon}{\tau}.

        For a uniform porosity, the exponent

        .. math::
           :label: region-tortuosity-exponent

           b = \frac{\ln(\varepsilon / \tau)}{\ln \varepsilon}

        makes :math:`\varepsilon^b` equal to :eq:`region-tortuosity-factor`.
        """
        return bruggeman(1.0, self.porosity, self.bruggeman_exponent)


class PorousMedium:
    r"""A porous electrode filled with electrolyte.

    Each property is an expression, used as given, e.g. a field of another
    model such as the porosity of a compressed felt or a conductivity of the
    temperature, or the default of the parameter ``"<name>.<property>"``,
    such as ``"<name>.porosity"``, in SI units or a quantity with units,
    e.g. ``1e-10 * syu.m**2``, see
    :func:`~sumfem.symbolic.expression_or_parameter`. Models that share an
    electrode share these. A parameter without a default value must be set
    on the discretization before it is used.

    Args:
        name: Prefix of the parameter names.
        domain: The domain of the parameters.
        markers: Cell markers of the electrode. Empty for the whole domain.
        porosity: The porosity.
        conductivity: The conductivity of the solid, in S/m.
        specific_area: The specific area, in 1/m.
        permeability: The permeability, in m^2, e.g. fitted to measured
            pressure drops.
        forchheimer: The inertial drag coefficient of Forchheimer's drag, in
            1/m, see :func:`~sumfem.models.ergun_coefficient`.
        bruggeman_exponent: Exponent :math:`b` of the Bruggeman correction
            :math:`\varepsilon^b` of transport in the pores, see
            :attr:`Region.transport`.
    """

    _markers: tuple[str, ...]
    """Cell markers of the electrode."""

    _porosity: ufl.core.expr.Expr
    """Porosity."""

    _conductivity: ufl.core.expr.Expr
    """Conductivity of the solid."""

    _specific_area: ufl.core.expr.Expr
    """Specific area."""

    _permeability: ufl.core.expr.Expr
    """Permeability."""

    _forchheimer: ufl.core.expr.Expr
    """Inertial drag coefficient of Forchheimer's drag."""

    _bruggeman_exponent: float
    """Exponent of the Bruggeman correction of transport in the pores."""

    def __init__(
        self,
        name: str,
        domain: Domain,
        markers: tuple[str, ...] = (),
        porosity: ExpressionOrDefault = None,
        conductivity: ExpressionOrDefault = None,
        specific_area: ExpressionOrDefault = None,
        permeability: ExpressionOrDefault = None,
        forchheimer: ExpressionOrDefault = None,
        bruggeman_exponent: float = Region.bruggeman_exponent,
    ):
        self._markers = tuple(markers)
        self._bruggeman_exponent = bruggeman_exponent
        self._porosity = expression_or_parameter(
            f"{name}.porosity", porosity, domain, doc="Porosity"
        )
        self._conductivity = expression_or_parameter(
            f"{name}.conductivity",
            conductivity,
            domain,
            unit=syu.siemens / syu.m,
            doc="Conductivity of the solid",
        )
        self._specific_area = expression_or_parameter(
            f"{name}.specific_area",
            specific_area,
            domain,
            unit=1 / syu.m,
            doc="Specific area",
        )
        self._permeability = expression_or_parameter(
            f"{name}.permeability",
            permeability,
            domain,
            unit=syu.m**2,
            doc="Permeability",
        )
        self._forchheimer = expression_or_parameter(
            f"{name}.forchheimer",
            forchheimer,
            domain,
            unit=1 / syu.m,
            doc="Inertial drag coefficient of Forchheimer's drag",
        )

    @property
    def markers(self) -> tuple[str, ...]:
        """Cell markers of the electrode."""
        return self._markers

    @property
    def region(self) -> Region:
        """The electrolyte-filled pores, as a region."""
        return Region(self._markers, self._porosity, self._bruggeman_exponent)

    @property
    def porosity(self) -> ufl.core.expr.Expr:
        """Porosity."""
        return self._porosity

    @property
    def specific_area(self) -> ufl.core.expr.Expr:
        """Specific area."""
        return self._specific_area

    def effective_conductivity(self) -> ufl.core.expr.Expr:
        r"""Bruggeman's conductivity of the solid.

        That is :math:`\sigma_\text{eff} = (1 - \varepsilon)^{3/2} \sigma`, with
        the conductivity :math:`\sigma` of the solid and the porosity
        :math:`\varepsilon`.
        """
        return bruggeman(self._conductivity, 1.0 - self._porosity)

    def permeability(self) -> ufl.core.expr.Expr:
        """Permeability."""
        return self._permeability

    def forchheimer(self) -> ufl.core.expr.Expr:
        """Inertial drag coefficient of Forchheimer's drag."""
        return self._forchheimer


class PorousElectrode(PorousMedium):
    r"""A porous electrode of carbon fibers, filled with electrolyte.

    The fibers give its resistance to the flow: Kozeny and Carman's
    permeability of the fibers, :func:`~sumfem.models.kozeny_carman`, and
    Ergun's inertial drag coefficient, :func:`~sumfem.models.ergun_coefficient`,
    an estimate for fibers. The properties are those of :class:`PorousMedium`.

    Args:
        name: Prefix of the parameter names.
        domain: The domain of the parameters.
        markers: Cell markers of the electrode. Empty for the whole domain.
        porosity: The porosity.
        conductivity: The conductivity of the fiber material, in S/m.
        specific_area: The specific area, in 1/m.
        fiber_diameter: The fiber diameter, in m.
        kozeny_carman_constant: The Kozeny-Carman constant.
        pore_length: The characteristic pore length of Ergun's drag, in m.
        bruggeman_exponent: Exponent :math:`b` of the Bruggeman correction
            :math:`\varepsilon^b` of transport in the pores, see
            :attr:`Region.transport`.
    """

    _fiber_diameter: ufl.core.expr.Expr
    """Fiber diameter."""

    def __init__(
        self,
        name: str,
        domain: Domain,
        markers: tuple[str, ...] = (),
        porosity: ExpressionOrDefault = None,
        conductivity: ExpressionOrDefault = None,
        specific_area: ExpressionOrDefault = None,
        fiber_diameter: ExpressionOrDefault = None,
        kozeny_carman_constant: ExpressionOrDefault = None,
        pore_length: ExpressionOrDefault = None,
        bruggeman_exponent: float = Region.bruggeman_exponent,
    ):
        porosity = expression_or_parameter(
            f"{name}.porosity", porosity, domain, doc="Porosity"
        )
        self._fiber_diameter = expression_or_parameter(
            f"{name}.fiber_diameter",
            fiber_diameter,
            domain,
            unit=syu.m,
            doc="Fiber diameter",
        )
        constant = expression_or_parameter(
            f"{name}.kozeny_carman_constant",
            kozeny_carman_constant,
            domain,
            doc="Kozeny-Carman constant",
        )
        length = expression_or_parameter(
            f"{name}.pore_length",
            pore_length,
            domain,
            unit=syu.m,
            doc="Characteristic pore length of Ergun's drag",
        )
        super().__init__(
            name,
            domain,
            markers,
            porosity=porosity,
            conductivity=conductivity,
            specific_area=specific_area,
            permeability=kozeny_carman(self._fiber_diameter, porosity, constant),
            forchheimer=ergun_coefficient(porosity, length),
            bruggeman_exponent=bruggeman_exponent,
        )

    @property
    def fiber_diameter(self) -> ufl.core.expr.Expr:
        """Fiber diameter."""
        return self._fiber_diameter
