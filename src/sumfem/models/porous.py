"""Porous media and their effective properties.

:class:`PorousMedium` is any porous medium, e.g. a rock, a tissue or the felt
of an electrode: its porosity and its resistance to flow, Darcy's
permeability and Forchheimer's inertial drag. :class:`FibrousMedium` derives
its resistance from its fibers. The functions give effective properties:
Bruggeman's correction of transport in the pores, Kozeny and Carman's
permeability and Ergun's drag coefficient.
"""

from __future__ import annotations

import sympy.physics.units as syu
import ufl

from sumfem.symbolic import Domain, ExpressionOrDefault, expression_or_parameter

__all__ = [
    "BRUGGEMAN_EXPONENT",
    "FibrousMedium",
    "PorousMedium",
    "bruggeman",
    "ergun_coefficient",
    "kozeny_carman",
    "kozeny_carman_permeability",
]

BRUGGEMAN_EXPONENT = 1.5
"""The Bruggeman exponent of spherical obstructions, see :func:`bruggeman`."""


def bruggeman(
    value: ufl.core.expr.Expr | float,
    fraction: ufl.core.expr.Expr | float,
    exponent: float = BRUGGEMAN_EXPONENT,
) -> ufl.core.expr.Expr:
    """Bruggeman's effective property ``value * fraction**exponent``.

    It corrects a transport property of a phase for the volume the other
    phase takes and for the tortuosity of the paths through it. The exponent
    ``3/2`` is that of spherical obstructions, see `Tjaden et al., 2016
    <https://doi.org/10.1016/j.coche.2016.02.006>`_, where the tortuosity
    scales with the fraction to the power ``-1/2``. It suits macroporous
    electrodes; where the tortuosity is measured, the property
    ``value * fraction / tortuosity`` is the alternative of `Barzegari et
    al., 2026 <https://doi.org/10.26434/chemrxiv.10001658/v1>`_.

    Args:
        value: The property of the phase, e.g. a diffusivity or the
            conductivity of the solid.
        fraction: Volume fraction of the phase, e.g. the porosity for the
            electrolyte, or one minus it for the solid.
        exponent: Bruggeman exponent.
    """
    return value * fraction**exponent


def kozeny_carman(
    fiber_diameter: ufl.core.expr.Expr,
    porosity: ufl.core.expr.Expr,
    constant: ufl.core.expr.Expr | float,
) -> ufl.core.expr.Expr:
    """Kozeny-Carman permeability ``d^2 eps^3 / (K (1 - eps)^2)`` of a fibrous medium.

    An estimate of the permeability of a fibrous porous electrode, such as a
    carbon felt, from the diameter of its fibers, with an empirical constant
    ``K``. The carbon fibers of commercial cloths, papers and felts have
    diameters of 7 to 9 micrometres, see `Barzegari et al., 2026
    <https://doi.org/10.26434/chemrxiv.10001658/v1>`_. The estimate is of
    limited use for complex media, whose permeability is best fitted to
    measured pressure drops.

    Args:
        fiber_diameter: Fiber diameter ``d``.
        porosity: Porosity ``eps``.
        constant: Kozeny-Carman constant ``K``.
    """
    return fiber_diameter**2 * porosity**3 / (constant * (1.0 - porosity) ** 2)


def kozeny_carman_permeability(
    porosity: ufl.core.expr.Expr,
    reference: ufl.core.expr.Expr | float,
    floor: float = 1e-6,
) -> ufl.core.expr.Expr:
    """Kozeny-Carman permeability ``K_0 phi^3 / ((1 - phi)^2 + e)``.

    The relation ``K_0 phi^3 / (1 - phi)^2`` of equation 3 of Terschanski et
    al., CMAME 442, 117962, 2025, with a floor ``e`` that keeps it finite in
    pure fluid, ``phi = 1``. It vanishes with the porosity, so the Darcy
    drag ``phi eta / K`` of a solid needs the porosity bounded away from
    zero.

    Args:
        porosity: The porosity, or liquid fraction, ``phi``.
        reference: The reference permeability ``K_0``.
        floor: The floor ``e``.
    """
    return reference * porosity**3 / ((1.0 - porosity) ** 2 + floor)


def ergun_coefficient(
    porosity: ufl.core.expr.Expr, length: ufl.core.expr.Expr
) -> ufl.core.expr.Expr:
    """Ergun's inertial drag coefficient ``1.75 (1 - eps) / (L eps^3)``.

    The coefficient ``beta``, in 1/m, of Forchheimer's drag ``rho beta |u| u``
    on the superficial velocity ``u``, from Ergun's relation for randomly
    packed beds of spheres of diameter ``L`` (`Ergun and Orning, 1949
    <https://doi.org/10.1021/ie50474a011>`_). For a fibrous electrode, such
    as a carbon felt, it is an estimate only: the model of `Tomadakis and
    Robertson, 2005 <https://doi.org/10.1177/0021998305046438>`_ is made for
    random fiber structures, and fits to experiments give the coefficient of
    a given electrode, e.g. of the order of Ergun's for the 3D printed
    electrodes of `van der Heijden et al., 2023
    <https://doi.org/10.1002/admt.202300611>`_.

    Args:
        porosity: Porosity ``eps``.
        length: Characteristic pore length ``L``.
    """
    return 1.75 * (1.0 - porosity) / (length * porosity**3)


class PorousMedium:
    r"""A porous medium: its porosity and its resistance to flow.

    Each property is an expression, used as given, e.g. a field of another
    model such as the porosity of a compressed felt, or the default of the
    parameter ``"<name>.<property>"``, such as ``"<name>.porosity"``, in SI
    units or a quantity with units, e.g. ``1e-10 * syu.m**2``, see
    :func:`~sumfem.symbolic.expression_or_parameter`. A parameter without a
    default value must be set on the discretization before it is used.

    Args:
        name: Prefix of the parameter names.
        domain: The domain of the parameters.
        markers: Cell markers of the medium. Empty for the whole domain.
        porosity: The porosity.
        permeability: Darcy's permeability, in m^2, e.g. fitted to measured
            pressure drops.
        forchheimer: The inertial drag coefficient of Forchheimer's drag, in
            1/m.
        bruggeman_exponent: Exponent of the Bruggeman correction of transport
            in the pores, see :func:`bruggeman`.
    """

    _domain: Domain
    """The domain of the parameters."""

    _markers: tuple[str, ...]
    """Cell markers of the medium."""

    _porosity: ufl.core.expr.Expr
    """Porosity."""

    _permeability: ufl.core.expr.Expr
    """Darcy's permeability."""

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
        permeability: ExpressionOrDefault = None,
        forchheimer: ExpressionOrDefault = None,
        bruggeman_exponent: float = BRUGGEMAN_EXPONENT,
    ):
        self._domain = domain
        self._markers = tuple(markers)
        self._bruggeman_exponent = bruggeman_exponent
        self._porosity = expression_or_parameter(
            f"{name}.porosity", porosity, domain, doc="Porosity"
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
    def domain(self) -> Domain:
        """The domain of the parameters, e.g. for those of a model of the medium."""
        return self._domain

    @property
    def markers(self) -> tuple[str, ...]:
        """Cell markers of the medium."""
        return self._markers

    @property
    def porosity(self) -> ufl.core.expr.Expr:
        """Porosity."""
        return self._porosity

    @property
    def bruggeman_exponent(self) -> float:
        """Exponent of the Bruggeman correction of transport in the pores."""
        return self._bruggeman_exponent

    @property
    def permeability(self) -> ufl.core.expr.Expr:
        """Darcy's permeability."""
        return self._permeability

    @property
    def forchheimer(self) -> ufl.core.expr.Expr:
        """Inertial drag coefficient of Forchheimer's drag."""
        return self._forchheimer


class FibrousMedium(PorousMedium):
    r"""A porous medium of fibers, e.g. a carbon felt.

    The fibers give its resistance to flow: Kozeny and Carman's permeability,
    :func:`kozeny_carman`, and Ergun's inertial drag coefficient,
    :func:`ergun_coefficient`, an estimate for fibers. The properties are
    those of :class:`PorousMedium`.

    Args:
        name: Prefix of the parameter names.
        domain: The domain of the parameters.
        markers: Cell markers of the medium. Empty for the whole domain.
        porosity: The porosity.
        fiber_diameter: The fiber diameter, in m.
        kozeny_carman_constant: The Kozeny-Carman constant.
        pore_length: The characteristic pore length of Ergun's drag, in m.
        bruggeman_exponent: Exponent of the Bruggeman correction of transport
            in the pores, see :func:`bruggeman`.
    """

    _fiber_diameter: ufl.core.expr.Expr
    """Fiber diameter."""

    def __init__(
        self,
        name: str,
        domain: Domain,
        markers: tuple[str, ...] = (),
        porosity: ExpressionOrDefault = None,
        fiber_diameter: ExpressionOrDefault = None,
        kozeny_carman_constant: ExpressionOrDefault = None,
        pore_length: ExpressionOrDefault = None,
        bruggeman_exponent: float = BRUGGEMAN_EXPONENT,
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
            permeability=kozeny_carman(self._fiber_diameter, porosity, constant),
            forchheimer=ergun_coefficient(porosity, length),
            bruggeman_exponent=bruggeman_exponent,
        )

    @property
    def fiber_diameter(self) -> ufl.core.expr.Expr:
        """Fiber diameter."""
        return self._fiber_diameter
