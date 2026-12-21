"""Half-cells of a redox flow battery.

A half-cell is a porous electrode filled with an electrolyte that flows
from a reservoir. The model conserves charge in the solid and the
electrolyte, transports every ion, and reacts any redox couple of dissolved
ions at the fibers by Butler-Volmer kinetics. The half-cell is negative or
positive.

- :class:`HalfCell`, an abstract class, holds the model.
- :class:`RedoxHalfCell` discretizes the concentrations by continuous
  Lagrange elements.
- :class:`FiniteVolumeHalfCell` discretizes them by piecewise constants,
  an upwind finite volume scheme.
- :class:`DiscontinuousHalfCell` discretizes them by discontinuous
  elements of degree one or higher, a discontinuous Galerkin method.
"""

from __future__ import annotations

import abc
import functools
import math
import types
import typing
import warnings

from mpi4py import MPI

import dolfinx.fem
import numpy as np
import sympy
import sympy.physics.units as syu
import ufl

from sumfem.discrete import Discretization
from sumfem.error_handling import ComponentError
from sumfem.models import (
    BoundaryConstraint,
    BoundaryFlux,
    Conduction,
    InteriorSymmetry,
    NitscheSymmetry,
    Outflow,
    diffusivity_weight,
)
from sumfem.symbolic import (
    DirichletBC,
    Domain,
    ExpressionOrDefault,
    Field,
    Parameter,
    Residual,
    ResidualSum,
    Subdomain,
    expression_or_parameter,
)
from sumfem.symbolic.elements import ElementSpec
from sumfem.symbolic.si import CONCENTRATION

from ..materials import (
    Electrolyte,
    Ion,
    PorousElectrode,
    RedoxCouple,
    Region,
    SupportedElectrolyte,
)
from ..models import (
    ButlerVolmer,
    DiscontinuousNernstPlanck,
    ElectrolyteConduction,
    FiniteVolumeNernstPlanck,
    HybridNernstPlanck,
    IonTransport,
    MassTransfer,
    NernstPlanck,
    TransientNernstPlanck,
)

__all__ = [
    "DiscontinuousHalfCell",
    "FiniteVolumeHalfCell",
    "HalfCell",
    "HybridFiniteVolumeHalfCell",
    "RedoxHalfCell",
]


class HalfCell(abc.ABC):
    r"""The model that every half-cell of a redox flow battery shares.

    The model is the macro-homogeneous porous-electrode model of RFBniCS,
    `Aghabarari et al., 2026 <https://arxiv.org/abs/2610.01840>`_, Section
    II. The model holds for any couple of dissolved ions, any electrolyte
    and either sign of the half-cell. The subclasses differ only in how they
    discretize the concentrations.

    The unknowns are the potential :math:`\phi_s` of the solid and
    :math:`\phi_l` of the electrolyte, and the concentration :math:`c_k` of
    every ion with a reservoir concentration. In the porous electrode, of
    porosity :math:`\varepsilon` and specific area :math:`a`, charge is
    conserved in the solid and the electrolyte, which exchange the current
    :math:`a i` of the reaction, and each ion is stored, transported and
    produced:

    .. math::
       :label: redox-half-cell

       \begin{aligned}
         -\nabla \cdot (\sigma_\text{eff} \nabla \phi_s) + a i &= 0, \\
         \nabla \cdot \mathbf{i}_l - a i &= 0, \\
         \varepsilon \frac{\partial c_k}{\partial t}
           + \nabla \cdot \mathbf{N}_k &= \nu_k \frac{a i}{n F}, \\
         \sum_k z_k c_k &= 0.
       \end{aligned}

    The terms are those of the components of the cell:

    - :math:`\sigma_\text{eff}`, the effective conductivity of the solid,
      :meth:`PorousElectrode.effective_conductivity
      <sumfem.electrochemistry.PorousElectrode.effective_conductivity>`;
    - :math:`\mathbf{i}_l`, the current density of the electrolyte,
      :eq:`electrolyte-current`;
    - :math:`\mathbf{N}_k`, the Nernst-Planck flux of the ion of charge
      :math:`z_k`, :eq:`nernst-planck-flux`, with the superficial velocity
      :math:`\mathbf{u}` of the electrolyte;
    - :math:`i`, the interfacial current density of the couple,
      :eq:`butler-volmer-couple`, at the bulk concentrations, or with a
      ``mass_transfer`` at the surface concentrations of
      :eq:`mass-transfer-balance`;
    - :math:`\nu_k` and :math:`n`, the coefficient of the ion in the
      reaction of the couple, negative for a reactant, positive for a
      product and zero for an ion that takes no part, and the number of
      electrons, see :class:`~sumfem.electrochemistry.RedoxCouple`.

    The one ion without a reservoir concentration, the balanced ion
    :math:`b`, follows from electroneutrality, the last equation. In free
    channels, :math:`\varepsilon = 1` and there is no reaction or solid.

    The charge equation of the electrolyte is not independent of the ion
    balances. The current is the charge that the ions carry,
    :math:`\mathbf{i}_l = F \sum_k z_k \mathbf{N}_k`, see
    :eq:`ion-current`. The storage drops out of the weighted sum by
    electroneutrality, and the sources of the reaction sum to its current
    :math:`a i`, as the reaction conserves charge. The balances of all ions,
    weighted by :math:`z_k F`, therefore sum to the charge equation:

    .. math::
       :label: redox-half-cell-charge-sum

       \begin{aligned}
         \sum_k z_k F \left( \varepsilon \frac{\partial c_k}{\partial t}
           + \nabla \cdot \mathbf{N}_k - \nu_k \frac{a i}{n F} \right)
           &= \nabla \cdot \mathbf{i}_l - a i.
       \end{aligned}

    The PDEs that the cell solves have no balance of ion :math:`b`, as
    electroneutrality gives its concentration. Its balance holds
    nonetheless: the cell solves the charge equation and the balances of the
    transported ions, and by :eq:`redox-half-cell-charge-sum` these imply
    the balance of ion :math:`b`. Each subclass discretizes the balances,
    and keeps :eq:`redox-half-cell-charge-sum` exactly or not.

    By default, the cell is galvanostatic, with the current density
    :math:`j` of the cell through the membrane, positive on discharge. On discharge the
    couple is oxidized in the negative half-cell, :math:`s = 1`, and reduced
    in the positive one, :math:`s = -1`. With the outward normal
    :math:`\mathbf{n}`, the current enters the solid at the current
    collector and leaves the electrolyte at the membrane,

    .. math::
       :label: redox-half-cell-boundary

       \begin{aligned}
         \sigma_{\text{eff}} \nabla \phi_s \cdot \mathbf{n} &= s j r
           && \text{at the current collector}, \\
         \mathbf{i}_l \cdot \mathbf{n} &= s j
           && \text{at the membrane}, \\
         \mathbf{N}_\text{H} \cdot \mathbf{n} &= \frac{s j}{z_\text{H} F}
           && \text{at the membrane, with a proton flux}, \\
         (\mathbf{N}_k - \mathbf{u} c_k) \cdot \mathbf{n} &= 0
           && \text{at an outlet},
       \end{aligned}

    where the ratio :math:`r` of the membrane area to the collector area
    makes the total currents equal, see :meth:`balance_currents`. Other
    boundaries carry no flux. These conditions determine the potentials up
    to a common constant, which, in two and three dimensions, the mean of
    :math:`\phi_l` over the membrane :math:`\Gamma_m` fixes,

    .. math::
       :label: redox-half-cell-gauge

       \begin{aligned}
         \int_{\Gamma_m} \phi_l \,\mathrm{d}s &= 0,
       \end{aligned}

    with a Lagrange multiplier :math:`\lambda`, a Real field on the membrane's
    facets, :attr:`gauge`.

    With an applied voltage :math:`V`, the cell is potentiostatic instead,
    as in Section II C 2 of `Aghabarari et al., 2026
    <https://arxiv.org/abs/2610.01840>`_. The solid is grounded at the
    current collector, and the electrolyte is held at the membrane,

    .. math::
       :label: redox-half-cell-potentiostatic

       \begin{aligned}
         \phi_s &= 0 && \text{at the current collector}, \\
         \phi_l &= -V && \text{at the membrane}.
       \end{aligned}

    These are the Dirichlet conditions of :meth:`potential_conditions`. The
    current then follows from the solution, see :meth:`current_density`.

    The model, :attr:`model`, is the sum of:

    - ``"<name>_solid"``: the first equation of :eq:`redox-half-cell`
      without the reaction,
      :class:`~sumfem.models.Conduction`;
    - ``"<name>_reaction"``: the kinetics :eq:`butler-volmer-couple`, with
      :eq:`mass-transfer-balance` under mass transfer, of the class
      ``kinetics``, e.g. :class:`~sumfem.electrochemistry.ButlerVolmer`,
      which adds the reaction to :eq:`redox-half-cell`;
    - for a galvanostatic cell with collector and membrane markers,
      ``"<name>_collector_current"`` and ``"<name>_membrane_current"``: the
      first two conditions of :eq:`redox-half-cell-boundary`,
      :class:`~sumfem.models.BoundaryFlux`;
    - for a galvanostatic cell of two or three dimensions with membrane
      markers, unless ``gauge`` is ``False``, ``"<name>_gauge"``:
      :eq:`redox-half-cell-gauge`, a
      :class:`~sumfem.models.BoundaryConstraint`;
    - for the electrode's pores and, with a suffix ``"_channels"``, the free
      channels: the charge in the electrolyte,
      :class:`~sumfem.electrochemistry.ElectrolyteConduction`, and any facet
      terms of the charge that the subclass creates;
    - the balance :eq:`nernst-planck-balance` of every ion,
      :class:`~sumfem.electrochemistry.TransientNernstPlanck`, which adds
      the storage to the transport of the subclass;
    - with an outlet, ``"<name>_outflow_<ion>"``: the outlet condition,
      :class:`~sumfem.models.Outflow`;
    - with a proton flux, ``"<name>_proton_flux"``: the proton condition at
      the membrane, a :class:`~sumfem.models.BoundaryFlux` of the ion
      ``"H"``.

    The potentials are continuous Lagrange elements in every subclass. Each
    subclass chooses two things:

    - the element of the concentrations;
    - the transport of each ion, an
      :class:`~sumfem.electrochemistry.IonTransport`.

    Every subclass takes the arguments below.

    Args:
        domain: The domain of the cell.
        electrolyte: The electrolyte, without concentrations. A
            :class:`~sumfem.electrochemistry.FiberCorrelation` needs its
            density and viscosity. A
            :class:`~sumfem.electrochemistry.SupportedElectrolyte` makes the
            charge equation independent of the balances of the ions.
        reservoir: The concentration of each transported ion in the
            reservoir, in mol/m^3 or a quantity with units, the default of
            the parameter ``"<name>.c0_<ion>"``. With a
            :class:`~sumfem.electrochemistry.SupportedElectrolyte`, every ion
            is transported.
        couple: The redox couple and its reaction: the coefficients
            :math:`\nu_k`, :math:`n` and :math:`s`, and the kinetics
            :eq:`butler-volmer-couple`, whose parameters are those of the
            cell: ``"<name>.rate_constant"`` :math:`k_0`,
            ``"<name>.formal_potential"`` :math:`E_0`,
            ``"<name>.anodic_transfer"`` :math:`\alpha_a` and
            ``"<name>.cathodic_transfer"`` :math:`\alpha_c`.
        electrode: The porous electrode: :math:`\varepsilon`, :math:`a` and
            :math:`\sigma`.
        channels: Cell markers of free channels, open flow channels
            without fibers. Empty for none.
        velocity: The superficial velocity :math:`\mathbf{u}`, or ``None``
            without flow.
        mass_transfer: The mass transfer to the fibers that limits the
            kinetics, :eq:`mass-transfer-balance`, e.g.
            :class:`~sumfem.electrochemistry.FiberCorrelation`, or ``None``
            for kinetics without it, also with a velocity. A mass transfer
            that depends on the flow needs a velocity. The electrode gives
            the fiber diameter.
        kinetics: The class of the reaction:
            :class:`~sumfem.electrochemistry.ButlerVolmer`, or a subclass
            with the same arguments, e.g.
            :class:`~sumfem.electrochemistry.NernstButlerVolmer`.
        collector: Facet markers of the electrode's face on its current
            collector, where the cell current passes through the solid, or
            ``None`` for a collector that is a volume of the mesh, e.g. in a
            full cell.
        membrane: Facet markers of the electrode's face on the membrane,
            where the cell current passes through the electrolyte, or
            ``None`` for a membrane that is a volume of the mesh, e.g. in a
            full cell.
        outlet: Facet markers of an outlet. Empty for none.
        proton_flux: Carry the membrane current by protons, the ion ``"H"``,
            through the membrane, the third condition of
            :eq:`redox-half-cell-boundary`. Galvanostatic cells only.
        current: The current density :math:`j` of a galvanostatic cell, in
            A/m^2 or with units, the default of the parameter
            ``"<name>.current"``. An expression is used as given instead,
            e.g. a schedule of charge and discharge in the time of a
            :class:`~sumfem.symbolic.Clock`::

                t = clock.t - clock.dt / 2  # the middle of a step
                j = ufl.conditional(ufl.lt(t, 100.0), -50.0, 50.0)
        applied_voltage: The applied voltage :math:`V` of a potentiostatic
            cell, in V or with units, the default of the parameter
            ``"<name>.applied_voltage"``, or ``None`` for a galvanostatic
            cell.
        gauge: Fix the common constant of the potentials by
            :eq:`redox-half-cell-gauge`: ``None`` for a galvanostatic cell
            of two or three dimensions with membrane markers, whose
            potentials have one, ``True`` to require it, and ``False`` for
            none.
        potential_degree: Degree of the Lagrange elements of the potentials.
        name: Prefix of the cell's own parameters, ``"<name>.<parameter>"``,
            and of the names of its models, ``"<name>_<model>"``. The area
            ratio :math:`r` is the parameter ``"<name>.area_ratio"``.
        phi_s: The potential :math:`\phi_s` of the solid, if it exists, e.g.
            over the electrode and its current collector. Created on the
            domain otherwise.
        phi_l: The potential :math:`\phi_l` of the electrolyte, if it exists,
            e.g. over the electrodes and the membrane of a full cell.
        concentrations: Existing concentration fields of transported ions,
            by ion name, e.g. of water shared with a membrane. The cell
            creates the others on the domain.

    Raises:
        ValueError: For a mass transfer that depends on the flow or an
            outlet without a velocity, a
            proton flux without membrane markers, an applied voltage
            without collector or membrane markers or with a proton flux, a
            required gauge for a potentiostatic cell, without membrane
            markers or in 1D, a
            reservoir concentration of an ion that the electrolyte does not
            have, an electrolyte with concentrations, a reservoir that lacks
            not exactly one ion, or with a supported electrolyte any ion, an
            ion of the reaction without one, a
            reaction that does not conserve charge, or a balanced ion
            without charge.

    Warns:
        UserWarning: For a velocity without a mass transfer, as the kinetics
            are then not limited by the flow.
    """

    _domain: Domain
    """The domain of the cell."""

    _name: str
    """Prefix of the cell's parameters and models."""

    _couple: RedoxCouple
    """The redox couple and its reaction."""

    _electrode: PorousElectrode
    """The porous electrode."""

    _regions: tuple[tuple[str, Region], ...]
    """The regions filled with electrolyte: the electrode's pores, and the
    free channels if any. Each comes with the suffix of its models' names."""

    _electrolyte: Electrolyte
    """The electrolyte."""

    _phi_s: Field
    """Potential of the solid."""

    _phi_l: Field
    """Potential of the electrolyte."""

    _concentrations: types.MappingProxyType[str, Field]
    """Concentration of each transported ion, by ion name."""

    _inlet: types.MappingProxyType[str, Parameter]
    """Reservoir concentration of each transported ion, by ion name."""

    _current: ufl.core.expr.Expr
    """Current density through the membrane, positive on discharge."""

    _area_ratio: Parameter
    """Ratio of the membrane area to the current collector area."""

    _applied_voltage: ufl.core.expr.Expr | None
    """The applied voltage of a potentiostatic cell."""

    _formal_potential: ufl.core.expr.Expr
    """Formal potential of the couple."""

    _rate_constant: ufl.core.expr.Expr
    """Standard rate constant of the couple."""

    _anodic_transfer: ufl.core.expr.Expr
    """Anodic transfer coefficient of the couple."""

    _cathodic_transfer: ufl.core.expr.Expr
    """Cathodic transfer coefficient of the couple."""

    _reaction: ButlerVolmer
    """The reaction in the electrode."""

    _gauge: Field | None
    """The multiplier of :eq:`redox-half-cell-gauge`, ``None`` without one."""

    _model: ResidualSum
    """The sum of all models of the cell."""

    _collector: tuple[str, ...] | None
    """Facet markers of the electrode's face on its current collector, if
    the collector is not a volume of the mesh."""

    _membrane: tuple[str, ...] | None
    """Facet markers of the electrode's face on the membrane, if the
    membrane is not a volume of the mesh."""

    _functionals: types.MappingProxyType[str, ufl.Form]
    """The integrals behind the cell's diagnostics, created once so that a
    discretization compiles each of them only once."""

    def __init__(
        self,
        domain: Domain,
        electrolyte: Electrolyte,
        reservoir: typing.Mapping[str, float | sympy.Expr],
        couple: RedoxCouple,
        electrode: PorousElectrode,
        channels: tuple[str, ...] = (),
        velocity: ufl.core.expr.Expr | None = None,
        mass_transfer: MassTransfer | None = None,
        kinetics: type[ButlerVolmer] = ButlerVolmer,
        collector: tuple[str, ...] | None = ("CurrentCollector",),
        membrane: tuple[str, ...] | None = ("Membrane",),
        outlet: tuple[str, ...] = (),
        proton_flux: bool = False,
        current: ExpressionOrDefault = 0.0,
        applied_voltage: ExpressionOrDefault = None,
        gauge: bool | None = None,
        potential_degree: int = 1,
        name: str = "cell",
        phi_s: Field | None = None,
        phi_l: Field | None = None,
        concentrations: typing.Mapping[str, Field] | None = None,
    ):
        if velocity is None and outlet:
            raise ValueError("An outlet needs a velocity.")
        if velocity is not None and mass_transfer is None:
            warnings.warn(
                "The half-cell has a velocity but no mass transfer, so the flow "
                "does not limit its kinetics. Pass mass_transfer, e.g. "
                "FiberCorrelation(), to limit them.",
                stacklevel=3,
            )
        if proton_flux and membrane is None:
            raise ValueError("A proton flux through the membrane needs its markers.")
        if applied_voltage is not None and (collector is None or membrane is None):
            raise ValueError(
                "An applied voltage needs the markers of the current collector and "
                "the membrane."
            )
        if applied_voltage is not None and proton_flux:
            raise ValueError(
                "A potentiostatic cell has no given current for the protons to carry."
            )
        if applied_voltage is not None and isinstance(current, ufl.core.expr.Expr):
            raise ValueError(
                "A potentiostatic cell holds its voltage, so its current is not given."
            )
        if gauge and applied_voltage is not None:
            raise ValueError(
                "A potentiostatic cell holds its potentials by Dirichlet conditions, "
                "so they have no free constant to gauge."
            )
        if gauge and membrane is None:
            raise ValueError(
                "The gauge needs the markers of the membrane, on which it holds the "
                "mean electrolyte potential."
            )
        if gauge and domain.tdim == 1:
            raise ValueError("The gauge is not yet available for 1D cells.")
        ions = tuple(electrolyte.ions.values())
        _check_reservoir(
            ions, reservoir, couple, isinstance(electrolyte, SupportedElectrolyte)
        )

        self._domain = domain
        self._name = name
        self._couple = couple
        self._electrode = electrode
        self._collector = None if collector is None else tuple(collector)
        self._membrane = None if membrane is None else tuple(membrane)
        # The regions filled with electrolyte, with the suffix of their models:
        # the pores of the electrode, whose porosity weights storage and
        # corrects transport, and free channels, of porosity one
        regions = [("", electrode.region)]
        if channels:
            regions.append(("_channels", Region(tuple(channels))))
        self._regions = tuple(regions)

        self._create_fields(
            ions, reservoir, potential_degree, phi_s, phi_l, concentrations
        )
        self._electrolyte = electrolyte.with_concentrations(self._concentrations)
        self._create_parameters(reservoir, current, applied_voltage)
        self._reaction = self._create_reaction(kinetics, velocity, mass_transfer)
        self._model = ResidualSum(
            self._create_models(
                velocity, outlet, proton_flux, gauge is not False and domain.tdim > 1
            ),
            name=name,
        )
        self._functionals = self._create_functionals()

    def _create_fields(
        self,
        ions: typing.Sequence[Ion],
        reservoir: typing.Mapping[str, float | sympy.Expr],
        potential_degree: int,
        phi_s: Field | None,
        phi_l: Field | None,
        concentrations: typing.Mapping[str, Field] | None,
    ) -> None:
        """Create the unknowns of the cell.

        Concentrations get the scale of a mole per litre, for the
        dimensional analysis and the scaled equations.

        Args:
            ions: The ions of the electrolyte.
            reservoir: The reservoir concentrations. Their ions are the
                transported ones, each with a field; the one ion without
                follows from electroneutrality.
            potential_degree: Degree of the Lagrange elements of new
                potentials. New concentrations take the element that
                :meth:`_concentration_element` returns.
            phi_s: The potential of the solid, or ``None`` to create it.
            phi_l: The potential of the electrolyte, or ``None`` to create it.
            concentrations: Existing concentration fields, by ion name,
                used as given.
        """
        domain = self._domain
        element = ("Lagrange", potential_degree)
        species = self._concentration_element()
        existing = dict(concentrations or {})
        self._phi_s = phi_s or Field("phi_s", domain, element, unit=syu.volt)
        self._phi_l = phi_l or Field("phi_l", domain, element, unit=syu.volt)
        self._concentrations = types.MappingProxyType(
            {
                ion.name: existing.get(ion.name)
                or Field(
                    f"c_{ion.name}", domain, species, unit=CONCENTRATION, scale=1e3
                )
                for ion in ions
                if ion.name in reservoir
            }
        )

    def _create_parameters(
        self,
        reservoir: typing.Mapping[str, float | sympy.Expr],
        current: ExpressionOrDefault,
        applied_voltage: ExpressionOrDefault,
    ) -> None:
        """Create the parameters of the cell.

        These are the reservoir concentrations, the current density unless
        it is an expression, the area ratio, the kinetic parameters of the
        couple, and the applied voltage of a potentiostatic cell.

        Args:
            reservoir: The default reservoir concentration of each
                transported ion.
            current: The current density, or its default.
            applied_voltage: The applied voltage, or its default, or
                ``None`` for a galvanostatic cell, which then has no such
                parameter.
        """
        domain, name, couple = self._domain, self._name, self._couple
        pair = f"{couple.reduced}/{couple.oxidized}"
        self._inlet = types.MappingProxyType(
            {
                ion: Parameter(
                    f"{name}.c0_{ion}",
                    domain,
                    default=value,
                    unit=CONCENTRATION,
                    doc=f"Reservoir concentration of {ion}",
                )
                for ion, value in reservoir.items()
            }
        )
        self._current = expression_or_parameter(
            f"{name}.current",
            current,
            domain,
            unit=syu.ampere / syu.m**2,
            doc="Current density through the membrane, positive on discharge",
        )
        self._area_ratio = Parameter(
            f"{name}.area_ratio",
            domain,
            default=1.0,
            doc="Membrane area over current collector area",
        )
        self._formal_potential = expression_or_parameter(
            f"{name}.formal_potential",
            couple.formal_potential,
            domain,
            unit=syu.volt,
            doc=f"Formal potential of {pair}",
        )
        self._rate_constant = expression_or_parameter(
            f"{name}.rate_constant",
            couple.rate_constant,
            domain,
            unit=syu.m / syu.second,
            doc=f"Standard rate constant of {pair}",
        )
        self._anodic_transfer = expression_or_parameter(
            f"{name}.anodic_transfer",
            couple.anodic_transfer,
            domain,
            doc=f"Anodic transfer coefficient of {pair}",
        )
        self._cathodic_transfer = expression_or_parameter(
            f"{name}.cathodic_transfer",
            couple.cathodic_transfer,
            domain,
            doc=f"Cathodic transfer coefficient of {pair}",
        )
        self._applied_voltage = (
            None
            if applied_voltage is None
            else expression_or_parameter(
                f"{name}.applied_voltage",
                applied_voltage,
                domain,
                unit=syu.volt,
                doc="Applied voltage of a potentiostatic cell",
            )
        )

    def _create_reaction(
        self,
        kinetics: type[ButlerVolmer],
        velocity: ufl.core.expr.Expr | None,
        mass_transfer: MassTransfer | None,
    ) -> ButlerVolmer:
        """Create the reaction in the electrode, from the cell's parameters.

        Args:
            kinetics: The class of the reaction.
            velocity: The superficial velocity, or ``None`` without flow.
            mass_transfer: The mass transfer that limits the kinetics, or
                ``None`` for kinetics without it.

        Returns:
            The reaction, an instance of ``kinetics``.
        """
        name, couple = self._name, self._couple
        common: dict[str, typing.Any] = dict(
            specific_area=self._electrode.specific_area,
            formal_potential=self._formal_potential,
            rate_constant=self._rate_constant,
            anodic_transfer=self._anodic_transfer,
            cathodic_transfer=self._cathodic_transfer,
            electrons=couple.electrons,
            markers=self._electrode.markers,
            reactants=couple.reactants,
            products=couple.products,
        )
        arguments = (
            f"{name}_reaction",
            self._phi_s,
            self._phi_l,
            self._electrolyte,
            couple.reduced,
            couple.oxidized,
        )
        return kinetics(
            *arguments,
            mass_transfer=mass_transfer,
            velocity=velocity,
            fiber_diameter=self._electrode.fiber_diameter,
            **common,
        )

    def _create_models(
        self,
        velocity: ufl.core.expr.Expr | None,
        outlet: tuple[str, ...],
        proton_flux: bool,
        gauge: bool,
    ) -> list[Residual]:
        """Create the models of the cell, listed in the class documentation.

        Args:
            velocity: The superficial velocity, or ``None`` without flow.
            outlet: Facet markers of the outlet. Empty for none.
            proton_flux: Carry the membrane current by protons.
            gauge: Fix the common constant of the potentials of a
                galvanostatic cell with membrane markers.

        Returns:
            The models, to be summed.
        """
        name, e = self._name, self._electrolyte
        # The current into the solid at the collector, and out of the
        # electrolyte at the membrane, on discharge. Oxidation on discharge
        # releases electrons into the solid, which leave through the
        # collector, so the current of the cell enters there; reduction on
        # discharge takes them, so the current leaves the solid there
        current = self._current
        inflow = current if self._couple.oxidation_on_discharge else -current
        models: list[Residual] = [
            Conduction(
                f"{name}_solid",
                self._phi_s,
                self._electrode.effective_conductivity(),
                markers=self._electrode.markers,
            ),
            self._reaction,
        ]
        # A potentiostatic cell holds the potentials at the collector and the
        # membrane instead, by Dirichlet conditions
        galvanostatic = self._applied_voltage is None
        if self._collector is not None and galvanostatic:
            collector_current = inflow * self._area_ratio
            models.append(
                BoundaryFlux(
                    f"{name}_collector_current",
                    self._phi_s,
                    collector_current,
                    self._collector,
                )
            )
        self._gauge = None
        if self._membrane is not None and galvanostatic:
            models.append(
                BoundaryFlux(
                    f"{name}_membrane_current", self._phi_l, -inflow, self._membrane
                )
            )
        if self._membrane is not None and galvanostatic and gauge:
            domain = self._domain
            membrane = Subdomain(
                f"{name}_membrane", domain, domain.tdim - 1, self._membrane
            )
            self._gauge = Field(
                f"{name}_gauge", membrane, "Real", unit=syu.ampere / syu.m**2
            )
            models.append(
                BoundaryConstraint(
                    f"{name}_gauge",
                    self._phi_l,
                    self._gauge,
                    self._phi_l,
                    self._membrane,
                )
            )
        # Every region filled with electrolyte conserves charge, with the
        # gradients of the concentrations and the facet terms that the
        # subclass gives
        current_gradients = self._electrolyte_gradients()
        for suffix, region in self._regions:
            models.append(
                ElectrolyteConduction(
                    f"{name}_electrolyte{suffix}",
                    self._phi_l,
                    e,
                    region,
                    current_gradients,
                )
            )
        models += self._create_charge_facets()
        # Every ion is stored, with the porosity of each region, and
        # transported as the subclass discretizes it
        for balance, transport in self._create_transports(velocity).items():
            models.append(TransientNernstPlanck(balance, transport))
        # The ions that the flow carries out of the cell
        if outlet:
            assert velocity is not None
            for ion, c in self._concentrations.items():
                models.append(Outflow(f"{name}_outflow_{ion}", c, velocity, outlet))
        # The membrane passes the current as protons: their flux is the
        # current over their charge and Faraday's constant
        if proton_flux:
            assert self._membrane is not None
            models.append(
                BoundaryFlux(
                    f"{name}_proton_flux",
                    self._boundary_flux_field("H"),
                    -inflow / (e["H"].charge * e.F),
                    self._membrane,
                )
            )
        return models

    @abc.abstractmethod
    def _concentration_element(self) -> ElementSpec:
        """Return the element of the concentrations that the cell creates.

        Returns:
            The element of every new concentration field.
        """

    @abc.abstractmethod
    def _create_transports(
        self, velocity: ufl.core.expr.Expr | None
    ) -> dict[str, IonTransport]:
        """Create the transport of every transported ion.

        The cell wraps each transport in a
        :class:`~sumfem.electrochemistry.TransientNernstPlanck`, which adds
        the storage. The key of the transport names that balance.

        Args:
            velocity: The superficial velocity, or ``None`` without flow.

        Returns:
            The transport models, by the name of their balance.
        """

    def _electrolyte_gradients(
        self,
    ) -> typing.Mapping[str, ufl.core.expr.Expr] | None:
        """Return the gradients of the concentrations in the electrolyte's current.

        A subclass whose concentrations have no gradient in the cells, e.g.
        piecewise constants, gives gradients of its own.

        Returns:
            The gradient of each transported ion's concentration, by ion name.
            The default, ``None``, takes the gradients in the cells.
        """
        return None

    def _boundary_flux_field(self, ion: str) -> Field:
        """Return the field whose equations take a flux of an ion through the boundary.

        Args:
            ion: The name of the ion.

        Returns:
            The concentration of the ion, by default.
        """
        return self._concentrations[ion]

    def _create_charge_facets(self) -> list[Residual]:
        """Create the facet terms of the charge of the electrolyte.

        A subclass whose concentrations jump across facets adds the terms
        that keep the charge equation the sum of the ion equations.

        Returns:
            The models of the facet terms. The default creates none.
        """
        return []

    def _create_functionals(self) -> types.MappingProxyType[str, ufl.Form]:
        """Create the integrals of the voltage, the potentials and the state
        of charge.

        Returns:
            The areas and potential integrals of the collector and the
            membrane, when they have markers, the volume of the electrode and
            the integrals over it of the formal and the equilibrium potential,
            and the amounts of the reduced and oxidized ion, by name.
        """
        domain = self._domain
        functionals: dict[str, ufl.Form] = {}
        if self._collector is not None:
            ds_collector = domain.ds(*self._collector)
            functionals["collector_area"] = 1.0 * ds_collector
            functionals["collector_potential"] = self._phi_s * ds_collector
        if self._membrane is not None:
            ds_membrane = domain.ds(*self._membrane)
            functionals["membrane_area"] = 1.0 * ds_membrane
            functionals["membrane_potential"] = self._phi_l * ds_membrane
        couple, e = self._couple, self._electrolyte
        dx = domain.dx(*self._electrode.markers)
        ratio = self.reservoir_concentration(
            couple.oxidized
        ) / self.reservoir_concentration(couple.reduced)
        thermal = e.R * e.T / (couple.electrons * e.F)
        functionals["electrode_volume"] = 1.0 * dx
        functionals["faradaic_current"] = self._reaction.source() * dx
        functionals["formal_potential"] = self._formal_potential * dx
        functionals["equilibrium_potential"] = (
            self._formal_potential + thermal * math.log(ratio)
        ) * dx
        for role, ion in (
            ("reduced", self._couple.reduced),
            ("oxidized", self._couple.oxidized),
        ):
            c = self._concentrations[ion]
            functionals[f"amount_{role}"] = sum(
                (
                    region.storage * c * domain.dx(*region.markers)
                    for _, region in self._regions
                ),
                start=ufl.Form([]),
            )
        return types.MappingProxyType(functionals)

    @property
    def couple(self) -> RedoxCouple:
        """The redox couple and its reaction."""
        return self._couple

    @property
    def model(self) -> Residual:
        """The sum of all models of the cell."""
        return self._model

    @property
    def electrode(self) -> PorousElectrode:
        """The porous electrode."""
        return self._electrode

    @property
    def electrolyte(self) -> Electrolyte:
        """The electrolyte with the cell's concentrations."""
        return self._electrolyte

    @property
    def reaction(self) -> ButlerVolmer:
        """The reaction in the electrode."""
        return self._reaction

    @property
    def phi_s(self) -> Field:
        """Potential of the solid."""
        return self._phi_s

    @property
    def phi_l(self) -> Field:
        """Potential of the electrolyte."""
        return self._phi_l

    @property
    def gauge(self) -> Field | None:
        """The multiplier of :eq:`redox-half-cell-gauge`, ``None`` without one."""
        return self._gauge

    @property
    def concentrations(self) -> typing.Mapping[str, Field]:
        """Concentration of each transported ion, by ion name."""
        return self._concentrations

    @property
    def inlet(self) -> typing.Mapping[str, Parameter]:
        """Reservoir concentration of each transported ion, by ion name."""
        return self._inlet

    @property
    def current(self) -> ufl.core.expr.Expr:
        """Current density through the membrane, positive on discharge.

        The parameter ``"<name>.current"``, unless the current was given as
        an expression.
        """
        return self._current

    @property
    def applied_voltage(self) -> ufl.core.expr.Expr | None:
        """The applied voltage of a potentiostatic cell, ``None`` otherwise."""
        return self._applied_voltage

    def potential_conditions(self) -> list[DirichletBC]:
        """The potentials of a potentiostatic cell at the collector and the membrane.

        Returns:
            The solid potential zero at the current collector, and the
            electrolyte potential minus the applied voltage at the membrane,
            :eq:`redox-half-cell-potentiostatic`.

        Raises:
            ValueError: For a galvanostatic cell.
        """
        if self._applied_voltage is None:
            raise ValueError("A galvanostatic cell has no potential conditions.")
        assert self._collector is not None and self._membrane is not None
        return [
            DirichletBC(self._phi_s, self._collector, 0.0),
            DirichletBC(self._phi_l, self._membrane, -self._applied_voltage),
        ]

    @property
    def formal_potential(self) -> ufl.core.expr.Expr:
        """Formal potential of the couple."""
        return self._formal_potential

    @property
    def area_ratio(self) -> Parameter:
        """Ratio of the membrane area to the current collector area."""
        return self._area_ratio

    def reservoir_concentration(self, ion: str) -> float:
        """The reservoir concentration of a transported ion, as given.

        Args:
            ion: The name of the ion.

        Returns:
            The default of its parameter ``"<name>.c0_<ion>"``, in mol/m^3.
        """
        default = self._inlet[ion].default_si
        assert default is not None
        return float(default)

    def equilibrium_potential(self, discretization: Discretization) -> float:
        """Nernst's potential of the couple at its reservoir concentrations.

        That is ``E0 + R T / (n F) ln(c_ox / c_red)``, see
        :meth:`~sumfem.electrochemistry.ButlerVolmer.equilibrium_potential`,
        with the reservoir concentrations as given,
        :meth:`reservoir_concentration`, averaged over the electrode, so that
        a formal potential or a temperature given as an expression, e.g. of
        a field, counts with its values on the discretization.

        Args:
            discretization: The discretization, for the values of the
                formal potential, the constants and any fields they hold.

        Returns:
            The mean potential in V.
        """
        assemble = discretization.assemble_scalar
        f = self._functionals
        return assemble(f["equilibrium_potential"]) / assemble(f["electrode_volume"])

    def initialize(self, discretization: Discretization) -> None:
        """Set a state at rest, as RFBniCS starts.

        The concentrations start at their reservoir values: those set in the
        discretization, or those given, if no model uses them, e.g. in a
        closed cell. The solid starts at zero and the electrolyte at minus
        the formal potential, its mean over the electrode if it is an
        expression.

        Args:
            discretization: The discretization of the cell.
        """
        values: dict[str | ufl.Coefficient, typing.Any] = {
            c: discretization.value(self._inlet[ion])
            if self._inlet[ion] in discretization
            else self.reservoir_concentration(ion)
            for ion, c in self._concentrations.items()
        }
        assemble = discretization.assemble_scalar
        f = self._functionals
        values[self._phi_s] = 0.0
        values[self._phi_l] = -assemble(f["formal_potential"]) / assemble(
            f["electrode_volume"]
        )
        discretization.set(values)

    def _check_boundaries(self, what: str) -> None:
        """Check that the collector and the membrane have facet markers.

        Args:
            what: The quantity that needs them, for the error message.

        Raises:
            ValueError: If either has none.
        """
        if self._collector is None or self._membrane is None:
            raise ValueError(
                f"The {what} needs the facet markers of the current collector and "
                "the membrane; this cell resolves them."
            )

    def balance_currents(self, discretization: Discretization) -> None:
        """Set the area ratio from the areas of membrane and current collector.

        Args:
            discretization: The discretization of the cell.

        Raises:
            ValueError: For a cell without collector or membrane markers, or
                a potentiostatic cell, which passes no given current.
        """
        self._check_boundaries("area ratio")
        if self._applied_voltage is not None:
            raise ValueError("A potentiostatic cell has no given currents to balance.")
        assemble = discretization.assemble_scalar
        ratio = assemble(self._functionals["membrane_area"]) / assemble(
            self._functionals["collector_area"]
        )
        discretization.set({self._area_ratio: ratio})

    def collector_potential(self, discretization: Discretization) -> float:
        """The mean solid potential on the current collector, in V.

        Args:
            discretization: The discretization of the cell.

        Returns:
            The mean potential.

        Raises:
            ValueError: For a cell without collector markers.
        """
        if self._collector is None:
            raise ValueError("The collector potential needs the collector's markers.")
        assemble = discretization.assemble_scalar
        f = self._functionals
        return assemble(f["collector_potential"]) / assemble(f["collector_area"])

    def membrane_potential(self, discretization: Discretization) -> float:
        """The mean electrolyte potential on the membrane, in V.

        Args:
            discretization: The discretization of the cell.

        Returns:
            The mean potential.

        Raises:
            ValueError: For a cell without membrane markers.
        """
        if self._membrane is None:
            raise ValueError("The membrane potential needs the membrane's markers.")
        assemble = discretization.assemble_scalar
        f = self._functionals
        return assemble(f["membrane_potential"]) / assemble(f["membrane_area"])

    def voltage(self, discretization: Discretization) -> float:
        """The half-cell voltage in V.

        That is the :meth:`collector_potential` minus the
        :meth:`membrane_potential`.

        Args:
            discretization: The discretization of the cell.

        Returns:
            The voltage.

        Raises:
            ValueError: For a cell without collector or membrane markers.
        """
        self._check_boundaries("voltage")
        return self.collector_potential(discretization) - self.membrane_potential(
            discretization
        )

    def current_density(self, discretization: Discretization) -> float:
        """The current density through the membrane, positive on discharge.

        The current of the reaction in the electrode over the membrane's
        area, in A/m^2: the given one of a galvanostatic cell, and the one
        that follows from the applied voltage of a potentiostatic one.

        Args:
            discretization: The discretization of the cell.

        Returns:
            The current density.

        Raises:
            ValueError: For a cell without membrane markers.
        """
        if self._membrane is None:
            raise ValueError("The current density needs the membrane's markers.")
        assemble = discretization.assemble_scalar
        f = self._functionals
        sign = 1.0 if self._couple.oxidation_on_discharge else -1.0
        return sign * assemble(f["faradaic_current"]) / assemble(f["membrane_area"])

    def state_of_charge(self, discretization: Discretization) -> float:
        """The share of the reduced ion in the couple, over the cell."""
        assemble = discretization.assemble_scalar
        reduced = assemble(self._functionals["amount_reduced"])
        oxidized = assemble(self._functionals["amount_oxidized"])
        return reduced / max(reduced + oxidized, 1e-30)

    def minimum_balanced_concentration(self, discretization: Discretization) -> float:
        """The smallest concentration of the ion given by electroneutrality.

        Nothing keeps that concentration positive. A negative minimum means
        the electrolyte cannot stay neutral with the computed
        concentrations, e.g. after a time step that is too long, or because
        the balanced ion is not abundant enough, see
        :class:`~sumfem.electrochemistry.Electrolyte`.

        Args:
            discretization: The discretization of the cell.

        Returns:
            The minimum over the nodes of the concentrations' space, over all
            processes.

        Raises:
            ValueError: If no ion follows from electroneutrality, e.g. in a
                :class:`~sumfem.electrochemistry.SupportedElectrolyte`.
        """
        e = self._electrolyte
        if e.balanced is None:
            raise ValueError("The electrolyte has no ion given by electroneutrality.")
        space = discretization.function_space(next(iter(self._concentrations.values())))
        balanced = dolfinx.fem.Function(space)
        discretization.interpolate(e.concentration(e.balanced), balanced)
        owned = space.dofmap.index_map.size_local * space.dofmap.index_map_bs
        local = balanced.x.array[:owned].min(initial=np.inf)
        return float(space.mesh.comm.allreduce(local, op=MPI.MIN))

    def local_state_of_charge(self) -> ufl.core.expr.Expr:
        """The share of the reduced ion in the couple, ``c_red / (c_red + c_ox)``."""
        c_red = self._concentrations[self._couple.reduced]
        c_ox = self._concentrations[self._couple.oxidized]
        return c_red / (c_red + c_ox + self._electrolyte.floor)


class RedoxHalfCell(HalfCell):
    r"""A half-cell with continuous concentrations.

    The concentrations are Lagrange elements of degree one or higher. One
    :class:`~sumfem.electrochemistry.NernstPlanck` transports each ion
    through the electrode and the free channels. The balance of an ion,
    ``"<name>_<ion>"``, sums two kinds of models:

    - ``"<name>_<ion>_transport"``: the transport;
    - ``"<name>_<ion>_storage"``: the storage, or with free channels
      ``"<name>_<ion>_storage_<markers>"`` in each region, see
      :class:`~sumfem.electrochemistry.TransientNernstPlanck`.

    At an inlet, Dirichlet conditions fix the concentrations at their
    reservoir values, see :meth:`inlet_conditions`.

    The discrete equations keep the sum :eq:`redox-half-cell-charge-sum`
    exactly, for test functions of the potential that vanish on an inlet,
    if the potential's degree does not exceed that of the concentrations.
    The terms of the ions are all cell terms, and sum to those of the
    charge.

    Args:
        domain: The domain of the cell.
        electrolyte: The electrolyte, see :class:`HalfCell`.
        reservoir: The reservoir concentrations, see :class:`HalfCell`.
        couple: The redox couple, see :class:`HalfCell`.
        electrode: The porous electrode, see :class:`HalfCell`.
        concentration_degree: Degree of the Lagrange elements of the
            concentrations, one or higher.
        options: The other arguments of :class:`HalfCell`.

    Raises:
        ValueError: For a degree below one, or as :class:`HalfCell`.
    """

    _concentration_degree: int
    """Degree of the Lagrange elements of the concentrations."""

    def __init__(
        self,
        domain: Domain,
        electrolyte: Electrolyte,
        reservoir: typing.Mapping[str, float | sympy.Expr],
        couple: RedoxCouple,
        electrode: PorousElectrode,
        *,
        concentration_degree: int = 1,
        **options: typing.Any,
    ):
        if concentration_degree < 1:
            raise ValueError(
                "Continuous concentrations need a degree of one or higher, "
                f"got {concentration_degree}."
            )
        self._concentration_degree = concentration_degree
        super().__init__(domain, electrolyte, reservoir, couple, electrode, **options)

    def _concentration_element(self) -> ElementSpec:
        """Return the Lagrange element of the concentration degree.

        Returns:
            The element ``("Lagrange", concentration_degree)``.
        """
        return ("Lagrange", self._concentration_degree)

    def _create_transports(
        self, velocity: ufl.core.expr.Expr | None
    ) -> dict[str, IonTransport]:
        """Create a Nernst-Planck transport of every ion over all regions.

        Args:
            velocity: The superficial velocity, or ``None`` without flow.

        Returns:
            The transport models, by the name of their balance.
        """
        name, e = self._name, self._electrolyte
        regions = tuple(region for _, region in self._regions)
        return {
            f"{name}_{ion}": NernstPlanck(
                f"{name}_{ion}_transport", e[ion], e, self._phi_l, regions, velocity
            )
            for ion in self._concentrations
        }

    def inlet_conditions(self, markers: str | tuple[str, ...]) -> list[DirichletBC]:
        """Fix every concentration at its reservoir value on an inlet.

        Args:
            markers: The facet markers of the inlet.

        Returns:
            A Dirichlet condition for each transported ion.
        """
        return [
            DirichletBC(c, markers, self._inlet[ion])
            for ion, c in self._concentrations.items()
        ]


class FiniteVolumeHalfCell(HalfCell):
    r"""A half-cell with piecewise constant concentrations.

    The concentrations are piecewise constants on simplices, an upwind
    finite volume scheme. The scheme conserves every ion in every cell.
    Upwinding keeps the concentrations free of the oscillations that
    continuous elements show at fronts the mesh does not resolve.

    One :class:`~sumfem.electrochemistry.FiniteVolumeNernstPlanck`
    transports each ion through all regions. The drift takes the upwind flux,
    and the diffusion two-point fluxes with a correction on non-orthogonal
    facets. The correction takes a least-squares gradient of each
    concentration, a field of its own, :attr:`gradients`. The current of the
    electrolyte takes these gradients in place of those in the cells, which
    vanish.

    The discrete equations do not keep the sum
    :eq:`redox-half-cell-charge-sum`, unlike those of
    :class:`DiscontinuousHalfCell`: the ions' test functions are piecewise
    constants, and the potential's are continuous. Each ion is
    conserved in every cell, its test functions being the indicators of the
    cells. With a flow, the divergence correction adds a source in each
    cell, which offsets the divergence of the discrete flow. Charge is
    conserved over the whole cell, and weakly on the support of each test
    function of the potential, see :eq:`electrolyte-conduction-jumps`.

    The balance of an ion, ``"<name>_<ion>"``, sums the transport
    ``"<name>_<ion>_transport"`` and the storage, as in
    :class:`RedoxHalfCell`.

    At the inlet, the reservoir concentrations are boundary values. They
    enter through integrals over the inlet facets: the two-point flux of the
    diffusion to them, and the upwind flux of the drift. No degree of
    freedom is fixed, as piecewise constants belong to the cells, so the cell
    has no ``inlet_conditions``.

    On a wall, no ion has a flux of diffusion, so the fit gives the gradients no
    normal component there. The walls are the current collector, an outlet,
    and the facets marked ``walls``. The fit has no condition on other
    boundary facets, so mark every closed wall.

    The membrane carries current but no flux of the ions, apart from the
    protons of a proton flux. In a
    :class:`~sumfem.electrochemistry.SupportedElectrolyte`, the ions do not
    migrate, :eq:`supported-flux`, so an ion without a flux through the
    membrane has no flux of diffusion there either, and the membrane is a
    wall of its fit. In other electrolytes, the ions migrate, and their
    diffusion balances the migration at the membrane, so the fit has no
    condition there.

    Args:
        domain: The domain of the cell, of simplices.
        electrolyte: The electrolyte, see :class:`HalfCell`.
        reservoir: The reservoir concentrations, see :class:`HalfCell`.
        couple: The redox couple, see :class:`HalfCell`.
        electrode: The porous electrode, see :class:`HalfCell`.
        inlet: Facet markers of the inlet. Empty for none.
        walls: Facet markers of closed walls, besides the current collector
            and an outlet. Empty for none.
        options: The other arguments of :class:`HalfCell`.

    Raises:
        ValueError: For walls on the inlet, an outlet without an inlet, an
            inlet on the membrane with a proton flux, or as :class:`HalfCell`.
        ComponentError: For cells other than simplices.
    """

    _inlet_markers: tuple[str, ...]
    """Facet markers of the inlet."""

    _walls: tuple[str, ...]
    """Facet markers of closed walls, besides the collector and an outlet."""

    _outlet: tuple[str, ...]
    """Facet markers of the outlet."""

    _proton_flux: bool
    """Whether the membrane passes the current as a flux of protons."""

    def __init__(
        self,
        domain: Domain,
        electrolyte: Electrolyte,
        reservoir: typing.Mapping[str, float | sympy.Expr],
        couple: RedoxCouple,
        electrode: PorousElectrode,
        *,
        inlet: tuple[str, ...] = (),
        walls: tuple[str, ...] = (),
        **options: typing.Any,
    ):
        inlet, walls = tuple(inlet), tuple(walls)
        _check_facet_inlet(inlet, options)
        if set(walls) & set(inlet):
            raise ValueError(
                f"The walls {sorted(set(walls) & set(inlet))} are on the inlet, "
                "which has a value."
            )
        self._inlet_markers = inlet
        self._walls = walls
        self._outlet = tuple(options.get("outlet", ()))
        self._proton_flux = bool(options.get("proton_flux", False))
        super().__init__(domain, electrolyte, reservoir, couple, electrode, **options)

    def _concentration_element(self) -> ElementSpec:
        """Return the element of piecewise constants.

        Returns:
            The element ``("DG", 0)``.
        """
        return ("DG", 0)

    @functools.cached_property
    def gradients(self) -> typing.Mapping[str, Field]:
        """The least-squares gradient of each concentration, by ion name.

        Each gradient is a piecewise constant vector field named
        ``"grad_<concentration>"``, e.g. ``"grad_c_V2"``.
        """
        domain = self._domain
        return types.MappingProxyType(
            {
                ion: Field(
                    f"grad_{c.name}",
                    domain,
                    ("DG", 0, (domain.gdim,)),
                    unit=CONCENTRATION / syu.m,
                    scale=1e3 / domain.length_scale,
                )
                for ion, c in self._concentrations.items()
            }
        )

    def _create_transports(
        self, velocity: ufl.core.expr.Expr | None
    ) -> dict[str, IonTransport]:
        """Create the finite volume transport of every ion over all regions.

        Args:
            velocity: The superficial velocity, or ``None`` without flow.

        Returns:
            The transport models, by the name of their balance.
        """
        name, e, inlet = self._name, self._electrolyte, self._inlet_markers
        regions = tuple(region for _, region in self._regions)
        walls = tuple(
            marker
            for marker in (*(self._collector or ()), *self._outlet, *self._walls)
            if marker not in inlet
        )
        membrane = tuple(
            marker
            for marker in (self._membrane or ())
            if marker not in inlet and marker not in walls
        )

        def ion_walls(ion: str) -> tuple[str, ...]:
            """Return the walls of an ion's fit, see the class.

            Args:
                ion: The name of the ion.

            Returns:
                The facet markers of the walls.
            """
            crosses = self._proton_flux and ion == "H"
            if isinstance(e, SupportedElectrolyte) and not crosses:
                return walls + membrane
            return walls

        return {
            f"{name}_{ion}": FiniteVolumeNernstPlanck(
                f"{name}_{ion}_transport",
                e[ion],
                e,
                self._phi_l,
                regions,
                gradient,
                self._domain.centroids,
                velocity,
                inlet,
                self._inlet[ion] if inlet else None,
                ion_walls(ion),
            )
            for ion, gradient in self.gradients.items()
        }

    def _electrolyte_gradients(self) -> typing.Mapping[str, ufl.core.expr.Expr]:
        """Return the least-squares gradients.

        Returns:
            The gradient of each concentration, by ion name.
        """
        return dict(self.gradients)


class HybridFiniteVolumeHalfCell(HalfCell):
    r"""A half-cell with piecewise constant concentrations and facet unknowns.

    The concentrations are piecewise constants on simplices, each with an
    unknown on every facet, :attr:`facet_concentrations`. A
    :class:`~sumfem.electrochemistry.HybridNernstPlanck` transports each ion,
    with the diffusion of :eq:`fv-hybrid-diffusion`, and the current of the
    electrolyte takes the gradients of the facet unknowns. The balance of an
    ion, ``"<name>_<ion>"``, sums the transport ``"<name>_<ion>_transport"``
    and the storage.

    On the inlet, the facet unknowns are fixed at the reservoir
    concentrations, see :meth:`inlet_conditions`. A flux through the
    boundary, e.g. the protons' through the membrane, enters the equations of
    the facet unknowns.

    Args:
        domain: The domain of the cell, of simplices.
        electrolyte: The electrolyte, see :class:`HalfCell`.
        reservoir: The reservoir concentrations, see :class:`HalfCell`.
        couple: The redox couple, see :class:`HalfCell`.
        electrode: The porous electrode, see :class:`HalfCell`.
        inlet: Facet markers of the inlet. Empty for none.
        stabilization: The stabilization :math:`\alpha` of
            :eq:`fv-hybrid-stabilization`.
        options: The other arguments of :class:`HalfCell`.

    Raises:
        ValueError: For an outlet without an inlet, an inlet on the membrane
            with a proton flux, or as :class:`HalfCell`.
        ComponentError: For cells other than simplices.
    """

    _inlet_markers: tuple[str, ...]
    """Facet markers of the inlet."""

    _stabilization: ufl.core.expr.Expr | float
    """The stabilization of the hybrid diffusion."""

    def __init__(
        self,
        domain: Domain,
        electrolyte: Electrolyte,
        reservoir: typing.Mapping[str, float | sympy.Expr],
        couple: RedoxCouple,
        electrode: PorousElectrode,
        *,
        inlet: tuple[str, ...] = (),
        stabilization: ufl.core.expr.Expr | float = 1.0,
        **options: typing.Any,
    ):
        # The Crouzeix-Raviart element of the facet unknowns needs simplices
        cell = domain.ufl_cell()
        if not cell.is_simplex:
            raise ComponentError(
                f"The hybrid cell needs simplices, got {cell.cellname} cells."
            )
        inlet = tuple(inlet)
        _check_facet_inlet(inlet, options)
        self._inlet_markers = inlet
        self._stabilization = stabilization
        super().__init__(domain, electrolyte, reservoir, couple, electrode, **options)

    def _concentration_element(self) -> ElementSpec:
        """Return the element of piecewise constants.

        Returns:
            The element ``("DG", 0)``.
        """
        return ("DG", 0)

    @functools.cached_property
    def facet_concentrations(self) -> typing.Mapping[str, Field]:
        """The facet unknowns of each concentration, by ion name.

        Each is of the Crouzeix-Raviart element of degree one, named
        ``"<concentration>_facets"``, e.g. ``"c_V2_facets"``.
        """
        return types.MappingProxyType(
            {
                ion: Field(
                    f"{c.name}_facets",
                    self._domain,
                    ("CR", 1),
                    unit=c.unit,
                    scale=c.scale,
                )
                for ion, c in self._concentrations.items()
            }
        )

    def _create_transports(
        self, velocity: ufl.core.expr.Expr | None
    ) -> dict[str, IonTransport]:
        """Create the hybrid finite volume transport of every ion over all regions.

        Args:
            velocity: The superficial velocity, or ``None`` without flow.

        Returns:
            The transport models, by the name of their balance.
        """
        name, e, inlet = self._name, self._electrolyte, self._inlet_markers
        regions = tuple(region for _, region in self._regions)
        return {
            f"{name}_{ion}": HybridNernstPlanck(
                f"{name}_{ion}_transport",
                e[ion],
                e,
                self._phi_l,
                regions,
                facet_field,
                velocity,
                inlet,
                self._inlet[ion] if inlet else None,
                self._stabilization,
            )
            for ion, facet_field in self.facet_concentrations.items()
        }

    def _electrolyte_gradients(self) -> typing.Mapping[str, ufl.core.expr.Expr]:
        """Return the gradients of the facet unknowns.

        Returns:
            The gradient of each concentration, by ion name.
        """
        return {ion: ufl.grad(lam) for ion, lam in self.facet_concentrations.items()}

    def _boundary_flux_field(self, ion: str) -> Field:
        """Return the facet unknowns of an ion, whose equations take boundary fluxes.

        Args:
            ion: The name of the ion.

        Returns:
            The facet unknowns of the ion's concentration.
        """
        return self.facet_concentrations[ion]

    def inlet_conditions(self) -> list[DirichletBC]:
        """Fix the facet unknowns of every concentration on the inlet.

        Returns:
            A Dirichlet condition for each transported ion, none without an
            inlet.
        """
        if not self._inlet_markers:
            return []
        return [
            DirichletBC(lam, self._inlet_markers, self._inlet[ion])
            for ion, lam in self.facet_concentrations.items()
        ]

    def initialize(self, discretization: Discretization) -> None:
        """Set a state at rest, with the facet unknowns at the reservoir values.

        See :meth:`HalfCell.initialize`, which sets the concentrations to them.

        Args:
            discretization: The discretization of the cell.
        """
        super().initialize(discretization)
        discretization.set(
            {
                lam: discretization.value(self._inlet[ion])
                if self._inlet[ion] in discretization
                else self.reservoir_concentration(ion)
                for ion, lam in self.facet_concentrations.items()
            }
        )


class DiscontinuousHalfCell(HalfCell):
    r"""A half-cell with discontinuous concentrations of degree one or higher.

    One :class:`~sumfem.electrochemistry.DiscontinuousNernstPlanck`
    transports each ion through all regions, by the method of `Ern,
    Stephansen and Zunino (2009) <https://doi.org/10.1093/imanum/drm050>`_.
    The balance of an ion, ``"<name>_<ion>"``, sums the transport
    ``"<name>_<ion>_transport"`` and the storage, as in
    :class:`RedoxHalfCell`.

    The discrete equations keep the sum
    :eq:`redox-half-cell-charge-sum` of the continuous ones. The cell solves
    the charge equation of the electrolyte,
    :math:`R_\phi(v) = 0` for every test function :math:`v` of the
    potential, and the balance of each transported ion,
    :math:`R_k(w) = 0` for every test function :math:`w` of its
    concentration. For any concentrations, not only a solution, the
    residuals satisfy the identity

    .. math::
       :label: discontinuous-half-cell-charge

       \begin{aligned}
         R_\phi(v) &= \sum_k z_k F\, R_k(v)
       \end{aligned}

    for every :math:`v` that vanishes on the inlet. The sum runs over all
    ions. The residual :math:`R_b` of the balanced ion :math:`b` is the
    balance it would have with a transport of its own. A continuous :math:`v` is also a
    test function of the ions, if the potential's degree does not exceed
    theirs. Where the transported ions' balances hold, the charge equation
    is therefore :math:`z_b F\, R_b(v) = 0`: it imposes the balance of ion
    :math:`b`, tested with continuous functions.

    The cell terms, the storage and the reaction sum as in
    :eq:`redox-half-cell-charge-sum`. The facet terms come from the
    discretization of the ions. With :math:`w` replaced by :math:`v`, the
    terms of
    :class:`~sumfem.electrochemistry.DiscontinuousNernstPlanck` fall into
    three groups:

    - The consistency and penalty terms of the diffusion and the upwind flux
      of the drift multiply :math:`[\![w]\!]`. They vanish, as :math:`v` is
      continuous. Nitsche's terms and the inflow at the inlet multiply
      :math:`w`, and vanish where :math:`v` does.
    - The advection and the divergence correction vanish in the weighted
      sum, which holds :math:`\sum_k z_k c_k = 0` by electroneutrality.
    - The symmetry terms multiply :math:`[\![c_k]\!]` and the gradient of the
      test function, and remain.

    The cell therefore adds the sum of the symmetry terms to the charge,
    whose other terms are those of :eq:`electrolyte-conduction`, see
    :meth:`_create_charge_facets`.

    The test functions of each ion include the indicator of every cell, so
    each ion is conserved in every cell. With a flow, the divergence
    correction adds a source in each cell, which offsets the divergence of
    the discrete flow. Charge is conserved over the whole cell, with
    :math:`v = 1`, and weakly on the support of each test function, see
    :eq:`electrolyte-conduction-jumps`.

    At the inlet, the reservoir concentrations are boundary values. They
    enter through integrals over the inlet facets: Nitsche's terms of the
    diffusion, and the upwind flux of the drift. No degree of freedom is
    fixed, as discontinuous elements belong to the cells, so the cell has no
    ``inlet_conditions``.

    At fronts that the mesh does not resolve, the concentrations over- and
    undershoot.

    Args:
        domain: The domain of the cell.
        electrolyte: The electrolyte, see :class:`HalfCell`.
        reservoir: The reservoir concentrations, see :class:`HalfCell`.
        couple: The redox couple, see :class:`HalfCell`.
        electrode: The porous electrode, see :class:`HalfCell`.
        concentration_degree: Degree :math:`k` of the discontinuous elements
            of the concentrations, one or higher.
        inlet: Facet markers of the inlet. Empty for none.
        penalty: The penalty constant of the facets, the default of the
            parameter ``"<name>.penalty"``. Defaults to :math:`10 k^2`.
        options: The other arguments of :class:`HalfCell`.

    Raises:
        ValueError: For a degree below one, an outlet without an inlet, an
            inlet on the membrane with a proton flux, or as :class:`HalfCell`.
    """

    _concentration_degree: int
    """Degree of the discontinuous elements of the concentrations."""

    _inlet_markers: tuple[str, ...]
    """Facet markers of the inlet."""

    _penalty_default: ExpressionOrDefault
    """The penalty constant as given, or ``None``."""

    def __init__(
        self,
        domain: Domain,
        electrolyte: Electrolyte,
        reservoir: typing.Mapping[str, float | sympy.Expr],
        couple: RedoxCouple,
        electrode: PorousElectrode,
        *,
        concentration_degree: int = 1,
        inlet: tuple[str, ...] = (),
        penalty: ExpressionOrDefault = None,
        **options: typing.Any,
    ):
        if concentration_degree < 1:
            raise ValueError(
                "Discontinuous concentrations need a degree of one or higher, "
                f"got {concentration_degree}; FiniteVolumeHalfCell has "
                "piecewise constants."
            )
        inlet = tuple(inlet)
        _check_facet_inlet(inlet, options)
        self._concentration_degree = concentration_degree
        self._inlet_markers = inlet
        self._penalty_default = penalty
        super().__init__(domain, electrolyte, reservoir, couple, electrode, **options)

    def _concentration_element(self) -> ElementSpec:
        """Return the discontinuous element of the concentration degree.

        Returns:
            The element ``("DG", concentration_degree)``.
        """
        return ("DG", self._concentration_degree)

    @functools.cached_property
    def penalty(self) -> ufl.core.expr.Expr:
        """The penalty constant of the facets, ``"<name>.penalty"``."""
        k, penalty = self._concentration_degree, self._penalty_default
        return expression_or_parameter(
            f"{self._name}.penalty",
            10.0 * k**2 if penalty is None else penalty,
            self._domain,
            doc="Penalty constant of the facets of the concentrations",
        )

    def _create_transports(
        self, velocity: ufl.core.expr.Expr | None
    ) -> dict[str, IonTransport]:
        """Create the discontinuous Galerkin transport of every ion.

        Args:
            velocity: The superficial velocity, or ``None`` without flow.

        Returns:
            The transport models, by the name of their balance.
        """
        name, e, inlet = self._name, self._electrolyte, self._inlet_markers
        regions = tuple(region for _, region in self._regions)
        return {
            f"{name}_{ion}": DiscontinuousNernstPlanck(
                f"{name}_{ion}_transport",
                e[ion],
                e,
                self._phi_l,
                regions,
                self.penalty,
                velocity,
                inlet,
                self._inlet[ion] if inlet else None,
            )
            for ion in self._concentrations
        }

    def _create_charge_facets(self) -> list[Residual]:
        r"""Create the symmetry terms of the charge of diffusion.

        The ions' symmetry terms remain in the weighted sum
        :eq:`discontinuous-half-cell-charge`, so the charge adds their sum.
        The symmetry term of ion :math:`k` takes the diffusivity
        :math:`f D_k` and the weight :math:`\omega` of
        :eq:`diffusivity-weight`. The diffusivity :math:`D_k` cancels from
        the weight, which is then that of :math:`f`, and factors out of the
        weighted average
        :eq:`dg-weighted-average`. With the inlet :math:`\Gamma_\text{in}`
        and the normal :math:`\mathbf{n}`, the sum is

        .. math::
           :label: discontinuous-half-cell-symmetry

           \begin{aligned}
             s(v) &= -\sum_F \int_F [\![q]\!]\,
               \{f \nabla v\}_\omega \cdot \mathbf{n} \,\mathrm{d}s
               - \int_{\Gamma_\text{in}} (q - q_\text{in})\,
               f \nabla v \cdot \mathbf{n} \,\mathrm{d}s, \\
             q &= F \sum_k z_k D_k c_k,
           \end{aligned}

        with the charge of diffusion :math:`q`,
        :meth:`~sumfem.electrochemistry.Electrolyte.diffusion_charge`, and its
        value :math:`q_\text{in}` at the reservoir concentrations. Both include
        the balanced ion. The sum needs diffusivities :math:`D_k` that do not
        jump across facets, e.g. constants, or expressions of a continuous
        temperature. Its terms are two models of the quantity :math:`q`:

        - ``"<name>_electrolyte_facets"``: the interior facets,
          :class:`~sumfem.models.InteriorSymmetry`, :eq:`dg-interior-symmetry`;
        - with an inlet, ``"<name>_electrolyte_inlet"``: the inlet,
          :class:`~sumfem.models.NitscheSymmetry`, :eq:`dg-nitsche-symmetry`.

        Returns:
            The terms on the interior facets, and with an inlet those at the
            inlet. None in a
            :class:`~sumfem.electrochemistry.SupportedElectrolyte`, whose ions
            carry no current.
        """
        name, e, inlet = self._name, self._electrolyte, self._inlet_markers
        if isinstance(e, SupportedElectrolyte):
            return []
        transport = self._domain.piecewise(
            {region.markers: region.transport for _, region in self._regions},
            cover=True,
        )
        charge = e.diffusion_charge()
        models: list[Residual] = [
            InteriorSymmetry(
                f"{name}_electrolyte_facets",
                self._phi_l,
                transport,
                diffusivity_weight(transport),
                quantity=charge,
            )
        ]
        if inlet:
            models.append(
                NitscheSymmetry(
                    f"{name}_electrolyte_inlet",
                    self._phi_l,
                    transport,
                    e.diffusion_charge(self._inlet),
                    inlet,
                    quantity=charge,
                )
            )
        return models


def _check_facet_inlet(
    inlet: tuple[str, ...], options: typing.Mapping[str, typing.Any]
) -> None:
    """Check the inlet of a cell whose inlet values enter on the facets.

    Args:
        inlet: Facet markers of the inlet.
        options: The other arguments of :class:`HalfCell`.

    Raises:
        ValueError: For an outlet without an inlet, as the flow then brings
            no ions in, or an inlet on the membrane with a proton flux
            through it, which gives the protons two conditions there.
    """
    if options.get("outlet") and not inlet:
        raise ValueError(
            "Discontinuous concentrations with an outlet need an inlet, through "
            "which the flow brings in the reservoir's electrolyte."
        )
    membrane = options.get("membrane", ("Membrane",)) or ()
    if options.get("proton_flux") and set(membrane) & set(inlet):
        raise ValueError(
            "A proton flux through the membrane and an inlet on it give the "
            "protons two conditions there."
        )


def _check_reservoir(
    ions: typing.Sequence[Ion],
    reservoir: typing.Mapping[str, float | sympy.Expr],
    couple: RedoxCouple,
    supported: bool = False,
) -> None:
    """Check the reaction and the reservoir against the ions.

    Args:
        ions: The ions of the electrolyte.
        reservoir: The reservoir concentrations. They must name every ion of
            the reaction, and all ions but one, which follows from
            electroneutrality, or in a supported electrolyte all ions.
        couple: The redox couple.
        supported: Whether the electrolyte is a
            :class:`~sumfem.electrochemistry.SupportedElectrolyte`, in which no
            ion follows from electroneutrality.

    Raises:
        ValueError: If the reaction or the reservoir does not match the ions.
    """
    couple.check(ions)
    unknown = sorted(set(reservoir) - {ion.name for ion in ions})
    if unknown:
        raise ValueError(f"The electrolyte has no ions {unknown}.")
    balanced = [ion.name for ion in ions if ion.name not in reservoir]
    if supported and balanced:
        raise ValueError(
            "In a supported electrolyte, the reservoir must give the "
            f"concentrations of all ions; it lacks {balanced}."
        )
    if not supported and len(balanced) != 1:
        raise ValueError(
            "The reservoir must give the concentrations of all ions but one, "
            "whose concentration follows from electroneutrality; it lacks "
            f"{balanced}."
        )
    for ion in couple.species:
        if ion not in reservoir:
            raise ValueError(
                f"The ion {ion!r} of the reaction needs a reservoir concentration."
            )
