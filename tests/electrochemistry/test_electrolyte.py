"""An electrolyte of ions: the ions as given, what the electrolyte derives
from them, and the models of a vanadium electrode built on it."""

import dataclasses

import pytest
import sympy.physics.units as syu
import ufl

from sumfem.discrete import DomainMaps, discretize
from sumfem.electrochemistry import (
    ButlerVolmer,
    DiscontinuousNernstPlanck,
    Electrolyte,
    ElectrolyteConduction,
    FiberCorrelation,
    FiniteVolumeNernstPlanck,
    Ion,
    IonTransport,
    NernstPlanck,
    PorousElectrode,
    PorousMedium,
    Region,
    SupportedElectrolyte,
    TransientNernstPlanck,
)
from sumfem.models import Accumulation, Diffusion
from sumfem.symbolic import (
    ComponentError,
    Domain,
    Field,
    KnownCoefficient,
    Parameter,
    build_system,
    value_at_defaults,
)

CONCENTRATION = syu.mol / syu.m**3

VALUES = {"V2": 1.0, "V3": 2.0, "H": 3.0}
"""Uniform concentrations of the transported ions, in mol/m^3."""


def vanadium(domain):
    """The ions of a negative half-cell, sulfate by electroneutrality."""
    c2, c3, h = (
        Field(name, domain, ("Lagrange", 1), unit=CONCENTRATION)
        for name in ("c2", "c3", "h")
    )
    return [
        Ion("V2", 2, 2.4e-10, c2),
        Ion("V3", 3, 2.4e-10, c3),
        Ion("H", 1, 9.3e-9, h),
        Ion("SO4", -2, 1.065e-9),
    ]


def potentials(domain):
    """The solid and the electrolyte potential."""
    return (
        Field(name, domain, ("Lagrange", 1), unit=syu.volt)
        for name in ("phi_s", "phi_l")
    )


def mean(disc, domain, expression):
    """The mean of an expression over the unit square."""
    return disc.assemble_scalar(expression * domain.dx())


def uniform(domain, square, values):
    """The electrolyte, discretized with the given uniform concentrations."""
    ions = vanadium(domain)
    electrolyte = Electrolyte("e", domain, ions)
    _, phi_l = potentials(domain)
    # The conduction holds the parameters of every ion
    model = ElectrolyteConduction("charge", phi_l, electrolyte)
    for ion in ions[:3]:
        model += NernstPlanck(ion.name, ion, electrolyte, phi_l)
    disc = discretize([model], DomainMaps({domain: square()}))
    for ion in ions[:3]:
        disc.function(ion.field).x.array[:] = values[ion.name]
    return electrolyte, disc


def test_the_electrolyte_keeps_the_ions_as_given(domain):
    ions = vanadium(domain)
    electrolyte = Electrolyte("e", domain, ions)
    assert list(electrolyte.ions) == [ion.name for ion in ions]
    assert all(electrolyte[ion.name] is ion for ion in ions)
    assert electrolyte["SO4"].concentration is None


def test_the_diffusivity_is_a_parameter_of_the_electrolyte(domain):
    electrolyte = Electrolyte("e", domain, vanadium(domain))
    diffusivity = electrolyte.diffusivity("H")
    assert diffusivity.name == "e.D_H"
    assert diffusivity.default_si == pytest.approx(9.3e-9)
    assert diffusivity is electrolyte.diffusivity("H")


def test_the_balanced_ion_follows_from_electroneutrality(domain, square):
    electrolyte, disc = uniform(domain, square, VALUES)
    charge = sum(electrolyte[n].charge * c for n, c in VALUES.items())
    sulfate = mean(disc, domain, electrolyte.concentration("SO4"))
    assert sulfate == pytest.approx(-charge / electrolyte["SO4"].charge)


def test_concentrations_keep_their_sign(domain, square):
    """The electrolyte gives a concentration that undershoots zero as it is,
    and the balanced one from it."""
    electrolyte, disc = uniform(domain, square, {**VALUES, "V2": -1.0})
    assert mean(disc, domain, electrolyte.concentration("V2")) == pytest.approx(-1.0)
    sulfate = (2 * -1.0 + 3 * VALUES["V3"] + VALUES["H"]) / 2
    assert mean(disc, domain, electrolyte.concentration("SO4")) == pytest.approx(
        sulfate
    )


def test_the_current_is_the_charge_the_ions_carry(domain, square):
    """The electrolyte current equals ``F sum_j z_j N_j``, with the
    Nernst-Planck fluxes of every ion, sulfate's from electroneutrality, in
    a porous region with advection, also where V2+ undershoots zero.

    A regression test: the conductivity once took the positive part of the
    vanadium concentrations while migration did not, so conduction did not
    carry the charge the ions moved where a concentration was negative.
    """
    ions = vanadium(domain)
    electrolyte = Electrolyte("e", domain, ions)
    _, phi_l = potentials(domain)
    region = Region(porosity=0.6)
    velocity = ufl.as_vector((1e-3, 2e-3))
    transport = [
        NernstPlanck(ion.name, ion, electrolyte, phi_l, (region,), velocity)
        for ion in ions[:3]
    ]
    model = ElectrolyteConduction("charge", phi_l, electrolyte, region)
    for summand in transport:
        model += summand
    disc = discretize([model], DomainMaps({domain: square()}))
    profiles = {
        ions[0].field: lambda x: -1.0 + 3.0 * x[0],
        ions[1].field: lambda x: 2.0 + x[1],
        ions[2].field: lambda x: 3.0 + x[0] * x[1],
        phi_l: lambda x: x[0] ** 2 + 0.5 * x[1],
    }
    for field, profile in profiles.items():
        disc.function(field).interpolate(profile)

    e, sulfate = electrolyte, ions[3]
    c = e.concentration(sulfate.name)
    D = region.transport * e.diffusivity(sulfate.name)
    migration = D * sulfate.charge * e.F * c / (e.R * e.T) * ufl.grad(phi_l)
    fluxes = [m.flux() for m in transport]
    fluxes.append(-D * ufl.grad(c) - migration + velocity * c)
    charges = [e.F * ion.charge * N for ion, N in zip(ions, fluxes)]
    current = e.current_density(phi_l, region.transport)

    # The charge fluxes of the ions largely cancel, so the round-off is
    # relative to them, not to the current
    difference = current - sum(charges)
    error = mean(disc, domain, ufl.inner(difference, difference))
    size = sum(mean(disc, domain, ufl.inner(q, q)) for q in charges)
    assert mean(disc, domain, ufl.inner(current, current)) > 0
    assert error <= 1e-24 * size


@pytest.mark.parametrize(
    "ions, message",
    [
        (lambda c: [Ion("H", 1, 1.0, c), Ion("H", 1, 1.0, c)], "unique"),
        (
            lambda c: [Ion("H", 1, 1.0, c), Ion("A", -1, 1.0), Ion("B", -1, 1.0)],
            "At most",
        ),
    ],
)
def test_invalid_ions_are_rejected(domain, ions, message):
    c = Field("c", domain, ("Lagrange", 1), unit=CONCENTRATION)
    with pytest.raises(ValueError, match=message):
        Electrolyte("e", domain, ions(c))


def test_an_electrolyte_without_concentrations_takes_them_in_a_copy(domain):
    """The copy shares the parameters, and the original keeps no concentrations."""
    ions = [dataclasses.replace(ion, concentration=None) for ion in vanadium(domain)]
    electrolyte = Electrolyte("e", domain, ions, temperature=300.0)
    assert electrolyte.balanced is None
    for undefined in (
        lambda e: e.concentration("V2"),
        lambda e: e.conductivity(1.0),
        lambda e: e.diffusion_charge(),
    ):
        with pytest.raises(ValueError, match="no concentrations"):
            undefined(electrolyte)

    concentrations = {ion.name: ion.concentration for ion in vanadium(domain)}
    del concentrations["SO4"]
    bound = electrolyte.with_concentrations(concentrations)
    assert type(bound) is Electrolyte and bound is not electrolyte
    assert bound.balanced == "SO4"
    assert bound.concentration("V2") is concentrations["V2"]
    for shared in ("F", "R", "T", "floor", "density", "viscosity"):
        assert getattr(bound, shared) is getattr(electrolyte, shared)
    assert bound.diffusivity("H") is electrolyte.diffusivity("H")
    assert electrolyte["V2"].concentration is None
    with pytest.raises(ValueError, match="no concentrations"):
        electrolyte.concentration("V2")

    with pytest.raises(ValueError, match="already"):
        bound.with_concentrations(concentrations)
    with pytest.raises(ValueError, match="not ions of"):
        electrolyte.with_concentrations({**concentrations, "Cl": concentrations["H"]})
    with pytest.raises(ValueError, match="At most"):
        electrolyte.with_concentrations({"V2": concentrations["V2"]})
    with pytest.raises(ValueError, match="at least one"):
        Electrolyte("e", domain, [Ion("A", -1, 1.0)]).with_concentrations({})


def test_transport_needs_a_transported_ion_of_the_electrolyte(domain):
    ions = vanadium(domain)
    electrolyte = Electrolyte("e", domain, ions)
    _, phi_l = potentials(domain)
    with pytest.raises(TypeError, match="electroneutrality"):
        NernstPlanck("SO4", ions[3], electrolyte, phi_l)
    with pytest.raises(TypeError, match="electroneutrality"):
        ions[3].field
    stranger = Ion("V2", 2, 2.4e-10, ions[0].field)
    with pytest.raises(ValueError, match="not in"):
        NernstPlanck("V2", stranger, electrolyte, phi_l)


@pytest.mark.parametrize("spec", [("Lagrange", 1), ("DG", 0), ("DG", 1)])
def test_facet_models_need_a_discontinuous_concentration_of_their_degree(domain, spec):
    """The two-point fluxes need degree zero; the interior penalty, one or higher."""
    c = Field("c", domain, spec, unit=CONCENTRATION)
    ions = [Ion("V2", 2, 2.4e-10, c), Ion("SO4", -2, 1.065e-9)]
    electrolyte = Electrolyte("e", domain, ions)
    _, phi_l = potentials(domain)
    G = Field("G", domain, ("DG", 0, (2,)))
    centroids = KnownCoefficient("centroids", domain, ("DG", 0, (2,)))
    if spec != ("DG", 0):
        with pytest.raises(ComponentError, match="degree 0,"):
            FiniteVolumeNernstPlanck(
                "V2", ions[0], electrolyte, phi_l, [Region()], G, centroids
            )
    if spec != ("DG", 1):
        with pytest.raises(ComponentError, match="degree 1 or higher"):
            DiscontinuousNernstPlanck(
                "V2", ions[0], electrolyte, phi_l, [Region()], 10.0
            )


def test_diffusion_charge_needs_the_value_of_every_transported_ion(domain):
    electrolyte = Electrolyte("e", domain, vanadium(domain))
    with pytest.raises(ValueError, match="'H'"):
        electrolyte.diffusion_charge({"V2": 1.0, "V3": 2.0})


def test_transient_transport_is_storage_and_transport(domain):
    """The balance of an ion is its storage in the region and its transport."""
    ions = vanadium(domain)
    electrolyte = Electrolyte("e", domain, ions)
    _, phi_l = potentials(domain)
    region = Region(("Electrode",), porosity=0.7)
    transport = NernstPlanck("V2_transport", ions[0], electrolyte, phi_l, (region,))
    balance = TransientNernstPlanck("V2", transport)
    assert [m.name for m in balance.components] == ["V2_storage", "V2_transport"]
    assert isinstance(balance.components[0], Accumulation)
    assert balance.ion is ions[0] and balance.transport is transport
    assert isinstance(transport, IonTransport)


@pytest.mark.parametrize("degree", [0, 1])
def test_discontinuous_transport_stores_in_each_region(domain, degree):
    """A discontinuous ion's balance stores in each region of its transport."""
    c = Field("c", domain, ("DG", degree), unit=CONCENTRATION)
    ions = [Ion("V2", 2, 2.4e-10, c), Ion("SO4", -2, 1.065e-9)]
    electrolyte = Electrolyte("e", domain, ions)
    _, phi_l = potentials(domain)
    regions = [Region(("Electrode",), porosity=0.7), Region(("Channel",))]
    transport: FiniteVolumeNernstPlanck | DiscontinuousNernstPlanck
    if degree == 0:
        G = Field("G", domain, ("DG", 0, (2,)))
        centroids = KnownCoefficient("centroids", domain, ("DG", 0, (2,)))
        transport = FiniteVolumeNernstPlanck(
            "V2_transport", ions[0], electrolyte, phi_l, regions, G, centroids
        )
    else:
        transport = DiscontinuousNernstPlanck(
            "V2_transport", ions[0], electrolyte, phi_l, regions, 10.0
        )
    assert isinstance(transport, IonTransport)
    balance = TransientNernstPlanck("V2", transport)
    storage = balance.components[:2]
    assert [m.name for m in storage] == ["V2_storage_Electrode", "V2_storage_Channel"]
    assert all(isinstance(m, Accumulation) for m in storage)
    assert balance.components[2:] == transport.components


def test_a_vanadium_electrode_has_consistent_units(domain):
    ions = vanadium(domain)
    electrolyte = Electrolyte("e", domain, ions, density=1e3, viscosity=1e-3)
    electrode = PorousElectrode(
        "electrode", domain, porosity=0.9, specific_area=1e4, fiber_diameter=1e-5
    )
    phi_s, phi_l = potentials(domain)
    u = Field("u", domain, ("Lagrange", 1, (2,)), unit=syu.m / syu.second)
    region = electrode.region
    model = ElectrolyteConduction("charge", phi_l, electrolyte, region)
    for ion in ions[:3]:
        model += NernstPlanck(ion.name, ion, electrolyte, phi_l, (region,), velocity=u)
    model += ButlerVolmer(
        "reaction",
        phi_s,
        phi_l,
        electrolyte,
        "V2",
        "V3",
        mass_transfer=FiberCorrelation(),
        velocity=u,
        specific_area=electrode.specific_area,
        fiber_diameter=electrode.fiber_diameter,
    )
    system = build_system(model, check_units=True)
    assert {f.name for f in system.unknowns} >= {"phi_s", "phi_l", "c2", "c3", "h"}


def test_the_resistance_to_flow_is_given_or_follows_from_the_fibers(domain):
    """A porous medium uses its permeability and Forchheimer coefficient as
    given; a fibrous electrode derives them from Kozeny and Carman's and
    Ergun's relations."""
    permeability = Parameter("k", domain, default=1e-10, unit=syu.m**2)
    medium = PorousMedium("medium", domain, permeability=permeability, forchheimer=2e4)
    assert medium.permeability() is permeability
    assert float(value_at_defaults(medium.forchheimer())) == pytest.approx(2e4)
    porosity, diameter, constant, length = 0.9, 1e-5, 5.55, 1e-4
    electrode = PorousElectrode(
        "electrode",
        domain,
        porosity=porosity,
        fiber_diameter=diameter * syu.m,
        kozeny_carman_constant=constant,
        pore_length=length * syu.m,
    )
    kozeny_carman = diameter**2 * porosity**3 / (constant * (1 - porosity) ** 2)
    ergun = 1.75 * (1 - porosity) / (length * porosity**3)
    assert float(value_at_defaults(electrode.permeability())) == pytest.approx(
        kozeny_carman
    )
    assert float(value_at_defaults(electrode.forchheimer())) == pytest.approx(ergun)


def test_the_balanced_ion_needs_a_charge():
    domain = Domain("cell", "interval")
    c = Field("c", domain, ("Lagrange", 1))
    with pytest.raises(ValueError, match="has no charge"):
        Electrolyte("e", domain, [Ion("A", 1, 1e-9, c), Ion("N", 0, 1e-9)])


def test_the_temperature_can_be_the_field_of_a_heat_equation(domain):
    """A temperature given as a field replaces the parameter ``"e.T"``, and
    the electrolyte's models keep consistent units with it."""
    T = Field("T", domain, ("Lagrange", 1), unit=syu.kelvin, scale=300.0)
    ions = vanadium(domain)
    electrolyte = Electrolyte("e", domain, ions, temperature=T)
    assert electrolyte.T is T
    _, phi_l = potentials(domain)
    model = ElectrolyteConduction("charge", phi_l, electrolyte)
    for ion in ions[:3]:
        model += NernstPlanck(ion.name, ion, electrolyte, phi_l)
    conductivity = Parameter(
        "heat.k", domain, default=0.6, unit=syu.watt / (syu.m * syu.kelvin)
    )
    model += Diffusion("heat", T, conductivity)
    system = build_system(model, check_units=True)
    assert "e.T" not in system.parameters
    assert T in system.unknowns


KAPPA = 34.84
"""Conductivity of a supported vanadium electrolyte in S/m, the base liquid
conductivity of RfbFoam's flow-through case."""


def test_a_supported_electrolyte_transports_every_ion(domain):
    """The supporting ions keep the solution neutral, so no ion follows from
    electroneutrality: every ion needs a field, given with the ions or by
    with_concentrations."""
    ions = vanadium(domain)
    with pytest.raises(ValueError, match="needs a field"):
        SupportedElectrolyte("e", domain, ions, conductivity=KAPPA)
    unbound = [dataclasses.replace(ion, concentration=None) for ion in ions]
    electrolyte = SupportedElectrolyte("e", domain, unbound, conductivity=KAPPA)
    fields = {ion.name: ion.concentration for ion in ions[:3]}
    with pytest.raises(ValueError, match="needs a concentration"):
        electrolyte.with_concentrations(fields)
    sulfate = Field("so4", domain, ("Lagrange", 1), unit=CONCENTRATION)
    bound = electrolyte.with_concentrations({**fields, "SO4": sulfate})
    assert isinstance(bound, SupportedElectrolyte)
    assert bound.balanced is None
    assert bound.conductivity() == electrolyte.conductivity()


def test_a_supported_electrode_has_consistent_units(domain, square):
    """Conduction, transport without migration and kinetics with mass
    transfer of V2+ and V3+ in a supporting electrolyte. The conductivity is
    the solution's, times the correction."""
    c2, c3 = (
        Field(name, domain, ("Lagrange", 1), unit=CONCENTRATION)
        for name in ("c2", "c3")
    )
    ions = [Ion("V2", 2, 2.4e-10, c2), Ion("V3", 3, 2.4e-10, c3)]
    electrolyte = SupportedElectrolyte(
        "e",
        domain,
        ions,
        conductivity=KAPPA * syu.siemens / syu.m,
        density=1e3,
        viscosity=1e-3,
    )
    electrode = PorousElectrode(
        "electrode", domain, porosity=0.9, specific_area=1e4, fiber_diameter=1e-5
    )
    phi_s, phi_l = potentials(domain)
    u = Field("u", domain, ("Lagrange", 1, (2,)), unit=syu.m / syu.second)
    region = electrode.region
    model = ElectrolyteConduction("charge", phi_l, electrolyte, region)
    for ion in ions:
        model += NernstPlanck(ion.name, ion, electrolyte, phi_l, (region,), velocity=u)
    model += ButlerVolmer(
        "reaction",
        phi_s,
        phi_l,
        electrolyte,
        "V2",
        "V3",
        mass_transfer=FiberCorrelation(),
        velocity=u,
        specific_area=electrode.specific_area,
        fiber_diameter=electrode.fiber_diameter,
    )
    build_system(model, check_units=True)
    disc = discretize([model], DomainMaps({domain: square()}))
    correction = 0.37
    conductivity = mean(disc, domain, electrolyte.conductivity(correction))
    assert conductivity == pytest.approx(correction * KAPPA)
