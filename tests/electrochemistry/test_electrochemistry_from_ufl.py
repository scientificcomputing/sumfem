"""The models of sumfem.electrochemistry against their formulations in plain UFL.

Only the models that the demo ``examples/electrochemistry/porous_electrode.py``
does not compare with plain UFL: the conduction and transport of an
electrolyte of ions in a porous region, also with an excess of supporting
electrolyte, the kinetics of a redox couple, with
and without mass transfer, and the facets of discontinuous concentrations in
a porous half and a free half. Each test writes the terms as the UFL file of
a DOLFINx C++ demo would and compares the assembled residual, Jacobian and
preconditioner with the model's, at the same random values of the fields.
"""

import numpy as np
import pytest
import ufl
from basix.ufl import element

from sumfem.discrete import DomainMaps, discretize
from sumfem.electrochemistry import (
    ButlerVolmer,
    DiscontinuousNernstPlanck,
    Electrolyte,
    ElectrolyteConduction,
    FiberCorrelation,
    FiniteVolumeNernstPlanck,
    HybridNernstPlanck,
    Ion,
    NernstButlerVolmer,
    NernstPlanck,
    PistonVelocity,
    PowerLawMassTransfer,
    Region,
    SupportedElectrolyte,
)
from sumfem.models import (
    Diffusion,
    InteriorSymmetry,
    NitscheSymmetry,
    PorousMedium,
    diffusivity_weight,
)
from sumfem.symbolic import (
    Domain,
    Field,
    KnownCoefficient,
    Residual,
    UFLResidual,
    build_system,
)

CELLS = ["interval", "triangle", "quadrilateral", "tetrahedron", "hexahedron"]
"""The cell types each comparison runs on."""

DOMAIN = "box"
"""The name of the symbolic domain of both formulations, see ``compare``."""


def constants(electrolyte_values):
    """The values of the electrolyte's parameters, for the plain constants."""
    return {f"plain.{name}": value for name, value in electrolyte_values.items()}


def positive_part(c, floor):
    """The electrolyte's smooth positive part ``(c + sqrt(c^2 + floor^2)) / 2``."""
    return 0.5 * (c + ufl.sqrt(c * c + floor * floor))


def velocity(gdim):
    """A uniform velocity, the same expression in both formulations."""
    return ufl.as_vector([1e-3 * (1.0 + i) for i in range(gdim)])


SIMPLICES = ["triangle", "tetrahedron"]
"""The cell types of the facets of discontinuous concentrations, on which
FFCx evaluates the cell volume of their sizes."""

POROSITY = 0.8
"""The porosity of the porous left half of the discontinuous comparisons."""

INLET = 1.2
"""The concentration at the inlet, the left side, of the comparisons."""

SIDES = {1: "Left", 2: "Right", 3: "Bottom", 4: "Top"}
"""The facet markers of the box's sides, by the ids of the plain forms."""


def create_diverging_velocity(x):
    """Create a velocity that varies in space, with divergence, and enters on the left.

    Args:
        x: The spatial coordinate.

    Returns:
        The velocity.
    """
    return ufl.as_vector([1e-3 * (1.0 + i + x[i]) for i in range(len(x))])


def create_potential(x):
    """Create a potential that varies in space, for migration.

    Args:
        x: The spatial coordinate.

    Returns:
        The potential.
    """
    return 0.01 * ufl.sin(ufl.pi * x[0]) + 0.02 * x[len(x) - 1]


def create_correction(x):
    """Create the correction of transport, Bruggeman's on the left half.

    Args:
        x: The spatial coordinate.

    Returns:
        The correction, one on the right half.
    """
    return ufl.conditional(ufl.lt(x[0], 0.5), POROSITY**1.5, 1.0)


def create_model_regions(domain):
    """Create the porous left half and the free right half of the box.

    Args:
        domain: The domain of the box.

    Returns:
        The two regions.
    """
    porous = PorousMedium("el", domain, ("LeftHalf",), porosity=POROSITY)
    return [Region.from_medium(porous), Region(("RightHalf",))]


def create_v2_electrolyte(domain, concentration, supported):
    """Create the electrolyte of V2+ of the comparisons of its transport.

    Args:
        domain: The domain of the electrolyte.
        concentration: The field of V2+.
        supported: Whether a supporting electrolyte carries the current.

    Returns:
        V2+ with SO4 2- by electroneutrality, or V2+ alone in a supporting
        electrolyte, which neither migrates nor carries current.
    """
    v2 = Ion("V2", 2, 2.4e-10, concentration)
    if supported:
        return SupportedElectrolyte("e", domain, [v2], conductivity=1.0)
    return Electrolyte("e", domain, [v2, Ion("SO4", -2, 1.065e-9)])


@pytest.mark.parametrize("tortuosity", [None, 1.42])
@pytest.mark.parametrize("cell", CELLS)
def test_conduction_and_transport_in_a_porous_region(cell, tortuosity, box, compare):
    """Conduction of an electrolyte of V2+, V3+ and H+, with SO4 2- by
    electroneutrality, and Nernst-Planck transport of the three, with
    advection of V2+, in the pores of an electrode on the left half.

    The conductivity takes the concentrations as they are, and every
    diffusivity Bruggeman's correction of the porosity. With a tortuosity,
    the plain form corrects by ``eps / tortuosity``, and the electrode gets
    the Bruggeman exponent ``ln(eps / tortuosity) / ln(eps)`` that equals it.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(mesh, element("Lagrange", cell, 1))
    W = ufl.MixedFunctionSpace(V, V, V, V)
    phi, c2, c3, h = (ufl.Coefficient(V) for _ in range(4))
    v_phi, w2, w3, wh = ufl.TestFunctions(W)
    F, R, T, eps, D2, D3, DH, DS = (ufl.Constant(mesh) for _ in range(8))
    sulfate = -(2 * c2 + 3 * c3 + h) / -2
    correction = eps**1.5 if tortuosity is None else eps / tortuosity
    conductivity = (
        F**2
        / (R * T)
        * correction
        * (4 * D2 * c2 + 9 * D3 * c3 + DH * h + 4 * DS * sulfate)
    )
    diffusion = (
        F
        * correction
        * (
            2 * D2 * ufl.grad(c2)
            + 3 * D3 * ufl.grad(c3)
            + DH * ufl.grad(h)
            - 2 * DS * ufl.grad(sulfate)
        )
    )
    current = -conductivity * ufl.grad(phi) - diffusion
    u = velocity(gdim)

    def flux(c, z, D, advected=False):
        D = correction * D
        N = -D * ufl.grad(c) - D * z * F * c / (R * T) * ufl.grad(phi)
        return N + u * c if advected else N

    dx = ufl.Measure("dx", mesh)(1)
    residual = (
        ufl.inner(-current, ufl.grad(v_phi)) * dx
        - ufl.inner(flux(c2, 2, D2, advected=True), ufl.grad(w2)) * dx
        - ufl.inner(flux(c3, 3, D3), ufl.grad(w3)) * dx
        - ufl.inner(flux(h, 1, DH), ufl.grad(wh)) * dx
    )
    names = {
        DOMAIN: mesh,
        **{n: c for n, c in zip(("phi", "c2", "c3", "h"), (phi, c2, c3, h))},
        **dict(F=F, R=R, T=T, eps=eps, D2=D2, D3=D3, DH=DH, DS=DS),
    }
    plain = UFLResidual(
        "plain",
        residual,
        [phi, c2, c3, h],
        names=names,
        markers={"dx": {1: "LeftHalf"}},
    )

    domain = Domain(DOMAIN, cell)
    potential = Field("phi", domain, ("Lagrange", 1))
    fields = [Field(name, domain, ("Lagrange", 1)) for name in ("c2", "c3", "h")]
    ions = [
        Ion("V2", 2, 2.4e-10, fields[0]),
        Ion("V3", 3, 2.4e-10, fields[1]),
        Ion("H", 1, 9.3e-9, fields[2]),
        Ion("SO4", -2, 1.065e-9),
    ]
    electrolyte = Electrolyte("e", domain, ions)
    exponent = 1.5 if tortuosity is None else np.log(0.8 / tortuosity) / np.log(0.8)
    medium = PorousMedium(
        "el", domain, ("LeftHalf",), porosity=0.8, bruggeman_exponent=exponent
    )
    region = Region.from_medium(medium)
    model = ElectrolyteConduction("charge", potential, electrolyte, region)
    model += NernstPlanck("V2", ions[0], electrolyte, potential, (region,), velocity=u)
    for ion in ions[1:3]:
        model += NernstPlanck(ion.name, ion, electrolyte, potential, (region,))

    values = {
        "F": electrolyte.F.default_si,
        "R": electrolyte.R.default_si,
        "T": electrolyte.T.default_si,
        "eps": 0.8,
        "D2": 2.4e-10,
        "D3": 2.4e-10,
        "DH": 9.3e-9,
        "DS": 1.065e-9,
    }
    compare(
        plain,
        plain.unknowns,
        model,
        [potential, *fields],
        box(cell),
        [(constants(values), {})],
    )


@pytest.mark.parametrize("cell", CELLS)
def test_conduction_and_transport_in_a_supporting_electrolyte(cell, box, compare):
    """Conduction of a supporting electrolyte, and transport of V2+ and V3+,
    with advection of V2+, in the pores of an electrode on the left half.

    The conductivity is the solution's, and Bruggeman's correction of the
    porosity applies to it as to every diffusivity. The ions neither migrate
    nor carry current.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(mesh, element("Lagrange", cell, 1))
    W = ufl.MixedFunctionSpace(V, V, V)
    phi, c2, c3 = (ufl.Coefficient(V) for _ in range(3))
    v_phi, w2, w3 = ufl.TestFunctions(W)
    kappa, eps, D2, D3 = (ufl.Constant(mesh) for _ in range(4))
    correction = eps**1.5
    u = velocity(gdim)
    dx = ufl.Measure("dx", mesh)(1)
    residual = (
        ufl.inner(correction * kappa * ufl.grad(phi), ufl.grad(v_phi)) * dx
        - ufl.inner(-correction * D2 * ufl.grad(c2) + u * c2, ufl.grad(w2)) * dx
        - ufl.inner(-correction * D3 * ufl.grad(c3), ufl.grad(w3)) * dx
    )
    names = {
        DOMAIN: mesh,
        **{n: c for n, c in zip(("phi", "c2", "c3"), (phi, c2, c3))},
        **dict(kappa=kappa, eps=eps, D2=D2, D3=D3),
    }
    plain = UFLResidual(
        "plain",
        residual,
        [phi, c2, c3],
        names=names,
        markers={"dx": {1: "LeftHalf"}},
    )

    domain = Domain(DOMAIN, cell)
    potential = Field("phi", domain, ("Lagrange", 1))
    fields = [Field(name, domain, ("Lagrange", 1)) for name in ("c2", "c3")]
    ions = [Ion("V2", 2, 2.4e-10, fields[0]), Ion("V3", 3, 1.65e-11, fields[1])]
    electrolyte = SupportedElectrolyte("e", domain, ions, conductivity=34.84)
    region = Region.from_medium(PorousMedium("el", domain, ("LeftHalf",), porosity=0.8))
    model = ElectrolyteConduction("charge", potential, electrolyte, region)
    model += NernstPlanck("V2", ions[0], electrolyte, potential, (region,), velocity=u)
    model += NernstPlanck("V3", ions[1], electrolyte, potential, (region,))

    values = {"kappa": 34.84, "eps": 0.8, "D2": 2.4e-10, "D3": 1.65e-11}
    compare(
        plain,
        plain.unknowns,
        model,
        [potential, *fields],
        box(cell),
        [(constants(values), {})],
    )


@pytest.mark.parametrize("cell", CELLS)
def test_conduction_and_transport_at_the_temperature_of_a_heat_equation(
    cell, box, compare
):
    """Conduction and Nernst-Planck transport of V2+, V3+ and H+, with SO4 2-
    by electroneutrality, at a temperature that is the unknown of a heat
    equation, so the electrolyte's equations depend on it.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(mesh, element("Lagrange", cell, 1))
    W = ufl.MixedFunctionSpace(V, V, V, V, V)
    phi, c2, c3, h, T = (ufl.Coefficient(V) for _ in range(5))
    v_phi, w2, w3, wh, wT = ufl.TestFunctions(W)
    F, R, k, D2, D3, DH, DS = (ufl.Constant(mesh) for _ in range(7))
    sulfate = (2 * c2 + 3 * c3 + h) / 2
    conductivity = (
        F**2 / (R * T) * (4 * D2 * c2 + 9 * D3 * c3 + DH * h + 4 * DS * sulfate)
    )
    diffusion = F * (
        2 * D2 * ufl.grad(c2)
        + 3 * D3 * ufl.grad(c3)
        + DH * ufl.grad(h)
        - 2 * DS * ufl.grad(sulfate)
    )
    current = -conductivity * ufl.grad(phi) - diffusion

    def flux(c, z, D):
        return -D * ufl.grad(c) - D * z * F * c / (R * T) * ufl.grad(phi)

    # Charge conservation, div(i) = 0, in the equation of the potential
    charge = ufl.inner(-current, ufl.grad(v_phi)) * ufl.dx
    # The balance of each transported ion, div(N) = 0
    vanadium2 = -ufl.inner(flux(c2, 2, D2), ufl.grad(w2)) * ufl.dx
    vanadium3 = -ufl.inner(flux(c3, 3, D3), ufl.grad(w3)) * ufl.dx
    protons = -ufl.inner(flux(h, 1, DH), ufl.grad(wh)) * ufl.dx
    # The heat equation, -div(k grad(T)) = 0
    heat = k * ufl.inner(ufl.grad(T), ufl.grad(wT)) * ufl.dx
    residual = charge + vanadium2 + vanadium3 + protons + heat
    unknowns = dict(phi=phi, c2=c2, c3=c3, h=h, T=T)
    constants_ = dict(F=F, R=R, k=k, D2=D2, D3=D3, DH=DH, DS=DS)
    plain = UFLResidual(
        "plain",
        residual,
        list(unknowns.values()),
        names={DOMAIN: mesh, **unknowns, **constants_},
    )

    domain = Domain(DOMAIN, cell)
    potential, *fields, temperature = (
        Field(name, domain, ("Lagrange", 1)) for name in unknowns
    )
    ions = [
        Ion("V2", 2, 2.4e-10, fields[0]),
        Ion("V3", 3, 2.4e-10, fields[1]),
        Ion("H", 1, 9.3e-9, fields[2]),
        Ion("SO4", -2, 1.065e-9),
    ]
    electrolyte = Electrolyte("e", domain, ions, temperature=temperature)
    assert electrolyte.T is temperature
    model = ElectrolyteConduction("charge", potential, electrolyte)
    for ion in ions[:3]:
        model += NernstPlanck(ion.name, ion, electrolyte, potential)
    model += Diffusion("heat", temperature, 0.6)

    values = {
        "F": electrolyte.F.default_si,
        "R": electrolyte.R.default_si,
        "k": 0.6,
        "D2": 2.4e-10,
        "D3": 2.4e-10,
        "DH": 9.3e-9,
        "DS": 1.065e-9,
    }
    compare(
        plain,
        plain.unknowns,
        model,
        [potential, *fields, temperature],
        box(cell),
        [(constants(values), {})],
    )


@pytest.mark.parametrize("mass_transfer", [None, "fibers", "power_law"])
@pytest.mark.parametrize("cell", CELLS)
def test_kinetics_of_a_redox_couple(cell, mass_transfer, box, compare):
    """V2+ <-> V3+ + e-, by Butler-Volmer kinetics from the positive parts of
    the concentrations, or at the surface concentrations that balance the
    reaction with mass transfer in a uniform flow: by the Sherwood
    correlation of the fibers, or by a power law of the speed.

    The current enters the equation of the solid potential and leaves that of
    the electrolyte; the reduced ion is consumed and the oxidized produced at
    the current over Faraday's constant.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(mesh, element("Lagrange", cell, 1))
    W = ufl.MixedFunctionSpace(V, V, V, V)
    phi_s, phi_l, c2, c3 = (ufl.Coefficient(V) for _ in range(4))
    v_s, v_l, w2, w3 = ufl.TestFunctions(W)
    F, R, T, floor, a, k0, E0 = (ufl.Constant(mesh) for _ in range(7))
    d, rho, mu, D2, D3, g, u_ref = (ufl.Constant(mesh) for _ in range(7))
    factor = F / (R * T) * (phi_s - phi_l - E0)
    k_a, k_c = k0 * ufl.exp(0.5 * factor), k0 * ufl.exp(-0.5 * factor)
    c_red, c_ox = positive_part(c2, floor), positive_part(c3, floor)
    if mass_transfer is not None:
        u = velocity(gdim)
        speed = ufl.sqrt(ufl.dot(u, u) + 1e-16**2)
        if mass_transfer == "fibers":
            sherwood = 7.0 * (rho * speed * d / mu) ** 0.4
            m_red = sherwood * D2 / d + 1e-14
            m_ox = sherwood * D3 / d + 1e-14
        else:
            m_red = m_ox = g * (speed / u_ref) ** 0.9818 + 1e-14
        denominator = 1.0 + k_a / m_red + k_c / m_ox
        c_ox, c_red = (
            ((1.0 + k_a / m_red) * c_ox + k_a / m_ox * c_red) / denominator,
            ((1.0 + k_c / m_ox) * c_red + k_c / m_red * c_ox) / denominator,
        )
    f = a * F * (k_a * c_red - k_c * c_ox)
    rate = f / F
    residual = (f * v_s - f * v_l + rate * w2 - rate * w3) * ufl.dx
    names = {
        DOMAIN: mesh,
        **dict(phi_s=phi_s, phi_l=phi_l, c2=c2, c3=c3),
        **dict(F=F, R=R, T=T, floor=floor, a=a, k0=k0, E0=E0),
    }
    if mass_transfer == "fibers":
        names.update(d=d, rho=rho, mu=mu, D2=D2, D3=D3)
    elif mass_transfer == "power_law":
        names.update(g=g, u_ref=u_ref)
    plain = UFLResidual("plain", residual, [phi_s, phi_l, c2, c3], names=names)

    domain = Domain(DOMAIN, cell)
    potentials = [Field(name, domain, ("Lagrange", 1)) for name in ("phi_s", "phi_l")]
    fields = [Field(name, domain, ("Lagrange", 1)) for name in ("c2", "c3")]
    ions = [
        Ion("V2", 2, 2.4e-10, fields[0]),
        Ion("V3", 3, 2.4e-10, fields[1]),
    ]
    electrolyte = Electrolyte(
        "e", domain, ions, density=1.3e3, viscosity=5e-3, concentration_floor=0.1
    )
    kinetics = dict(specific_area=1e3, rate_constant=1e-6, formal_potential=0.2)
    if mass_transfer is None:
        model = ButlerVolmer("bv", *potentials, electrolyte, "V2", "V3", **kinetics)
    else:
        model = ButlerVolmer(
            "bv",
            *potentials,
            electrolyte,
            "V2",
            "V3",
            mass_transfer=FiberCorrelation()
            if mass_transfer == "fibers"
            else PowerLawMassTransfer(7.75e-4, 0.9818, 0.37),
            velocity=velocity(gdim),
            fiber_diameter=1e-5,
            **kinetics,
        )

    values = {
        "F": electrolyte.F.default_si,
        "R": electrolyte.R.default_si,
        "T": electrolyte.T.default_si,
        "floor": 0.1,
        "a": 1e3,
        "k0": 1e-6,
        "E0": 0.2,
    }
    if mass_transfer == "fibers":
        values.update(d=1e-5, rho=1.3e3, mu=5e-3, D2=2.4e-10, D3=2.4e-10)
    elif mass_transfer == "power_law":
        values.update(g=7.75e-4, u_ref=0.37)
    compare(
        plain,
        plain.unknowns,
        model,
        [*potentials, *fields],
        box(cell),
        [(constants(values), {})],
    )


@pytest.mark.parametrize("mass_transfer", [False, True])
@pytest.mark.parametrize("cell", CELLS)
def test_nernst_kinetics_of_a_redox_couple(cell, mass_transfer, box, compare):
    """Fe2+ <-> Fe3+ + e- at the overpotential from Nernst's potential.

    The plain UFL writes the current in closed form, with the exchange
    current density over the reference concentration, ``i0 / c_ref = k0 F``,
    and with mass transfer by a power law of the speed of a uniform flow.
    sumfem solves the balance of reaction and mass transfer for the surface
    concentrations instead, so the two forms agree only if that balance is
    right. The random potentials differ by up to 2 V, more than any
    overpotential of a cell, so the temperature is high enough that the
    rate constants stay within a few orders of magnitude of the
    mass-transfer coefficients. Far beyond, the two forms assemble to
    different round-off.
    """
    temperature = 2000.0
    gdim = ufl.Cell(cell).topological_dimension
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(mesh, element("Lagrange", cell, 1))
    W = ufl.MixedFunctionSpace(V, V, V, V)
    phi_s, phi_l, c2, c3 = (ufl.Coefficient(V) for _ in range(4))
    v_s, v_l, w2, w3 = ufl.TestFunctions(W)
    F, R, T, floor, a, k0, E0, g, u_ref = (ufl.Constant(mesh) for _ in range(9))
    c_red, c_ox = positive_part(c2, floor), positive_part(c3, floor)
    f = F / (R * T)
    eta = phi_s - phi_l - E0 - ufl.ln((c_ox + floor) / (c_red + floor)) / f
    forward, backward = ufl.exp(0.5 * f * eta), ufl.exp(-0.5 * f * eta)
    current = a * k0 * F * (c_red * forward - c_ox * backward)
    names = {
        DOMAIN: mesh,
        **dict(phi_s=phi_s, phi_l=phi_l, c2=c2, c3=c3),
        **dict(F=F, R=R, T=T, floor=floor, a=a, k0=k0, E0=E0),
    }
    if mass_transfer:
        u = velocity(gdim)
        speed = ufl.sqrt(ufl.dot(u, u) + 1e-16**2)
        k_m = g * (speed / u_ref) ** 0.984 + 1e-14
        current = current / (1 + k0 * (forward / k_m + backward / k_m))
        names.update(g=g, u_ref=u_ref)
    rate = current / F
    residual = (current * v_s - current * v_l + rate * w2 - rate * w3) * ufl.dx
    plain = UFLResidual("plain", residual, [phi_s, phi_l, c2, c3], names=names)

    domain = Domain(DOMAIN, cell)
    potentials = [Field(name, domain, ("Lagrange", 1)) for name in ("phi_s", "phi_l")]
    fields = [Field(name, domain, ("Lagrange", 1)) for name in ("c2", "c3")]
    ions = [Ion("Fe2", 2, 5.7e-10, fields[0]), Ion("Fe3", 3, 4.8e-10, fields[1])]
    electrolyte = Electrolyte(
        "e", domain, ions, temperature=temperature, concentration_floor=0.1
    )
    model = NernstButlerVolmer(
        "bv",
        *potentials,
        electrolyte,
        "Fe2",
        "Fe3",
        specific_area=5.8e4,
        rate_constant=6.8e-6,
        formal_potential=0.771,
        mass_transfer=PowerLawMassTransfer(1.1e-3, 0.984, 0.37)
        if mass_transfer
        else None,
        velocity=velocity(gdim),
    )
    values = {
        "F": electrolyte.F.default_si,
        "R": electrolyte.R.default_si,
        "T": temperature,
        "floor": 0.1,
        "a": 5.8e4,
        "k0": 6.8e-6,
        "E0": 0.771,
    }
    if mass_transfer:
        values.update(g=1.1e-3, u_ref=0.37)
    compare(
        plain,
        plain.unknowns,
        model,
        [*potentials, *fields],
        box(cell),
        [(constants(values), {})],
    )


@pytest.mark.parametrize("cell", CELLS)
def test_positive_couple_with_protons_water_and_piston_velocities(cell, box, compare):
    """VO2+ + H2O <-> VO2+ + 2 H+ + e- of Shah et al. (2008), limited by the
    piston velocities ``D / delta`` of each vanadium ion.

    The reaction produces two protons and consumes one water molecule per
    vanadium ion oxidized.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(mesh, element("Lagrange", cell, 1))
    W = ufl.MixedFunctionSpace(V, V, V, V, V, V)
    phi_s, phi_l, c4, c5, ch, cw = (ufl.Coefficient(V) for _ in range(6))
    v_s, v_l, w4, w5, wh, ww = ufl.TestFunctions(W)
    F, R, T, floor, a, k0, E0 = (ufl.Constant(mesh) for _ in range(7))
    delta, D4, D5 = (ufl.Constant(mesh) for _ in range(3))
    factor = F / (R * T) * (phi_s - phi_l - E0)
    k_a, k_c = k0 * ufl.exp(0.5 * factor), k0 * ufl.exp(-0.5 * factor)
    c_red, c_ox = positive_part(c4, floor), positive_part(c5, floor)
    m_red = D4 / delta + 1e-14
    m_ox = D5 / delta + 1e-14
    denominator = 1.0 + k_a / m_red + k_c / m_ox
    c_ox, c_red = (
        ((1.0 + k_a / m_red) * c_ox + k_a / m_ox * c_red) / denominator,
        ((1.0 + k_c / m_ox) * c_red + k_c / m_red * c_ox) / denominator,
    )
    f = a * F * (k_a * c_red - k_c * c_ox)
    rate = f / F
    # A mass term for the protons and water, which only the reaction would
    # otherwise reach, so that each has a Jacobian block of its own
    residual = (
        f * v_s - f * v_l + rate * w4 - rate * w5 - 2 * rate * wh + rate * ww
    ) * ufl.dx + (ch * wh + cw * ww) * ufl.dx
    names = {
        DOMAIN: mesh,
        **dict(phi_s=phi_s, phi_l=phi_l, c4=c4, c5=c5, ch=ch, cw=cw),
        **dict(F=F, R=R, T=T, floor=floor, a=a, k0=k0, E0=E0),
        **dict(delta=delta, D4=D4, D5=D5),
    }
    unknowns = [phi_s, phi_l, c4, c5, ch, cw]
    plain = UFLResidual("plain", residual, unknowns, names=names)

    domain = Domain(DOMAIN, cell)
    potentials = [Field(name, domain, ("Lagrange", 1)) for name in ("phi_s", "phi_l")]
    fields = [Field(name, domain, ("Lagrange", 1)) for name in ("c4", "c5", "ch", "cw")]
    ions = [
        Ion("VO", 2, 3.9e-10, fields[0]),
        Ion("VO2", 1, 3.9e-10, fields[1]),
        Ion("H", 1, 9.3e-9, fields[2]),
        Ion("H2O", 0, 2.3e-9, fields[3]),
        Ion("SO4", -2, 1.1e-9),
    ]
    electrolyte = Electrolyte("e", domain, ions, concentration_floor=0.1)
    model = ButlerVolmer(
        "bv",
        *potentials,
        electrolyte,
        "VO",
        "VO2",
        mass_transfer=PistonVelocity(1e-5),
        specific_area=1e3,
        rate_constant=1e-6,
        formal_potential=1.0,
        reactants={"VO": 1, "H2O": 1},
        products={"VO2": 1, "H": 2},
    )

    class Mass(Residual):
        def residual(self):
            ch, cw = fields[2], fields[3]
            return (ch * ch.v + cw * cw.v) * domain.dx()

    model = model + Mass("mass")
    values = {
        "F": electrolyte.F.default_si,
        "R": electrolyte.R.default_si,
        "T": electrolyte.T.default_si,
        "floor": 0.1,
        "a": 1e3,
        "k0": 1e-6,
        "E0": 1.0,
        "delta": 1e-5,
        "D4": 3.9e-10,
        "D5": 3.9e-10,
    }
    compare(
        plain,
        plain.unknowns,
        model,
        [*potentials, *fields],
        box(cell),
        [(constants(values), {})],
    )


def test_the_reaction_needs_its_couple_and_ions_with_fields():
    domain = Domain(DOMAIN, "interval")
    potentials = [Field(name, domain, ("Lagrange", 1)) for name in ("phi_s", "phi_l")]
    c = [Field(name, domain, ("Lagrange", 1)) for name in ("c4", "c5")]
    ions = [
        Ion("VO", 2, 3.9e-10, c[0]),
        Ion("VO2", 1, 3.9e-10, c[1]),
        Ion("H", 1, 9.3e-9),
    ]
    electrolyte = Electrolyte("e", domain, ions)
    with pytest.raises(ValueError, match="electroneutrality"):
        ButlerVolmer(
            "bv",
            *potentials,
            electrolyte,
            "VO",
            "VO2",
            products={"VO2": 1, "H": 2},
        )
    with pytest.raises(ValueError, match="must hold the reduced ion"):
        ButlerVolmer("bv", *potentials, electrolyte, "VO", "VO2", reactants={"H": 1})


def test_a_copy_of_a_reaction_has_mass_transfer_parameters_of_its_own():
    """The reaction owns the parameters of its mass transfer, so a copy, e.g.
    of the other side of a cell, does not share them with the original. A
    fiber diameter given as a number is a constant."""
    domain = Domain(DOMAIN, "triangle")
    phi_s, phi_l, c2, c3 = (
        Field(name, domain, ("Lagrange", 1)) for name in ("phi_s", "phi_l", "c2", "c3")
    )
    ions = [Ion("V2", 2, 2.4e-10, c2), Ion("V3", 3, 2.4e-10, c3)]
    electrolyte = Electrolyte("e", domain, ions)
    for mass_transfer, names in [
        (PistonVelocity(1e-5), {"fiber_distance"}),
        (
            PowerLawMassTransfer(7.75e-4, 0.98),
            {"mass_transfer_factor", "reference_speed"},
        ),
    ]:
        model = ButlerVolmer(
            "bv",
            phi_s,
            phi_l,
            electrolyte,
            "V2",
            "V3",
            mass_transfer=mass_transfer,
            velocity=velocity(2),
        )
        parameters = build_system(model.copy("_pos")).parameters
        assert {f"bv_pos.{name}" for name in names} <= set(parameters)
        assert not {f"bv.{name}" for name in names} & set(parameters)
    model = ButlerVolmer(
        "bv",
        phi_s,
        phi_l,
        electrolyte,
        "V2",
        "V3",
        mass_transfer=FiberCorrelation(),
        velocity=velocity(2),
        fiber_diameter=1e-5,
    )
    assert "bv.fiber_diameter" not in build_system(model).parameters


@pytest.mark.parametrize("supported", [False, True], ids=["dilute", "supported"])
@pytest.mark.parametrize("cell", SIMPLICES)
def test_finite_volume_nernst_planck(cell, supported, box, compare):
    """The transport of piecewise constant V2+ matches its plain UFL.

    V2+ fills a porous half and a free half. The terms are:

    - the upwind flux of its drift, by a diverging flow and, without a
      supporting electrolyte, migration;
    - the corrected two-point fluxes of its diffusion;
    - its least-squares gradient, a second unknown, with the inlet value on
      the left side, an outlet on the right, where the flow leaves, and
      closed boundaries at the bottom and top, where the diffusion carries
      back what the drift carries across;
    - the upwind flux through the inlet;
    - the correction of the divergence.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(mesh, element("DG", cell, 0))
    Q = ufl.FunctionSpace(mesh, element("DG", cell, 0, shape=(gdim,)))
    P = ufl.FunctionSpace(mesh, element("Lagrange", cell, 1))
    c, G, t, centroids = (ufl.Coefficient(S) for S in (V, Q, V, Q))
    phi = ufl.Coefficient(P)
    w, v = ufl.TestFunctions(ufl.MixedFunctionSpace(V, Q))
    F, R, T, D = (ufl.Constant(mesh) for _ in range(4))
    x, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    area = ufl.FacetArea(mesh)
    u = create_diverging_velocity(x)
    De = t * D
    beta = u if supported else u - 2 * F / (R * T) * De * ufl.grad(phi)
    normal = ufl.dot(ufl.avg(beta), n("+"))
    upwind = normal * ufl.avg(c) + 0.5 * abs(normal) * ufl.jump(c)
    delta = gdim / (gdim + 1) * ufl.CellVolume(mesh) / area
    T_F = 1 / (delta("+") / De("+") + delta("-") / De("-"))
    between = centroids("-") - centroids("+")
    k = n("+") - between / ufl.dot(between, n("+"))
    kappa_T = (delta("+") + delta("-")) * T_F
    diffusion = T_F * ufl.jump(c) - kappa_T * ufl.dot(ufl.avg(G), k)
    residual = (upwind + diffusion) * ufl.jump(w) * ufl.dS
    to_b = x - centroids
    k_b = n - to_b / ufl.dot(to_b, n)
    bn = ufl.dot(beta, n)
    inflow = ufl.min_value(bn, 0.0) * INLET + ufl.max_value(bn, 0.0) * c
    inlet = De / delta * (c - INLET) - De * ufl.dot(G, k_b) + inflow
    residual += inlet * w * ufl.ds(1) - c * ufl.div(u) * w * ufl.dx
    difference = c("-") - c("+")
    misfit = (
        (
            (ufl.dot(G("+"), between) - difference) ** 2
            + (ufl.dot(G("-"), between) - difference) ** 2
        )
        / (2 * ufl.dot(between, between) * area("+"))
        * ufl.dS
    )
    misfit += (
        (ufl.dot(G, to_b) - (INLET - c)) ** 2
        / (2 * ufl.dot(to_b, to_b) * area)
        * ufl.ds(1)
    )
    outlets, closed = (2,), (3, 4)
    misfit += ufl.dot(G, n) ** 2 / (2 * area) * ufl.ds(outlets)
    balance = ufl.dot(beta, n) * c / De
    misfit += (ufl.dot(G, n) - balance) ** 2 / (2 * area) * ufl.ds(closed)
    residual += ufl.derivative(misfit, G, v)
    names = dict(D=D, t=t, centroids=centroids)
    if not supported:
        names.update(F=F, R=R, T=T, phi=phi)
    plain = UFLResidual(
        "plain",
        residual,
        [c, G],
        names={DOMAIN: mesh, "c": c, "G": G, **names},
        markers={"ds": SIDES},
    )

    domain = Domain(DOMAIN, cell)
    concentration = Field("c", domain, ("DG", 0))
    gradient = Field("G", domain, ("DG", 0, (gdim,)))
    potential = Field("phi", domain, ("Lagrange", 1))
    model_centroids = KnownCoefficient("centroids", domain, ("DG", 0, (gdim,)))
    electrolyte = create_v2_electrolyte(domain, concentration, supported)
    y = ufl.SpatialCoordinate(domain)
    model = FiniteVolumeNernstPlanck(
        "V2",
        electrolyte["V2"],
        electrolyte,
        potential,
        create_model_regions(domain),
        gradient,
        model_centroids,
        velocity=create_diverging_velocity(y),
        inlet=("Left",),
        inlet_value=INLET,
        outlets=tuple(SIDES[i] for i in outlets),
        closed=tuple(SIDES[i] for i in closed),
    )
    xh = ufl.SpatialCoordinate(plain.unknowns[0].domain)
    values = {"D": 2.4e-10}
    if not supported:
        values.update(
            F=electrolyte.F.default_si,
            R=electrolyte.R.default_si,
            T=electrolyte.T.default_si,
        )
    plain_values = {
        **constants(values),
        "plain.t": create_correction(xh),
        "plain.centroids": xh,
    }
    model_values = {model_centroids: y}
    if not supported:
        plain_values["plain.phi"] = create_potential(xh)
        model_values[potential] = create_potential(y)
    compare(
        plain,
        plain.unknowns,
        model,
        [concentration, gradient],
        box(cell),
        [(plain_values, model_values)],
    )


@pytest.mark.parametrize("supported", [False, True], ids=["dilute", "supported"])
@pytest.mark.parametrize("cell", SIMPLICES)
def test_hybrid_nernst_planck(cell, supported, box, compare):
    """The transport of piecewise constant V2+ with facet unknowns matches its
    plain UFL.

    V2+ fills a porous half and a free half. The terms are:

    - the upwind flux of its drift, by a diverging flow and, without a
      supporting electrolyte, migration;
    - the hybrid diffusion: the diffusion of the Crouzeix-Raviart facet
      unknowns, and the variation of the weighted squares of the cells'
      remainders at their centroids;
    - the upwind flux through the inlet on the left side;
    - the correction of the divergence.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(mesh, element("DG", cell, 0))
    Lam = ufl.FunctionSpace(mesh, element("CR", cell, 1))
    Q = ufl.FunctionSpace(mesh, element("DG", cell, 0, shape=(gdim,)))
    P = ufl.FunctionSpace(mesh, element("Lagrange", cell, 1))
    c, lam, t, centroids = (
        ufl.Coefficient(V),
        ufl.Coefficient(Lam),
        ufl.Coefficient(V),
        ufl.Coefficient(Q),
    )
    phi = ufl.Coefficient(P)
    w, mu = ufl.TestFunctions(ufl.MixedFunctionSpace(V, Lam))
    F, R, T, D = (ufl.Constant(mesh) for _ in range(4))
    x, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    u = create_diverging_velocity(x)
    De = t * D
    beta = u if supported else u - 2 * F / (R * T) * De * ufl.grad(phi)
    normal = ufl.dot(ufl.avg(beta), n("+"))
    upwind = normal * ufl.avg(c) + 0.5 * abs(normal) * ufl.jump(c)
    residual = upwind * ufl.jump(w) * ufl.dS
    bn = ufl.dot(beta, n)
    inflow = ufl.min_value(bn, 0.0) * INLET + ufl.max_value(bn, 0.0) * c
    residual += inflow * w * ufl.ds(1) - c * ufl.div(u) * w * ufl.dx
    delta = gdim / (gdim + 1) * ufl.CellVolume(mesh) / ufl.FacetArea(mesh)
    remainder = lam + ufl.dot(ufl.grad(lam), centroids - x) - c
    squared = De / delta * remainder**2 / 2
    J = (squared("+") + squared("-")) * ufl.dS + squared * ufl.ds
    residual += De * ufl.dot(ufl.grad(lam), ufl.grad(mu)) * ufl.dx
    residual += ufl.derivative(J, c, w) + ufl.derivative(J, lam, mu)
    names = dict(D=D, t=t, centroids=centroids)
    if not supported:
        names.update(F=F, R=R, T=T, phi=phi)
    plain = UFLResidual(
        "plain",
        residual,
        [c, lam],
        names={DOMAIN: mesh, "c": c, "lam": lam, **names},
        markers={"ds": SIDES},
    )

    domain = Domain(DOMAIN, cell)
    concentration = Field("c", domain, ("DG", 0))
    facets = Field("lam", domain, ("CR", 1))
    potential = Field("phi", domain, ("Lagrange", 1))
    electrolyte = create_v2_electrolyte(domain, concentration, supported)
    y = ufl.SpatialCoordinate(domain)
    model = HybridNernstPlanck(
        "V2",
        electrolyte["V2"],
        electrolyte,
        potential,
        create_model_regions(domain),
        facets,
        velocity=create_diverging_velocity(y),
        inlet=("Left",),
        inlet_value=INLET,
    )
    xh = ufl.SpatialCoordinate(plain.unknowns[0].domain)
    values = {"D": 2.4e-10}
    if not supported:
        values.update(
            F=electrolyte.F.default_si,
            R=electrolyte.R.default_si,
            T=electrolyte.T.default_si,
        )
    plain_values = {
        **constants(values),
        "plain.t": create_correction(xh),
        "plain.centroids": xh,
    }
    model_values = {}
    if not supported:
        plain_values["plain.phi"] = create_potential(xh)
        model_values[potential] = create_potential(y)
    compare(
        plain,
        plain.unknowns,
        model,
        [concentration, facets],
        box(cell),
        [(plain_values, model_values)],
    )


@pytest.mark.parametrize("supported", [False, True], ids=["dilute", "supported"])
@pytest.mark.parametrize("cell", SIMPLICES)
def test_discontinuous_nernst_planck(cell, supported, box, compare):
    """The transport of V2+ of degree one matches its plain UFL.

    V2+ fills a porous half and a free half. The terms are:

    - the Nernst-Planck flux in the cells;
    - the upwind flux of its drift;
    - the weighted interior penalty of its diffusion;
    - Nitsche's terms and the upwind flux through the inlet on the left side;
    - the correction of the divergence.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(mesh, element("DG", cell, 1))
    P = ufl.FunctionSpace(mesh, element("Lagrange", cell, 1))
    t = ufl.Coefficient(ufl.FunctionSpace(mesh, element("DG", cell, 0)))
    c, phi, w = ufl.Coefficient(V), ufl.Coefficient(P), ufl.TestFunction(V)
    F, R, T, D = (ufl.Constant(mesh) for _ in range(4))
    x, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    u = create_diverging_velocity(x)
    De = t * D
    beta = u if supported else u - 2 * F / (R * T) * De * ufl.grad(phi)
    normal = ufl.dot(ufl.avg(beta), n("+"))
    upwind = normal * ufl.avg(c) + 0.5 * abs(normal) * ufl.jump(c)
    kp, km = De("+"), De("-")
    gamma = kp * km / (kp + km)
    h = ufl.avg(ufl.CellVolume(mesh) / ufl.FacetArea(mesh))
    flux_c = (km * kp * ufl.grad(c)("+") + kp * km * ufl.grad(c)("-")) / (kp + km)
    flux_w = (km * kp * ufl.grad(w)("+") + kp * km * ufl.grad(w)("-")) / (kp + km)
    residual = (
        (upwind + 10.0 * gamma / h * ufl.jump(c)) * ufl.jump(w)
        - ufl.dot(flux_c, n("+")) * ufl.jump(w)
        - ufl.dot(flux_w, n("+")) * ufl.jump(c)
    ) * ufl.dS
    h_b = ufl.CellVolume(mesh) / ufl.FacetArea(mesh)
    nitsche = (
        10.0 * De / h_b * (c - INLET) * w
        - De * ufl.dot(ufl.grad(c), n) * w
        - (c - INLET) * De * ufl.dot(ufl.grad(w), n)
    )
    bn = ufl.dot(beta, n)
    inflow = ufl.min_value(bn, 0.0) * INLET + ufl.max_value(bn, 0.0) * c
    residual += (nitsche + inflow * w) * ufl.ds(1)
    residual -= c * ufl.div(u) * w * ufl.dx
    residual -= ufl.inner(-De * ufl.grad(c) + beta * c, ufl.grad(w)) * ufl.dx
    names = dict(D=D, t=t)
    if not supported:
        names.update(F=F, R=R, T=T, phi=phi)
    plain = UFLResidual(
        "plain",
        residual,
        c,
        names={DOMAIN: mesh, "c": c, **names},
        markers={"ds": SIDES},
    )

    domain = Domain(DOMAIN, cell)
    concentration = Field("c", domain, ("DG", 1))
    potential = Field("phi", domain, ("Lagrange", 1))
    electrolyte = create_v2_electrolyte(domain, concentration, supported)
    y = ufl.SpatialCoordinate(domain)
    model = DiscontinuousNernstPlanck(
        "V2",
        electrolyte["V2"],
        electrolyte,
        potential,
        create_model_regions(domain),
        penalty=10.0,
        velocity=create_diverging_velocity(y),
        inlet=("Left",),
        inlet_value=INLET,
    )
    xh = ufl.SpatialCoordinate(plain.unknowns[0].domain)
    values = {"D": 2.4e-10}
    if not supported:
        values.update(
            F=electrolyte.F.default_si,
            R=electrolyte.R.default_si,
            T=electrolyte.T.default_si,
        )
    plain_values = {**constants(values), "plain.t": create_correction(xh)}
    model_values = {}
    if not supported:
        plain_values["plain.phi"] = create_potential(xh)
        model_values[potential] = create_potential(y)
    compare(
        plain,
        plain.unknowns,
        model,
        [concentration],
        box(cell),
        [(plain_values, model_values)],
    )


IONS = (("V2", 2, 2.4e-10), ("V3", 3, 1.65e-11), ("H", 1, 9.3e-9))
"""Name, charge and diffusivity of the ions with fields of the comparisons of
the charge, with SO4 2- by electroneutrality."""

SULFATE = 1.065e-9
"""The diffusivity of SO4 2-."""


def create_ion_values(x):
    """Create the concentrations of the ions with fields, varying in space.

    Args:
        x: The spatial coordinate.

    Returns:
        The concentrations, positive, as expressions.
    """
    return [1.0 + 0.1 * (k + 1) * ufl.sin((k + 1) * x[0] + x[1]) for k in range(3)]


@pytest.mark.parametrize("cell", SIMPLICES)
def test_electrolyte_conduction_with_least_squares_gradients(cell, box, compare):
    """The current of diffusion of piecewise constants takes the given gradients.

    - V2+, V3+ and H+ take their given gradients, as their cell gradients
      vanish.
    - SO4 2-, by electroneutrality, takes the combination of the three.
    - The charge is that of a porous half.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(mesh, element("DG", cell, 0))
    Q = ufl.FunctionSpace(mesh, element("DG", cell, 0, shape=(gdim,)))
    P = ufl.FunctionSpace(mesh, element("Lagrange", cell, 1))
    phi = ufl.Coefficient(P)
    c = [ufl.Coefficient(V) for _ in IONS]
    G = [ufl.Coefficient(Q) for _ in IONS]
    F, R, T = (ufl.Constant(mesh) for _ in range(3))
    sulfate = -sum(z * ck for (_, z, _), ck in zip(IONS, c, strict=True)) / -2
    G_sulfate = -sum(z * Gk for (_, z, _), Gk in zip(IONS, G, strict=True)) / -2
    t = POROSITY**1.5
    conductivity = (
        F**2
        / (R * T)
        * t
        * (
            sum(z**2 * D * ck for (_, z, D), ck in zip(IONS, c, strict=True))
            + 4 * SULFATE * sulfate
        )
    )
    diffusion = (
        F
        * t
        * (
            sum(z * D * Gk for (_, z, D), Gk in zip(IONS, G, strict=True))
            - 2 * SULFATE * G_sulfate
        )
    )
    current = -conductivity * ufl.grad(phi) - diffusion
    dx = ufl.Measure("dx", mesh)(1)
    residual = ufl.inner(-current, ufl.grad(ufl.TestFunction(P))) * dx
    names = {f"c_{name}": ck for (name, _, _), ck in zip(IONS, c, strict=True)}
    names |= {f"G_{name}": Gk for (name, _, _), Gk in zip(IONS, G, strict=True)}
    plain = UFLResidual(
        "plain",
        residual,
        phi,
        names={DOMAIN: mesh, "phi": phi, "F": F, "R": R, "T": T, **names},
        markers={"dx": {1: "LeftHalf"}},
    )

    domain = Domain(DOMAIN, cell)
    potential = Field("phi", domain, ("Lagrange", 1))
    fields = [Field(f"c_{name}", domain, ("DG", 0)) for name, _, _ in IONS]
    gradients = [Field(f"G_{name}", domain, ("DG", 0, (gdim,))) for name, _, _ in IONS]
    ions = [
        Ion(name, z, D, field) for (name, z, D), field in zip(IONS, fields, strict=True)
    ]
    electrolyte = Electrolyte("e", domain, [*ions, Ion("SO4", -2, SULFATE)])
    region = Region.from_medium(
        PorousMedium("el", domain, ("LeftHalf",), porosity=POROSITY)
    )
    model = ElectrolyteConduction(
        "charge",
        potential,
        electrolyte,
        region,
        {name: G for (name, _, _), G in zip(IONS, gradients, strict=True)},
    )
    xh = ufl.SpatialCoordinate(plain.unknowns[0].domain)
    y = ufl.SpatialCoordinate(domain)
    plain_values = constants(
        {
            "F": electrolyte.F.default_si,
            "R": electrolyte.R.default_si,
            "T": electrolyte.T.default_si,
        }
    )
    model_values = {}
    for k, (name, _, _) in enumerate(IONS):
        plain_values[f"plain.c_{name}"] = create_ion_values(xh)[k]
        plain_values[f"plain.G_{name}"] = ufl.grad(create_ion_values(xh)[k])
        model_values[fields[k]] = create_ion_values(y)[k]
        model_values[gradients[k]] = ufl.grad(create_ion_values(y)[k])
    compare(
        plain,
        plain.unknowns,
        model,
        [potential],
        box(cell),
        [(plain_values, model_values)],
    )


@pytest.mark.parametrize("cell", SIMPLICES)
def test_symmetry_terms_of_the_diffusion_charge(cell, box, compare):
    """The symmetry terms of the charge of diffusion match their plain UFL.

    - V2+, V3+ and H+ are of degree one, with SO4 2- by electroneutrality.
    - The interior term spans a porous half and a free half.
    - The inlet term takes the ions' inlet values on the left side.
    - Neither term depends on the potential, so a diffusion of it gives both
      a Jacobian.
    """
    gdim = ufl.Cell(cell).topological_dimension
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(mesh, element("DG", cell, 1))
    P = ufl.FunctionSpace(mesh, element("Lagrange", cell, 1))
    t = ufl.Coefficient(ufl.FunctionSpace(mesh, element("DG", cell, 0)))
    phi, v = ufl.Coefficient(P), ufl.TestFunction(P)
    c = [ufl.Coefficient(V) for _ in IONS]
    F = ufl.Constant(mesh)
    n = ufl.FacetNormal(mesh)
    inlet = [1.0, 0.8, 1.5]
    sulfate = -sum(z * ck for (_, z, _), ck in zip(IONS, c, strict=True)) / -2
    inlet_sulfate = -sum(z * g for (_, z, _), g in zip(IONS, inlet, strict=True)) / -2

    def charge(concentrations, balanced):
        """The charge of diffusion, sum of z D c over the four ions."""
        total = sum(
            z * D * ck for (_, z, D), ck in zip(IONS, concentrations, strict=True)
        )
        return total - 2 * SULFATE * balanced

    tp, tm = t("+"), t("-")
    average = tp * tm * (ufl.grad(v)("+") + ufl.grad(v)("-")) / (tp + tm)
    jump = charge(c, sulfate)("+") - charge(c, sulfate)("-")
    residual = -F * jump * ufl.dot(average, n("+")) * ufl.dS
    difference = charge(c, sulfate) - charge(inlet, inlet_sulfate)
    residual -= F * t * difference * ufl.dot(ufl.grad(v), n) * ufl.ds(1)
    residual += ufl.inner(ufl.grad(phi), ufl.grad(v)) * ufl.dx
    names = {f"c_{name}": ck for (name, _, _), ck in zip(IONS, c, strict=True)}
    plain = UFLResidual(
        "plain",
        residual,
        phi,
        names={DOMAIN: mesh, "phi": phi, "F": F, "t": t, **names},
        markers={"ds": SIDES},
    )

    domain = Domain(DOMAIN, cell)
    potential = Field("phi", domain, ("Lagrange", 1))
    fields = [Field(f"c_{name}", domain, ("DG", 1)) for name, _, _ in IONS]
    ions = [
        Ion(name, z, D, field) for (name, z, D), field in zip(IONS, fields, strict=True)
    ]
    electrolyte = Electrolyte("e", domain, [*ions, Ion("SO4", -2, SULFATE)])
    regions = create_model_regions(domain)
    values = {name: g for (name, _, _), g in zip(IONS, inlet, strict=True)}
    transport = domain.piecewise({r.markers: r.transport for r in regions}, cover=True)
    charge = electrolyte.diffusion_charge()
    flux = create_transport_flux(transport)
    model = (
        InteriorSymmetry(
            "charge_facets",
            potential,
            flux,
            diffusivity_weight(transport),
            quantity=charge,
        )
        + NitscheSymmetry(
            "charge_inlet",
            potential,
            flux,
            electrolyte.diffusion_charge(values),
            ("Left",),
            quantity=charge,
        )
        + Diffusion("anchor", potential, 1.0)
    )
    xh = ufl.SpatialCoordinate(plain.unknowns[0].domain)
    y = ufl.SpatialCoordinate(domain)
    plain_values = {
        **constants({"F": electrolyte.F.default_si}),
        "plain.t": create_correction(xh),
    }
    model_values = {}
    for k, (name, _, _) in enumerate(IONS):
        plain_values[f"plain.c_{name}"] = create_ion_values(xh)[k]
        model_values[fields[k]] = create_ion_values(y)[k]
    compare(
        plain,
        plain.unknowns,
        model,
        [potential],
        box(cell),
        [(plain_values, model_values)],
    )


def create_transport_flux(transport):
    """Create the viscous flux of the transport factor, for the charge's facets.

    Args:
        transport: The transport factor ``t``, piecewise by region.

    Returns:
        The flux ``F(u, grad_u) = t grad_u``, whose homogeneity tensor is
        ``t I``.
    """
    return lambda u, grad_u: transport * grad_u


def create_reduced_charge(potential, electrolyte, regions, inlet, reservoir, facets):
    """Create the charge equation of the electrolyte as a half-cell builds it.

    Args:
        potential: The electrolyte potential.
        electrolyte: The electrolyte, with a field for every ion.
        regions: The regions filled with electrolyte.
        inlet: Facet markers of the inlet.
        reservoir: The concentration of every ion at the inlet.
        facets: Whether to add the symmetry terms of the charge of diffusion.

    Returns:
        The conduction in each region, and with ``facets`` the symmetry terms
        on the interior facets and at the inlet.
    """
    charge: Residual = ElectrolyteConduction(
        "charge", potential, electrolyte, regions[0]
    )
    charge += ElectrolyteConduction("charge_free", potential, electrolyte, regions[1])
    if not facets:
        return charge
    domain = potential.domain
    transport = domain.piecewise({r.markers: r.transport for r in regions}, cover=True)
    quantity = electrolyte.diffusion_charge()
    flux = create_transport_flux(transport)
    charge += InteriorSymmetry(
        "charge_facets",
        potential,
        flux,
        diffusivity_weight(transport),
        quantity=quantity,
    )
    charge += NitscheSymmetry(
        "charge_inlet",
        potential,
        flux,
        electrolyte.diffusion_charge(reservoir),
        inlet,
        quantity=quantity,
    )
    return charge


def create_full_transports(ions, electrolyte, potential, regions, inlet, reservoir):
    """Create the transport of every ion, with all its terms.

    Args:
        ions: The ions, each with a field of degree one.
        electrolyte: The electrolyte of the ions.
        potential: The electrolyte potential.
        regions: The regions filled with electrolyte.
        inlet: Facet markers of the inlet.
        reservoir: The concentration of every ion at the inlet.

    Returns:
        A :class:`DiscontinuousNernstPlanck` of each ion, in a flow with
        divergence that enters at the inlet.
    """
    velocity = create_diverging_velocity(ufl.SpatialCoordinate(potential.domain))
    return [
        DiscontinuousNernstPlanck(
            ion.name,
            ion,
            electrolyte,
            potential,
            regions,
            10.0,
            velocity,
            inlet,
            reservoir[ion.name],
        )
        for ion in ions
    ]


@pytest.mark.parametrize("facets", [True, False])
def test_charge_is_the_charge_weighted_sum_of_the_species(facets, box):
    """The reduced charge equation is the full ion equations times z F.

    A discontinuous half-cell solves a reduced charge equation: the
    conduction in the cells, and the symmetry terms of the charge of
    diffusion. The test assembles both sides of
    :eq:`discontinuous-half-cell-charge` with one continuous test function v:

    - the reduced charge equation, R_phi(v);
    - every term of every ion's transport, times z_k F, sum_k z_k F R_k(v).

    The two sides agree to round-off only if the terms that the reduced
    equation leaves out vanish:

    - the consistency, penalty and upwind terms, as v is continuous;
    - Nitsche's terms and the inflow at the inlet, as v vanishes there;
    - the advection and the divergence correction, as sulfate takes the
      values of electroneutrality in every degree of freedom.

    Without the symmetry terms, the two sides differ.
    """
    domain = Domain(DOMAIN, "triangle")
    regions = create_model_regions(domain)
    potential = Field("phi", domain, ("Lagrange", 1))
    v = Field("v", domain, ("Lagrange", 1))
    all_ions = (*IONS, ("SO4", -2, SULFATE))
    fields = [Field(f"c_{name}", domain, ("DG", 1)) for name, _, _ in all_ions]
    ions = [
        Ion(name, z, D, field)
        for (name, z, D), field in zip(all_ions, fields, strict=True)
    ]
    electrolyte = Electrolyte("e", domain, ions)
    inlet = ("Left",)
    reservoir = {"V2": 1.0, "V3": 2.0, "H": 3.0}
    reservoir["SO4"] = sum(z * reservoir[name] for name, z, _ in IONS) / 2
    charge = create_reduced_charge(
        potential, electrolyte, regions, inlet, reservoir, facets
    )
    transports = create_full_transports(
        ions, electrolyte, potential, regions, inlet, reservoir
    )

    def tested(model: Residual, field: Field) -> ufl.Form:
        """The residual of a field's equation, tested with v."""
        return ufl.replace(model.residual(), {field.v: v})

    reduced = tested(charge, potential)
    full = sum(
        ion.charge * electrolyte.F * tested(transport, ion.field)
        for transport, ion in zip(transports, ions, strict=True)
    )
    disc = discretize(
        [charge, *transports, v], DomainMaps({DOMAIN: box("triangle", n=2)})
    )
    rng = np.random.default_rng(seed=3 + 100 * disc.comm.rank)
    for field in (potential, *fields[:-1]):
        function = disc.function(field)
        function.x.array[:] = rng.uniform(0.5, 1.5, function.x.array.size)
        function.x.scatter_forward()
    # Sulfate balances the other ions in every degree of freedom, as all
    # share the element
    sulfate = disc.function(fields[-1])
    sulfate.x.array[:] = (
        sum(
            z * disc.function(field).x.array
            for (_, z, _), field in zip(IONS, fields[:-1], strict=True)
        )
        / 2
    )
    # v vanishes on the inlet, at x = 0
    disc.function(v).interpolate(lambda x: x[0] * rng.uniform(0.5, 1.5, x.shape[1]))
    expected = disc.assemble_scalar(reduced)
    difference = disc.assemble_scalar(reduced - full)
    if facets:
        assert abs(difference) < 1e-10 * abs(expected)
    else:
        assert abs(difference) > 1e-6 * abs(expected)
