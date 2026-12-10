# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.13.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# # A vanadium porous electrode in one dimension
#
# We charge, rest and discharge the porous electrode of the negative
# half-cell of a vanadium redox flow battery, as the 1D example of
# [RFBniCS](https://github.com/Ah-Aghabarari/RFBniCS)
# {footcite}`Aghabarari2026`. The case is idealized: the electrolyte does
# not flow, and a reservoir at one side of the electrode holds the
# concentrations constant, which lets it supply reactants and remove
# products. The demo shows how sumfem solves the coupled equations of charge
# and of the ions with the reaction at the fibres, not the operation of a
# real flow battery.
#
# The electrode runs galvanostatically: we prescribe the current density,
# and the potentials follow from the solution.
#
# We show how to:
#
# - Build the model of a redox couple and its electrolyte with
#   {py:class}`RedoxHalfCell <sumfem.electrochemistry.RedoxHalfCell>`
# - Charge, rest and discharge galvanostatically with a
#   {py:class}`Simulation <sumfem.solvers.Simulation>`
# - Follow the potential difference of the electrode and the state of
#   charge of its electrolyte
#
# ## The mathematical model
#
# We use the macro-homogeneous porous-electrode model of RFBniCS
# {footcite}`Aghabarari2026` (Section II), after
# {footcite}`NewmanTiedemann1975`. Most parameters are those of Table I
# there, several from {footcite}`MunozPerales2022`. The electrode has the
# width $W$, from the current collector at $x = 0$ to the reservoir at
# $x = W$.
#
# The electrode, of porosity $\varepsilon$, holds two phases that overlap
# everywhere:
#
# - the solid, a mat of carbon fibres, of potential $\phi_s$;
# - the electrolyte, which fills the pores, of potential $\phi_l$.
#
# The electrolyte holds five ions, $\mathrm{V^{2+}}$, $\mathrm{V^{3+}}$,
# $\mathrm{H^+}$, $\mathrm{HSO_4^-}$ and $\mathrm{SO_4^{2-}}$, each of
# concentration $c_k$ and charge number $z_k$. We solve a balance for the first
# four, and sulfate follows from electroneutrality. The specific area $a$ is
# the electrochemically active area per volume of the electrode. On it, the
# reaction $\mathrm{V^{2+} \rightleftharpoons V^{3+} + e^-}$ moves the current
# density $i$ between the phases. The current density $i$ is positive for
# oxidation, when current flows from the solid into the electrolyte.
#
# Charge is conserved in both phases, and each ion is stored, transported
# and produced:
#
# $$
# \begin{aligned}
#   -\nabla \cdot (\sigma_{\text{eff}} \nabla \phi_s) + a i &= 0, \\
#   \nabla \cdot \mathbf{i}_l - a i &= 0, \\
#   \varepsilon \frac{\partial c_k}{\partial t}
#     + \nabla \cdot \mathbf{N}_k &= s_k, \\
#   \sum_k z_k c_k &= 0.
# \end{aligned}
# $$ (half-cell)
#
# The terms of {eq}`half-cell` are:
#
# - $\sigma_{\text{eff}}$, the effective electronic conductivity of the solid;
# - $\mathbf{i}_l$, the current density of the electrolyte,
#   {eq}`electrolyte-current`, which the ions carry by migration and
#   diffusion;
# - $\mathbf{N}_k$, the Nernst-Planck flux of ion $k$,
#   {eq}`nernst-planck-flux`, of diffusion and migration only, as the
#   electrolyte does not flow, with diffusivities that Bruggeman's
#   correction reduces in the pores;
# - $s_k$, the production of ion $k$ by the reaction, with Faraday's
#   constant $F$: $s_{\mathrm{V^{2+}}} = -a i / F$,
#   $s_{\mathrm{V^{3+}}} = a i / F$, and zero for the other ions.
#
# The reaction proceeds at the Butler-Volmer current density
#
# $$
# \begin{aligned}
#   i &= F k_0 \left(
#   e^{\alpha_a F \eta / (R T)} c_{\mathrm{V^{2+}}}
#   - e^{-\alpha_c F \eta / (R T)} c_{\mathrm{V^{3+}}} \right), \\
#   \eta &= \phi_s - \phi_l - E_0,
# \end{aligned}
# $$ (half-cell-kinetics)
#
# with the overpotential $\eta$, the formal potential $E_0$, the standard
# rate constant $k_0$, the anodic and cathodic transfer coefficients
# $\alpha_a$ and $\alpha_c$, the gas constant $R$ and the temperature $T$.
#
# The applied current density $j$ is positive on discharge, negative on
# charge and zero at rest. On discharge, the current enters the solid at
# the current collector and leaves the electrolyte at the reservoir.
#
# We report the potential difference between the solid at the current
# collector and the electrolyte at the reservoir:
#
# $$
# \begin{aligned}
#   \Delta \phi &= \phi_s(0) - \phi_l(W).
# \end{aligned}
# $$ (electrode-potential-difference)
#
# We import the relevant packages:

# + tags=["hide-input"]
from mpi4py import MPI

import dolfinx.mesh
import matplotlib.pyplot as plt
import numpy as np
import sympy.physics.units as syu

from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import (
    Electrolyte,
    Ion,
    PorousElectrode,
    RedoxCouple,
    RedoxHalfCell,
)

# -

# ## The electrode
#
# The domain is an interval across the electrode, from the current
# collector at $x = 0$ to the reservoir at $x = W$. We locate its ends with
# a tolerance relative to the width, see {ref}`units-length-scale`. We keep
# the marker `Membrane`, the default of
# {py:class}`RedoxHalfCell <sumfem.electrochemistry.RedoxHalfCell>`, for the
# reservoir side, although no membrane is there:

# +
width, num_cells = 2.5e-3, 250
dtype = dolfinx.default_real_type
interval = dolfinx.mesh.create_interval(
    MPI.COMM_WORLD, num_cells, [0.0, width], dtype=dtype
)
tolerance = 100 * float(np.finfo(dtype).eps) * width
marked = discrete.MeshData.from_locators(
    interval,
    {
        0: {
            "CurrentCollector": lambda x: np.isclose(x[0], 0.0, atol=tolerance),
            "Membrane": lambda x: np.isclose(x[0], width, atol=tolerance),
        }
    },
    boundary=True,
)
domain = symbolic.Domain.from_mesh("cell", interval, length_scale=width)
# -

# The porous electrode, which fills the interval, is a carbon felt, a mat
# of carbon fibres. We give its porosity, the conductivity of its fibres,
# their specific area and their diameter, see
# {py:class}`PorousElectrode <sumfem.electrochemistry.PorousElectrode>`.
# The specific area is given independently of the diameter. The diameter,
# the Kozeny-Carman constant and the pore length of Ergun's drag matter only
# with flow, so they do not change this solution:

electrode = PorousElectrode(
    "electrode",
    domain,
    porosity=0.94,
    conductivity=3402.1 * syu.siemens / syu.m,
    specific_area=2.3e4 / syu.m,
    fiber_diameter=8.0 * syu.micrometer,
    kozeny_carman_constant=5.55,
    pore_length=100.0 * syu.micrometer,
)


# ## The electrolyte
#
# We give each ion with its charge number and its diffusivity in free
# electrolyte, in its units, which sumfem converts to SI, see
# {ref}`units-checking`. The diffusivities of $\mathrm{V^{2+}}$ and
# $\mathrm{V^{3+}}$ were measured in the concentrated vanadium electrolyte
# of a flow battery {footcite}`MunozPerales2022` (Table I).
#
# The reservoir names the transported ions, whose concentrations are
# unknowns with the balances of {eq}`half-cell`. Sulfate is not among them.
# Its concentration follows from electroneutrality, {eq}`electroneutrality`,
# which for this electrolyte reads
#
# $$
# \begin{aligned}
#   2 c_{\mathrm{V^{2+}}} + 3 c_{\mathrm{V^{3+}}} + c_{\mathrm{H^+}}
#   - c_{\mathrm{HSO_4^-}} - 2 c_{\mathrm{SO_4^{2-}}} &= 0.
# \end{aligned}
# $$ (vanadium-electroneutrality)
#
# Solved for sulfate, it gives an expression of the four unknowns:
#
# $$
# \begin{aligned}
#   c_{\mathrm{SO_4^{2-}}} &= \frac{1}{2} \left( 2 c_{\mathrm{V^{2+}}}
#   + 3 c_{\mathrm{V^{3+}}} + c_{\mathrm{H^+}}
#   - c_{\mathrm{HSO_4^-}} \right).
# \end{aligned}
# $$ (sulfate)
#
# Sulfate enters the conductivity and the diffusion current of the
# electrolyte like every other ion. The half-cell checks that the reservoir
# lacks exactly one ion, and that this ion has a charge:

# +
diffusivity = syu.m**2 / syu.second
concentration = syu.mol / syu.m**3
ions = (
    Ion("V2", 2, 8.10e-12 * diffusivity),
    Ion("V3", 3, 1.65e-11 * diffusivity),
    Ion("H", 1, 9.312e-9 * diffusivity),
    Ion("HSO4", -1, 1.33e-9 * diffusivity),
    Ion("SO4", -2, 1.065e-9 * diffusivity),
)
reservoir = {
    "V2": 300.0 * concentration,
    "V3": 300.0 * concentration,
    "H": 1000.0 * concentration,
    "HSO4": 1000.0 * concentration,
}
# -

# An {py:class}`Electrolyte <sumfem.electrochemistry.Electrolyte>` holds the
# ions, the physical constants and the properties of the solution, e.g. its
# temperature:

electrolyte = Electrolyte("electrolyte", domain, ions)

# ## The reaction and the half-cell
#
# (vanadium-half-cell-couple)=
# A {py:class}`RedoxCouple <sumfem.electrochemistry.RedoxCouple>` gives the
# reaction $\mathrm{V^{2+} \rightleftharpoons V^{3+} + e^-}$ of
# {eq}`half-cell-kinetics`. It names the reduced ion, $\mathrm{V^{2+}}$, the
# oxidized ion, $\mathrm{V^{3+}}$, and the number of electrons, which the
# charges of the ions must match. Its kinetics take the standard rate constant
# $k_0$ and the formal potential $E_0$, and keep the default transfer
# coefficients. Discharge oxidizes $\mathrm{V^{2+}}$ in this negative
# half-cell, so `oxidation_on_discharge` is true. The positive half-cell of the
# battery reduces its couple, $\mathrm{VO^{2+}/VO_2^+}$, on discharge, so it
# would set `oxidation_on_discharge` to false. The kinetics take a smooth
# positive part of the vanadium concentrations, which stays positive where the
# concentrations undershoot zero:

couple = RedoxCouple(
    reduced="V2",
    oxidized="V3",
    electrons=1,
    rate_constant=2.5e-7 * syu.m / syu.second,
    formal_potential=-0.36 * syu.volt,
    oxidation_on_discharge=True,
)

# {py:class}`RedoxHalfCell <sumfem.electrochemistry.RedoxHalfCell>` sums the
# models of {eq}`half-cell` for the couple. The other ions, $\mathrm{H^+}$,
# $\mathrm{HSO_4^-}$ and $\mathrm{SO_4^{2-}}$, take no part in the reaction.
# They carry current and keep the electrolyte neutral. The concentrations of
# the reservoir are Dirichlet conditions at the reservoir side:

cell = RedoxHalfCell(domain, electrolyte, reservoir, couple, electrode)
inlet = cell.inlet_conditions("Membrane")

# The discretization bounds the quadrature degree of the nonlinear kinetics,
# as RFBniCS does. The initial state is at rest: the concentrations of the
# reservoir, the solid at zero and the electrolyte at minus the formal
# potential:

disc = discrete.discretize(
    [cell.model, *inlet],
    discrete.DomainMaps({domain: marked}),
    max_quadrature_degree=4,
)
cell.initialize(disc)

# ## The charging and discharging schedule
#
# We charge, rest and discharge the electrode galvanostatically. Each stage
# starts with short time steps, while the electrode responds fast, and then
# takes longer ones. Each stage gives its mode, the magnitude of the current
# density in A/m², and its time steps, as pairs of a number of steps and
# their size in seconds. The mode gives the sign of the current: negative on
# charge, zero at rest and positive on discharge:

# +
schedule = (
    ("charge", 0.5, ((20, 0.1), (10, 1.0), (10, 10.0))),
    ("rest", 0.0, ((5, 0.1), (10, 1.0), (20, 2.0))),
    ("discharge", 0.5, ((20, 0.1), (10, 1.0), (10, 10.0))),
)
sign = {"charge": -1.0, "rest": 0.0, "discharge": 1.0}
# -

# ## Dimensionless groups
#
# We check the units of the model before we choose a time scheme, see
# {ref}`units-checking`. The reference time of the time derivatives is the
# length of the whole schedule. The repeating quantities are the width of the
# electrode, the scales of the concentration of $\mathrm{V^{2+}}$ and of the
# solid potential, Faraday's constant, the temperature and the diffusivity of
# $\mathrm{V^{2+}}$. From them, by the Buckingham Pi theorem,
# {py:func}`pi_groups <sumfem.symbolic.pi_groups>` gives one dimensionless
# group for every other quantity of the model:

# +
duration = sum(count * dt for *_, steps in schedule for count, dt in steps)
semi_discrete = symbolic.build_system(cell.model, check_units=True, time_scale=duration)
electrolyte = cell.electrolyte
repeating = [
    domain,
    cell.concentrations["V2"],
    cell.phi_s,
    electrolyte.F,
    electrolyte.T,
    electrolyte.diffusivity("V2"),
]
groups = symbolic.pi_groups(semi_discrete, time_scale=duration, repeating=repeating)
for group in groups:
    print(f"{group.expression} = {group.value:.3g}")


def value_of(name: str) -> float:
    """Return the value of the one group that contains a quantity.

    Args:
        name: The name of the quantity.

    Returns:
        The value of the group.
    """
    (value,) = [g.value for g in groups if name in str(g.expression)]
    return value


# -

# Most groups are ratios of like quantities, such as the diffusivities and
# the concentrations of the ions, or are dimensionless already, such as the
# porosity and the transfer coefficients. Four combinations of groups
# describe the electrode:
#
# - The group of the reference time is the [mass Fourier
#   number](https://dimless.org/docs/numbers/mass-fourier/) $D t / W^2$ of
#   $\mathrm{V^{2+}}$ over the whole schedule. It is far below one:
#   $\mathrm{V^{2+}}$ diffuses only a small part of the way across the
#   electrode. Migration also carries ions to and from the reservoir.
# - The groups of the rate constant and the specific area multiply to the
#   Damköhler number $a k_0 W^2 / D$ {footcite}`Fogler2020`, which compares
#   the reaction rate with the diffusion rate. Its square root is the
#   Thiele modulus {footcite}`Thiele1939` of a first-order reaction with
#   diffusion. Both are far above one, so diffusion can limit the reaction.
#   Through the Butler-Volmer kinetics, the reaction also depends on the
#   local concentrations and potentials, which shape where it runs.
# - The group of the current of the cell is the ratio of the current to the
#   limiting current of diffusion across the electrode, $F D c / W$
#   {footcite}`NewmanBalsara2021`, with the concentration of $\mathrm{V^{2+}}$.
#   Above one, diffusion across the electrode may not sustain the current. The
#   reaction can also consume the vanadium stored in the pores, and migration
#   also transports the ions. The current has no default, so the analysis takes
#   a unit current density, and we scale the group with the current of the
#   schedule.
# - The groups of the conductivity of the solid and of the gas constant
#   multiply to $\sigma R T / (F^2 D c)$, which compares the conductivity of
#   the solid with an ionic conductivity scale from the diffusivity and the
#   concentration of $\mathrm{V^{2+}}$. The conductivity of the electrolyte
#   sums over all ions, with their charges, effective diffusivities and
#   concentrations.
#
# Neither the Damköhler number nor the Thiele modulus is yet on
# [dimless.org](https://dimless.org/docs/numbers/):

# +
fourier = value_of("t_ref")
damkohler = value_of("rate_constant") * value_of("specific_area")
largest_current = max(current for _, current, _ in schedule)
current_ratio = value_of("cell.current") * largest_current
conductivity_ratio = value_of("electrode.conductivity") * value_of("electrolyte.R")
print(f"Mass Fourier number of the schedule: {fourier:.3g}")
print(f"Damkoehler number: {damkohler:.3g}, Thiele modulus: {np.sqrt(damkohler):.3g}")
print(f"Current to limiting current of diffusion: {current_ratio:.3g}")
print(f"Solid conductivity to ionic conductivity scale: {conductivity_ratio:.3g}")
assert fourier < 1e-2 and damkohler > 1e2 and current_ratio > 1
# -

# A {py:class}`Simulation <sumfem.solvers.Simulation>` takes the steps with
# backward Euler, checks the units, and solves every time step in
# dimensionless form, see {ref}`units-scaling`. The steps of the schedule
# change in size, so the reference time of the time derivatives is the
# largest of them. A shorter step then only makes Newton's absolute
# tolerance stricter, see {doc}`../cooling_plate`:

# +
largest_step = max(dt for *_, steps in schedule for _, dt in steps)
clock = symbolic.Clock(domain, dt=schedule[0][2][0][1])
simulation = solvers.Simulation(
    disc,
    cell.model,
    inlet,
    clock=clock,
    scheme=solvers.BDF(1),
    petsc_options={"snes_linesearch_type": "bt", "snes_max_it": 100},
    check_units=True,
    factorize_equations=True,
    time_scale=largest_step,
)
# -

# ## Charge, rest and discharge
#
# Each stage sets the current of the cell, and each part of it the size of the
# time step, before the simulation takes its steps. After every step, a
# callback records the time, the mode, the potential difference
# $\Delta \phi$ and the state of charge, the share of $\mathrm{V^{2+}}$ in the
# vanadium of the electrode:

# +
records: list[tuple[float, str, float, float]] = []
for mode, current, steps in schedule:
    disc.set({cell.current: sign[mode] * current})
    for count, dt in steps:
        disc.set({clock.dt: dt})
        simulation.run(
            num_steps=count,
            callback=lambda t, step, mode=mode: records.append(
                (t, mode, cell.voltage(disc), cell.state_of_charge(disc))
            ),
        )
times = np.array([r[0] for r in records])
modes = np.array([r[1] for r in records])
voltage = np.array([r[2] for r in records])
charge = np.array([r[3] for r in records])
# -

# Charging reduces $\mathrm{V^{3+}}$ to $\mathrm{V^{2+}}$, so the state of
# charge grows, and discharging turns it back. At rest, the current of the cell
# is zero, but the ions can still redistribute within the electrode and
# exchange with the reservoir. The reaction can still run locally, in opposite
# directions in different parts of the electrode, while its total current is
# zero. The potential difference $\Delta \phi$ is lower on charge than on
# discharge, by the overpotentials that drive the reaction either way, the
# ohmic losses and the changes in the concentrations. Sulfate, which follows
# from electroneutrality, is positive at the end of the schedule, see
# {py:meth}`minimum_balanced_concentration
# <sumfem.electrochemistry.RedoxHalfCell.minimum_balanced_concentration>`:

# +
steps = {mode: np.diff(charge[modes == mode]) for mode in ("charge", "discharge")}
print(f"State of charge after charge: {charge[modes == 'charge'][-1]:.6f}")
print(f"State of charge at the end: {charge[-1]:.6f}")
assert np.all(steps["charge"] > 0) and np.all(steps["discharge"] < 0)
rest = charge[modes == "rest"]
assert np.abs(np.diff(rest)).max() < np.abs(steps["charge"]).min()
assert voltage[modes == "charge"].mean() < voltage[modes == "discharge"].mean()
assert np.isfinite(voltage).all()
assert cell.minimum_balanced_concentration(disc) > 0
# -

# The potential difference and the state of charge through the schedule:

fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
for mode in ("charge", "rest", "discharge"):
    top.plot(times[modes == mode], 1e3 * voltage[modes == mode], ".", label=mode)
    bottom.plot(times[modes == mode], charge[modes == mode], ".", label=mode)
top.set_ylabel("Potential difference (mV)")
bottom.set_ylabel("State of charge")
bottom.set_xlabel("Time (s)")
top.legend()
plt.show()

# ## References
#
# ```{footbibliography}
# ```
