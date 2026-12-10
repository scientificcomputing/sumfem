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

# # A one-dimensional porous-electrode model
#
# In this example, we simulate the transient electrochemical response
# of an idealized one-dimensional porous electrode using the
# V²⁺/V³⁺ redox couple of a vanadium redox flow battery, following
# the 1D formulation of
# [RFBniCS](https://github.com/Ah-Aghabarari/RFBniCS)
# {footcite}`Aghabarari2026`.
#
# We neglect electrolyte flow and prescribe constant species
# concentrations at the electrolyte-reservoir boundary to allow
# reactant replenishment and product removal. The example illustrates
# how sumfem solves the coupled species and charge conservation
# equations with interfacial Faradaic reactions, rather than
# representing the operation of a realistic redox flow battery
# half-cell.
#
# We show how to:
#
# - Build a coupled electrochemical model for a specified redox
#   couple and electrolyte using
#   {py:class}`RedoxHalfCell <sumfem.electrochemistry.RedoxHalfCell>`
# - Simulate galvanostatic charging and discharging, separated by
#   a zero-current rest period, with a
#   {py:class}`Simulation <sumfem.solvers.Simulation>`
# - Follow the electrode potential difference and the state of charge
#   of the electrolyte within the porous electrode
#
# ## The mathematical model
#
# We use the one-dimensional macro-homogeneous porous-electrode
# formulation described in Section II of RFBniCS
# {footcite}`Aghabarari2026`, based on the porous-electrode theory
# of {footcite}`NewmanTiedemann1975`. Most model parameters are
# taken from Table I of RFBniCS, including several reported by
# {footcite}`MunozPerales2022`.
# The computational domain extends across a porous electrode of
# width $W$, from the current collector at $x=0$ to an
# electrolyte reservoir at $x=W$.
#
# We represent the porous electrode of porosity $\varepsilon$
# as two overlapping continua:
#
# - the solid, a mat of carbon fibers, of potential $\phi_s$;
# - the liquid phase, the electrolyte occupying the pore space, with
#   electric potential $\phi_l$.
#
# The electrolyte contains five ionic species: V²⁺, V³⁺, H⁺,
# HSO₄⁻ and SO₄²⁻, each with concentration $c_k$ and charge
# number $z_k$. We solve the species conservation equations
# for the first four ions and determine the sulfate concentration
# from electroneutrality.
# The specific interfacial surface area $a$ is the electrochemically
# active interface area per unit electrode volume. The reaction
# $\mathrm{V^{2+} \rightleftharpoons V^{3+} + e^-}$ transfers
# current between the solid and electrolyte phases. The interfacial
# current density $i$ is positive for oxidation, corresponding to
# conventional current transfer from the solid to the electrolyte,
# and negative for reduction.
#
# We conserve charge in both phases and account for species
# accumulation, transport, and electrochemical production or
# consumption. We determine the sulfate concentration through
# electroneutrality:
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
# - $\sigma_{\text{eff}}$, the effective electronic conductivity of the solid phase;
# - $\mathbf{i}_l$, the ionic current density in the electrolyte,
#   {eq}`electrolyte-current`, which accounts for ionic migration
#   and diffusion;
# - $\mathbf{N}_k$, the Nernst-Planck molar flux of ion $k$,
#   {eq}`nernst-planck-flux`, accounting for diffusion and migration.
#   We neglect convection in this example and calculate the effective
#   diffusivity using Bruggeman's correction,
#   $D_k^{\text{eff}} = \varepsilon^{3/2} D_k$;
# - $s_k$, the volumetric molar source term of ion $k$ due to
#   the electrochemical reaction, with Faraday's constant $F$:
#   $s_{\mathrm{V^{2+}}} = -a i / F$,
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
# The applied current density $j$ is positive during discharge,
# negative during charge, and zero during rest. For positive $j$,
# conventional current enters the solid through the current
# collector and leaves the electrolyte through the
# electrolyte-reservoir boundary. For negative $j$, the current
# direction is reversed.
#
# We calculate the electrode potential difference as the solid
# potential at the current collector minus the electrolyte
# potential at the electrolyte-reservoir boundary,
# $\phi_s(0)-\phi_l(W)$.
#
# We import the relevant packages:

# + tags=["hide-input"]
from mpi4py import MPI

import dolfinx.mesh
import matplotlib.pyplot as plt
import numpy as np
import sympy.physics.units as syu

from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import Ion, PorousElectrode, RedoxCouple, RedoxHalfCell

# -

# ## The electrode
#
# The computational domain is an interval extending across the
# porous electrode from the current collector at $x = 0$ to the
# electrolyte-reservoir boundary at $x = W$. We locate the two
# boundaries using a tolerance relative to the electrode width,
# see {ref}`units-length-scale`:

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

# We retain the boundary marker `Membrane` for compatibility
# with the default boundary naming of RedoxHalfCell, although
# it represents an electrolyte-reservoir boundary in this example.
# The porous electrode is a carbon felt occupying the entire
# computational domain. Its properties include the porosity,
# the intrinsic electronic conductivity of the carbon fibers,
# the specific interfacial surface area, and the fiber diameter,
# see
# {py:class}`PorousElectrode <sumfem.electrochemistry.PorousElectrode>`.
# We prescribe a fiber diameter of $8\,\mu\mathrm{m}$.
# The specific interfacial surface area is prescribed independently
# of the fiber diameter. Since electrolyte flow is neglected in
# this example, the fiber diameter, the Kozeny-Carman constant,
# and the characteristic pore length do not affect the solution:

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


# ## The electrolyte and electrochemical model
#
# We specify the ionic species of the electrolyte, together with
# their charge numbers and molecular diffusivities in the bulk
# electrolyte. sumfem converts dimensional quantities to SI units,
# see {ref}`units-checking`. To avoid evaluating the reaction kinetics with negative
# concentrations due to numerical undershoots, we use a smooth
# approximation of the positive part of the vanadium concentrations.
# The reservoir dictionary specifies the ionic species whose
# concentrations are solved independently through the species
# conservation equations in {eq}`half-cell`.
# The sulfate concentration is not an independent unknown but is
# determined from the electroneutrality constraint,
# {eq}`electroneutrality`, which for the considered electrolyte gives
#
# $$
# \begin{aligned}
#   2 c_{\mathrm{V^{2+}}} + 3 c_{\mathrm{V^{3+}}} + c_{\mathrm{H^+}}
#   - c_{\mathrm{HSO_4^-}} - 2 c_{\mathrm{SO_4^{2-}}} &= 0.
# \end{aligned}
# $$ (vanadium-electroneutrality)
#
# Rearranging this equation gives the sulfate concentration
# in terms of the four independently solved concentrations:
#
# $$
# \begin{aligned}
#   c_{\mathrm{SO_4^{2-}}} &= \frac{1}{2} \left( 2 c_{\mathrm{V^{2+}}}
#   + 3 c_{\mathrm{V^{3+}}} + c_{\mathrm{H^+}}
#   - c_{\mathrm{HSO_4^-}} \right).
# \end{aligned}
# $$ (sulfate)
#
# Although the sulfate concentration is not solved independently,
# it contributes to the ionic conductivity and the diffusion
# contribution to the electrolyte current density, like the
# concentrations of the other ionic species.
#
# The diffusivities of $\mathrm{V^{2+}}$ and $\mathrm{V^{3+}}$
# were measured in the concentrated vanadium electrolyte of a
# flow battery {footcite}`MunozPerales2022` (Table I).
#
# The RedoxHalfCell class requires exactly one ionic species to
# be omitted from the reservoir dictionary and determines its
# concentration from electroneutrality. This species must have
# a nonzero charge number:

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

# (vanadium-half-cell-couple)=
# We define the redox reaction
# $\mathrm{V^{2+} \rightleftharpoons V^{3+} + e^-}$
# using
# {py:class}`RedoxCouple <sumfem.electrochemistry.RedoxCouple>`.
# We specify the reduced species (V²⁺), the oxidized species
# (V³⁺), and the number of electrons transferred per reaction.
# The reaction must satisfy charge conservation.
# The kinetic parameters are the standard rate constant $k_0$
# and the formal potential $E_0$ in {eq}`half-cell-kinetics`.
# The V²⁺/V³⁺ redox couple corresponds to the negative half-cell
# of a VRFB, where oxidation occurs during discharge.
# We therefore set `oxidation_on_discharge=True`.
# In contrast, reduction occurs during discharge in the positive
# half-cell of a VRFB, so `oxidation_on_discharge=False` would
# be used for the VO²⁺/VO₂⁺ redox couple.
# We retain the default anodic and cathodic transfer
# coefficients, $\alpha_a = \alpha_c = 0.5$:

couple = RedoxCouple(
    reduced="V2",
    oxidized="V3",
    electrons=1,
    rate_constant=2.5e-7 * syu.m / syu.second,
    formal_potential=-0.36 * syu.volt,
    oxidation_on_discharge=True,
)

# We use
# {py:class}`RedoxHalfCell <sumfem.electrochemistry.RedoxHalfCell>`
# to assemble the coupled electrochemical model of {eq}`half-cell`.
# The supporting-electrolyte ions do not participate directly in
# the Faradaic reaction, but contribute to ionic current and
# enter the electroneutrality constraint.
# We prescribe the reservoir concentrations as Dirichlet boundary
# conditions at the electrolyte-reservoir boundary:

cell = RedoxHalfCell(domain, ions, reservoir, couple, electrode)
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
# We simulate galvanostatic charging and discharging, separated
# by a zero-current rest period. At the beginning of each stage,
# we use smaller time steps to resolve rapid transient changes,
# followed by larger time steps as the response is expected
# to become slower.
# For each stage, we specify the operating mode, the magnitude
# of the applied current density in A/m², and a sequence of
# pairs defining the number of time steps and their size in
# seconds. The applied current density is negative during charge,
# zero during rest, and positive during discharge.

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
# We check the dimensional consistency of the governing equations
# before introducing a time-stepping scheme, see {ref}`units-checking`.
# For the dimensional analysis, we use the total duration of the
# charging, rest and discharging schedule as the reference time.
# We use the Buckingham Pi theorem to construct dimensionless
# groups from the quantities appearing in the governing equations.
# We select the electrode width, the reference concentration of V²⁺,
# the reference solid-phase potential, Faraday's constant,
# the temperature and the molecular diffusivity of V²⁺ as
# the repeating quantities.
#
# Using these quantities,
# {py:func}`pi_groups <sumfem.symbolic.pi_groups>`
# constructs a dimensionless group for each remaining quantity
# in the system:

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
    """Return the value of the unique dimensionless group
    whose expression contains the specified name."""
    (value,) = [g.value for g in groups if name in str(g.expression)]
    return value


# -

# Most groups are either ratios of quantities with the same
# dimensions, such as diffusivities and concentrations, or
# inherently dimensionless parameters, such as porosity and
# transfer coefficients. Four combinations of these groups
# help characterize the electrochemical and transport
# processes in the porous electrode:
#
# - The group of the reference time is the [mass Fourier
#   number](https://dimless.org/docs/numbers/mass-fourier/)
#   $Dt/W^2$, based on the molecular diffusivity of V²⁺ and
#   the total duration of the schedule. Its value is far below
#   unity, indicating that the characteristic diffusion distance
#   of V²⁺ is small compared with the electrode width. The total
#   species exchange with the electrolyte reservoir also depends
#   on electromigration.
# - The groups of the standard rate constant and the specific
#   interfacial surface area multiply to a characteristic
#   Damköhler number $a k_0 W^2 / D$ {footcite}`Fogler2020`,
#   comparing the characteristic rates of reaction and diffusion.
#   Its square root corresponds to the Thiele modulus
#   {footcite}`Thiele1939` for a first-order reaction-diffusion
#   model. Both are far above unity, indicating the potential
#   importance of diffusion limitations. The actual reaction
#   distribution also depends on the local concentrations
#   and electric potentials through the Butler-Volmer kinetics.
# - The group of the applied current density compares it with
#   the characteristic diffusion-limited current density,
#   $FDc/W$ {footcite}`NewmanBalsara2021`, based on the
#   reference concentration of V²⁺. A value above unity
#   indicates that diffusion across the full electrode width
#   may be insufficient to sustain the applied current density.
#   The transient reaction can also consume reactants stored
#   within the electrode, while electromigration contributes
#   to species transport. Since the applied current density
#   has no default value, the dimensional analysis uses a
#   unit current density, and we scale the resulting group
#   using the applied current density of the schedule.
# - The groups of the intrinsic electronic conductivity and
#   the gas constant multiply to $\sigma RT/(F^2Dc)$.
#   This compares the intrinsic electronic conductivity with
#   a characteristic ionic conductivity scale based on the
#   diffusivity and reference concentration of V²⁺.
#   The actual effective ionic conductivity accounts for
#   the charge numbers, effective diffusivities and
#   concentrations of all ionic species.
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
print(
    f"Applied-to-characteristic diffusion-limited current density ratio: "
    f"{current_ratio:.3g}"
)
print(
    f"Intrinsic electronic-to-characteristic ionic conductivity ratio: "
    f"{conductivity_ratio:.3g}"
)
assert fourier < 1e-2 and damkohler > 1e2 and current_ratio > 1
# -

# We use
# {py:class}`Simulation <sumfem.solvers.Simulation>`
# with the backward Euler scheme to advance the solution in time.
# sumfem checks the dimensional consistency of the equations
# and solves the scaled system at each time step,
# see {ref}`units-scaling`.
# Since the time-step size varies throughout the schedule,
# we use the largest time-step size as a fixed reference time
# for scaling the equations, see {doc}`../cooling_plate`.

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
# For each stage of the operating schedule, we set the applied
# current density and advance the solution using the prescribed
# sequence of time-step sizes. After each time step, a callback
# records the simulation time, the operating mode, the electrode
# potential difference, and the state of charge of the electrolyte
# within the porous electrode.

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

# During charging, V³⁺ is reduced to V²⁺, increasing the state
# of charge. During discharging, the reverse reaction occurs.
# During rest, the applied current density is zero, but species
# redistribution within the electrode and exchange with the
# electrolyte reservoir can continue. Local Faradaic reactions
# may also occur, although the net Faradaic current is zero.
# The electrode potential difference is lower during charging
# than during discharging, reflecting the effects of activation
# overpotential, ohmic losses and changes in species concentrations.
# We check that the sulfate concentration, determined from
# electroneutrality, is positive at the end of the simulation using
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

# The voltage and the state of charge through the schedule:

fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
for mode in ("charge", "rest", "discharge"):
    top.plot(times[modes == mode], 1e3 * voltage[modes == mode], ".", label=mode)
    bottom.plot(times[modes == mode], charge[modes == mode], ".", label=mode)
top.set_ylabel("Voltage (mV)")
bottom.set_ylabel("State of charge")
bottom.set_xlabel("Time (s)")
top.legend()
plt.show()

# ## References
#
# ```{footbibliography}
# ```
