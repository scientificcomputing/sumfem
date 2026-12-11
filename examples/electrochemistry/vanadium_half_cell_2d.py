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

# # A vanadium half-cell in two dimensions, with flow
#
# This demo extends {doc}`vanadium_half_cell_1d` with the flow of the
# electrolyte through the porous electrode, as the 2D example of
# [RFBniCS](https://github.com/Ah-Aghabarari/RFBniCS) {footcite}`Aghabarari2026`.
# It shows how to:
#
# - Solve Darcy flow through the electrode with
#   {py:class}`Darcy <sumfem.models.Darcy>`, and check it against its exact
#   solution
# - Couple the half-cell to the flow, which carries the ions in at the inlet
#   and out at the outlet, and limits the kinetics by mass transfer to the
#   fibers
# - Discretize the concentrations with piecewise constants, the upwind finite
#   volume scheme, which keeps them within their bounds
# - Compute the dimensionless numbers of the flow from the expressions of
#   the model
# - Compare continuous and piecewise constant concentrations near the end of
#   a charge
# - Run the half-cell through a charging and discharging schedule, and plot
#   its local state of charge
#
# ## The model
#
# The electrode spans the width $W$ from the current collector at $x = 0$ to
# the membrane at $x = W$, and the height $H$ from the inlet at $y = 0$ to
# the outlet at $y = H$. The electrolyte enters at the inlet with the
# superficial velocity $v_{\text{in}}$ and leaves at the outlet, held at the
# pressure $p_{\text{out}}$. In the pores, Darcy's law gives the
# superficial velocity $\mathbf{u}$ from the pressure $p$, with the
# permeability $K$ of the electrode and the viscosity $\mu$ of the
# electrolyte:
#
# $$
# \begin{aligned}
#   \mathbf{u} &= -\frac{K}{\mu} \nabla p, \\
#   \nabla \cdot \mathbf{u} &= 0, \\
#   -\mathbf{u} \cdot \mathbf{n} &= v_{\text{in}} \quad \text{at the inlet}, \\
#   p &= p_{\text{out}} \quad \text{at the outlet},
# \end{aligned}
# $$ (darcy)
#
# and no flow through the other sides. Darcy's law is the balance of the
# pressure gradient and the Darcy drag in the volume-averaged Navier-Stokes
# equations, whose inertia, viscous diffusion and Forchheimer drag are
# negligible in the electrode {footcite}`Aghabarari2026` (Section II B 5). The
# permeability follows from the porosity and the fiber diameter by the
# Kozeny-Carman relation, see
# {py:func}`kozeny_carman <sumfem.models.kozeny_carman>`.
#
# The half-cell is that of {eq}`half-cell` in {doc}`vanadium_half_cell_1d`,
# with three changes:
#
# - The Nernst-Planck fluxes carry the ions with $\mathbf{u}$. The flow
#   brings the concentrations of the reservoir in at the inlet, instead of
#   the membrane, and carries the ions out at the outlet.
# - The membrane passes the current of the cell as protons.
# - The reaction uses the concentrations $c_s$ at the surface of the fibers.
#   Mass transfer at the rate $k_m (c - c_s)$ ties them to the
#   concentrations $c$ in the pores, {eq}`mass-transfer-balance`. The
#   mass-transfer coefficient $k_m$ follows from the correlation of
#   {footcite}`Krishnamurthy2011`, {eq}`mass-transfer-correlation`, see
#   {py:class}`~sumfem.electrochemistry.FiberCorrelation`.
#
# These are the boundary conditions and kinetics of
# {footcite}`Aghabarari2026` (Sections II B 4 and II C). The flow is steady
# and does not depend on the electrochemistry, so we solve it once, first.
#
# We import the relevant packages:

# + tags=["hide-input"]
from mpi4py import MPI

import dolfinx.fem
import dolfinx.mesh
import matplotlib.pyplot as plt
import numpy as np
import pyvista
import sympy.physics.units as syu
import ufl

from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import (
    Electrolyte,
    FiberCorrelation,
    FiniteVolumeHalfCell,
    HalfCell,
    Ion,
    PorousElectrode,
    RedoxCouple,
    RedoxHalfCell,
)
from sumfem.models import BoundaryFlux, Darcy
from sumfem.plotting import gather_grid
from sumfem.post_processing import function_range

# -

# ## The electrode
#
# We mesh the half-cell as a rectangle of triangles, since the piecewise constant
# concentrations below need simplices. We mark its sides, located with a
# tolerance relative to the height, see {ref}`units-length-scale`:

# +
width, height, cells = 2.5e-3, 1e-2, (25, 100)
dtype = dolfinx.default_real_type
rectangle = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD,
    np.array([[0.0, 0.0], [width, height]]),
    list(cells),
    cell_type=dolfinx.mesh.CellType.triangle,
    dtype=dtype,
)
tolerance = 100 * float(np.finfo(dtype).eps) * height
marked = discrete.MeshData.from_locators(
    rectangle,
    {
        1: {
            "CurrentCollector": lambda x: np.isclose(x[0], 0.0, atol=tolerance),
            "Membrane": lambda x: np.isclose(x[0], width, atol=tolerance),
            "Inlet": lambda x: np.isclose(x[1], 0.0, atol=tolerance),
            "Outlet": lambda x: np.isclose(x[1], height, atol=tolerance),
        }
    },
    boundary=True,
)
domain = symbolic.Domain.from_mesh("cell", rectangle, length_scale=width)
# -

# The porous electrode is the carbon felt of {doc}`vanadium_half_cell_1d`.
# Its fibers, several micrometres thick {footcite}`Barzegari2026`, now
# matter: their diameter sets the permeability and the mass transfer.
# RFBniCS {footcite}`Aghabarari2026` uses a diameter far below that range,
# which we keep in a comment:

electrode = PorousElectrode(
    "electrode",
    domain,
    porosity=0.94,
    conductivity=3402.1 * syu.siemens / syu.m,
    specific_area=2.3e4 / syu.m,
    fiber_diameter=8.0 * syu.micrometer,  # RFBniCS: 0.5 micrometre
    kozeny_carman_constant=5.55,
    pore_length=100.0 * syu.micrometer,
)

# ## The flow
#
# The flow and the half-cell share the density and the viscosity of the
# electrolyte, the inlet velocity and the outlet pressure as parameters. The
# inlet velocity is about that of the lowest flow rate of the experiments of
# {footcite}`MunozPerales2022`, whose electrode is as thick as this one. The
# flow depends only on the gradient of the pressure, so we take the gauge
# pressure, zero at the outlet. An offset as large as the atmospheric
# pressure would cost the small pressure drop its digits.

# +
viscosity = symbolic.Parameter(
    "electrolyte.viscosity",
    domain,
    default=6.963e-3 * syu.pascal * syu.second,
    unit=syu.pascal * syu.second,
    doc="Dynamic viscosity of the electrolyte",
)
density = symbolic.Parameter(
    "electrolyte.density",
    domain,
    default=1399.8 * syu.kg / syu.m**3,
    unit=syu.kg / syu.m**3,
    doc="Density of the electrolyte",
)
inlet_velocity = symbolic.Parameter(
    "flow.inlet_velocity",
    domain,
    default=1e-3 * syu.m / syu.second,
    unit=syu.m / syu.second,
    doc="Superficial velocity at the inlet",
)
outlet_pressure = symbolic.Parameter(
    "flow.outlet_pressure",
    domain,
    default=0.0 * syu.pascal,
    unit=syu.pascal,
    doc="Gauge pressure at the outlet",
)
# -

# We scale the pressure by the pressure drop $\mu v_{\text{in}} H / K$ of the
# uniform flow through the electrode.
# {py:func}`value_at_defaults <sumfem.symbolic.value_at_defaults>` evaluates
# this expression of parameters at their defaults:

# +
pressure_drop = symbolic.value_at_defaults(
    viscosity * inlet_velocity * height / electrode.permeability()
)
p = symbolic.Field("p", domain, ("Lagrange", 1), unit=syu.pascal, scale=pressure_drop)
# -

# {py:class}`Darcy <sumfem.models.Darcy>` is the flow of {eq}`darcy`, and a
# {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>` gives its inflow. We
# check the system for units and solve it in dimensionless form, see
# {ref}`units-scaling`:

darcy = Darcy("darcy", p, electrode.permeability(), viscosity)
flow = darcy + BoundaryFlux("inflow", p, inlet_velocity, ("Inlet",))
flow_system = symbolic.build_system(flow, check_units=True, factorize_equations=True)
outlet = symbolic.DirichletBC(p, "Outlet", outlet_pressure)

# ## The half-cell
#
# The ions and the reservoir are those of {doc}`vanadium_half_cell_1d`, with
# sulfate from electroneutrality. The electrolyte takes the density and the
# viscosity of the flow, which the mass transfer to the fibers uses:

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
electrolyte = Electrolyte(
    "electrolyte", domain, ions, density=density, viscosity=viscosity
)
# -

# The half-cell is the negative one of {doc}`vanadium_half_cell_1d`, with its
# couple. Its `velocity` is the superficial velocity of the flow, which
# carries the ions and drives the `mass_transfer` to the fibers, a
# {py:class}`~sumfem.electrochemistry.FiberCorrelation`. The ions leave
# with the flow at the `outlet`, and the membrane passes the current as
# protons with `proton_flux`.
#
# The concentrations are piecewise constants, see
# {ref}`vanadium-2d-piecewise-constants` for why. A
# {py:class}`~sumfem.electrochemistry.FiniteVolumeHalfCell` transports each ion
# by the upwind finite volume scheme of
# {py:class}`~sumfem.electrochemistry.FiniteVolumeNernstPlanck`. The flow brings
# the reservoir's concentrations in at the `inlet`:

# +
couple = RedoxCouple(
    reduced="V2",
    oxidized="V3",
    rate_constant=2.5e-7 * syu.m / syu.second,
    formal_potential=-0.36 * syu.volt,
    oxidation_on_discharge=True,
)
mass_transfer = FiberCorrelation()
cell = FiniteVolumeHalfCell(
    domain,
    electrolyte,
    reservoir,
    couple,
    electrode,
    velocity=darcy.superficial_velocity,
    mass_transfer=mass_transfer,
    outlet=("Outlet",),
    inlet=("Inlet",),
    proton_flux=True,
)
# -

# We discretize the flow and the half-cell together, so that they share
# their parameters. The quadrature degree of the nonlinear kinetics is
# bounded as in {doc}`vanadium_half_cell_1d`. A
# {py:class}`Solver <sumfem.solvers.Solver>` solves the flow:

disc = discrete.discretize(
    [flow_system, outlet, cell.model],
    discrete.DomainMaps({domain: marked}),
    max_quadrature_degree=4,
)
solvers.Solver(disc[flow_system], [outlet]).solve()

# With a uniform permeability, the flow is uniform, and the pressure falls
# linearly from the inlet to the outlet by $\mu v_{\text{in}} H / K$. Linear
# elements hold this pressure exactly. The pressure drop and the outflow, the
# flux of the superficial velocity through the outlet, therefore match their
# exact values to round-off:

# +
n = ufl.FacetNormal(domain)
ds_inlet, ds_outlet = domain.ds("Inlet"), domain.ds("Outlet")
area = disc.assemble_scalar(1.0 * domain.dx())
v_in = float(disc.value(inlet_velocity))
drop = disc.assemble_scalar((p - outlet_pressure) * ds_inlet) / width
outflow = disc.assemble_scalar(ufl.dot(darcy.superficial_velocity, n) * ds_outlet)
print(f"Pressure drop: {drop:.6g} Pa, exact {pressure_drop:.6g} Pa")
print(f"Outflow over inflow: {outflow / (v_in * width):.12f}")
assert np.isclose(drop, pressure_drop, rtol=1e-8)
assert np.isclose(outflow, v_in * width, rtol=1e-8)
# -

# ## Dimensionless numbers of the flow
#
# The flow past the fibers has the [Reynolds
# number](https://dimless.org/docs/numbers/reynolds/) $\rho |\mathbf{u}| d /
# \mu$ of the fiber diameter $d$. This Reynolds number sets the [Sherwood
# number](https://dimless.org/docs/numbers/sherwood/)
# $k_m d / D$ of the mass transfer by the correlation
# {eq}`mass-transfer-correlation`. Along the
# electrode, the [mass Péclet
# number](https://dimless.org/docs/numbers/mass-peclet/) $v_{\text{in}} H / D$
# of V²⁺ compares the transport by the flow with diffusion. We print the
# means of the Reynolds and Sherwood numbers over the electrode, and the
# Péclet number:

# +
reaction = cell.reaction
reynolds_number = mass_transfer.reynolds_number(reaction)
reynolds = disc.assemble_scalar(reynolds_number * domain.dx()) / area
d_V2 = float(disc.value(cell.electrolyte.diffusivity("V2")))
d_fiber = float(disc.value(electrode.fiber_diameter))
(k_V2, _) = reaction.mass_transfer_coefficients()
sherwood = disc.assemble_scalar(k_V2 * domain.dx()) / area * d_fiber / d_V2
peclet = v_in * height / d_V2
print(f"Reynolds number of the fibers: {reynolds:.3g}")
print(f"Sherwood number of V2+: {sherwood:.3g}")
print(f"Mass Peclet number of V2+ along the electrode: {peclet:.3g}")
assert reynolds < 1 and peclet > 1
# -

# The flow is creeping, so Darcy's law holds, yet it carries the ions along
# the electrode faster than they diffuse.
#
# (vanadium-2d-piecewise-constants)=
# ## Continuous concentrations stay positive in a uniform flow
#
# Near the end of a charge, the electrolyte holds little V³⁺, and the
# reaction uses up much of it along the electrode. Continuous concentrations
# overshoot and undershoot where such a depletion is steeper than the mesh
# resolves. The mesh Péclet number of a cell $K$ of diameter $h_K$ compares
# the transport by the flow across the cell with diffusion:
#
# $$
# \begin{aligned}
#   \mathrm{Pe}_K &= \frac{|\mathbf{u}| h_K}{2 D}.
# \end{aligned}
# $$ (mesh-peclet)
#
# For steady advection and diffusion in one dimension, continuous linear
# elements are free of oscillations only where $\mathrm{Pe}_K \le 1$
# {footcite}`BrooksHughes1982`. We evaluate the largest mesh Péclet number of
# the cells:

# +
cell_space = dolfinx.fem.functionspace(rectangle, ("DG", 0))
mesh_peclet = dolfinx.fem.Function(cell_space)
speed = ufl.sqrt(ufl.dot(darcy.superficial_velocity, darcy.superficial_velocity))
mesh_peclet.interpolate(
    dolfinx.fem.Expression(
        disc[speed * ufl.CellDiameter(domain) / (2 * d_V2)],
        cell_space.element.interpolation_points,
    )
)
_, largest_peclet = function_range(mesh_peclet)
print(f"Largest mesh Peclet number of V2+: {largest_peclet:.3g}")
assert largest_peclet > 1
# -

# The mesh Péclet number far exceeds one, so we test whether continuous
# concentrations fail here. The helper `charge_near_end` starts a half-cell
# uniform at the state of a reservoir near full charge, which the inlet also
# brings. It charges the half-cell at the current density of the schedule
# below. The potentials start at rest, so the current rises over the first
# steps. After each step, the helper records the smallest V³⁺
# concentration:

# +
current_density = 60.0
end_of_charge = 0.95
vanadium = reservoir["V2"] + reservoir["V3"]
near_end = {
    **reservoir,
    "V2": end_of_charge * vanadium,
    "V3": (1 - end_of_charge) * vanadium,
}


def charge_near_end(
    cls: type[HalfCell], steps: int, dt: float, ramp: int, **options
) -> list[tuple[float, float]]:
    """Charge a half-cell from the uniform state of a reservoir near full charge.

    Args:
        cls: The class of the half-cell.
        steps: The number of time steps.
        dt: The time step, in seconds.
        ramp: The number of steps over which the current rises.
        options: More arguments of the half-cell.

    Returns:
        The time and the smallest V3+ concentration, in mol/m^3, after each
        step.
    """
    charged = cls(
        domain,
        electrolyte,
        near_end,
        couple,
        electrode,
        velocity=darcy.superficial_velocity,
        mass_transfer=mass_transfer,
        outlet=("Outlet",),
        proton_flux=True,
        **options,
    )
    conditions = charged.inlet_conditions("Inlet") if cls is RedoxHalfCell else []
    charged_disc = discrete.discretize(
        [flow_system, outlet, charged.model, *conditions],
        discrete.DomainMaps({domain: marked}),
        max_quadrature_degree=4,
    )
    solvers.Solver(charged_disc[flow_system], [outlet]).solve()
    charged.initialize(charged_disc)
    v3 = charged_disc.function(charged.concentrations["V3"])
    simulation = solvers.Simulation(
        charged_disc,
        charged.model,
        conditions,
        clock=symbolic.Clock(domain, dt=dt),
        scheme=solvers.BDF(1),
        petsc_options={"snes_linesearch_type": "bt", "snes_max_it": 100},
        factorize_equations=True,
        time_scale=dt,
    )
    smallest: list[tuple[float, float]] = []
    for step in range(steps):
        fraction = min(1.0, (step + 1) / ramp)
        charged_disc.set({charged.current: -fraction * current_density})
        simulation.run(
            num_steps=1,
            callback=lambda t, _: smallest.append((t, function_range(v3)[0])),
        )
    return smallest


# -

# We charge a continuous and a piecewise constant half-cell for longer than
# the flow takes to cross the electrode:

# +
crossing = float(disc.value(electrode.porosity)) * height / v_in
smallest = {
    "continuous": charge_near_end(RedoxHalfCell, steps=40, dt=0.5, ramp=10),
    "piecewise constant": charge_near_end(
        FiniteVolumeHalfCell, steps=40, dt=0.5, ramp=10, inlet=("Inlet",)
    ),
}
lowest = {label: min(c for _, c in values) for label, values in smallest.items()}
for label, value in lowest.items():
    print(f"Smallest V3+ of the {label} half-cell: {value:.4g} mol/m3")
difference = max(abs(a - b) for (_, a), (_, b) in zip(*smallest.values(), strict=True))
print(f"Largest difference of the smallest V3+: {difference:.3g} mol/m3")
assert smallest["continuous"][-1][0] > 2 * crossing
assert min(lowest.values()) > 0
assert difference < 0.01 * float(near_end["V3"] / concentration)
# -

# Both half-cells keep V³⁺ positive, and their smallest concentrations
# agree throughout the charge:

fig, ax = plt.subplots()
for label, values in smallest.items():
    times, lows = zip(*values, strict=True)
    ax.plot(times, lows, label=label)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Smallest V3+ (mol/m3)")
ax.legend()
plt.show()

# The flow through this electrode is uniform, so the depletion spreads
# smoothly along it, and the mesh resolves it. In the flow-through electrode
# of {doc}`vanadium_half_cell_3d`, the flow from a channel enters the
# electrode beside electrolyte that barely moves. There, continuous
# concentrations become negative, so we use piecewise constants in both
# demos.
#
# No linear scheme of higher order keeps the concentrations within their
# bounds. Godunov's theorem {footcite}`Godunov1959` states that a linear
# scheme for advection that creates no new extrema is at most first-order
# accurate. We therefore accept first order, and use the piecewise constant
# concentrations of
# {py:class}`~sumfem.electrochemistry.FiniteVolumeHalfCell`:
#
# - The upwind flux of the drift creates no new extrema.
# - Each ion is conserved in every cell.
# - The concentrations converge at first order.
#
# ## Charge, rest and discharge
#
# The half-cell follows the schedule of {doc}`vanadium_half_cell_1d`. A
# {py:class}`Simulation <sumfem.solvers.Simulation>` runs it in parts, one
# for each current and step size. Since we solved the flow once, the
# simulation's model is the half-cell alone, and every step takes the
# velocity from the pressure solved above. The half-cell starts at rest, and the
# reference time of the time derivatives is the largest step:

# +
schedule = (
    ("charge", current_density, ((20, 0.1), (10, 1.0), (10, 10.0))),
    ("rest", 0.0, ((5, 0.1), (5, 1.0), (10, 10.0))),
    ("discharge", current_density, ((20, 0.1), (10, 1.0), (10, 10.0))),
)
sign = {"charge": -1.0, "rest": 0.0, "discharge": 1.0}
largest_step = max(dt for *_, steps in schedule for _, dt in steps)
cell.initialize(disc)
clock = symbolic.Clock(domain, dt=schedule[0][2][0][1])
simulation = solvers.Simulation(
    disc,
    cell.model,
    [],
    clock=clock,
    scheme=solvers.BDF(1),
    petsc_options={"snes_linesearch_type": "bt", "snes_max_it": 100},
    check_units=True,
    factorize_equations=True,
    time_scale=largest_step,
)
# -

# After every step, a callback records the time, the mode, the voltage and
# the state of charge. At the end of the charge, we keep the local state of
# charge, the share of V²⁺ in the vanadium at each point, for a plot:

# +
local = cell.local_state_of_charge()
space = disc.function_space(cell.concentrations["V2"])
charged = dolfinx.fem.Function(space, name="soc")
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
    if mode == "charge":
        charged.interpolate(
            dolfinx.fem.Expression(disc[local], space.element.interpolation_points)
        )
times = np.array([r[0] for r in records])
modes = np.array([r[1] for r in records])
voltage = np.array([r[2] for r in records])
charge = np.array([r[3] for r in records])
# -

# Charging raises the state of charge until the flow carries the charged
# electrolyte out as fast as the current charges it. Discharging lowers the
# state of charge in the same way. At rest, the flow brings the reservoir's
# electrolyte back in, and the state of charge returns to that of the
# reservoir. The voltage is lower on charge than on discharge. Sulfate, which
# follows from electroneutrality, stays positive, see
# {py:meth}`minimum_balanced_concentration
# <sumfem.electrochemistry.HalfCell.minimum_balanced_concentration>`:

# +
reservoir_charge = float(reservoir["V2"] / vanadium)
ends = {mode: charge[modes == mode][-1] for mode in ("charge", "rest", "discharge")}
for mode, value in ends.items():
    print(f"State of charge after {mode}: {value:.6f}")
assert ends["charge"] > reservoir_charge > ends["discharge"]
assert np.isclose(ends["rest"], reservoir_charge, rtol=1e-6)
assert voltage[modes == "charge"].mean() < voltage[modes == "discharge"].mean()
assert np.isfinite(voltage).all()
assert cell.minimum_balanced_concentration(disc) > 0
# -

# We plot the voltage and the state of charge through the schedule:

fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
for mode in ("charge", "rest", "discharge"):
    top.plot(times[modes == mode], 1e3 * voltage[modes == mode], ".", label=mode)
    bottom.plot(times[modes == mode], charge[modes == mode], ".", label=mode)
top.set_ylabel("Voltage (mV)")
bottom.set_ylabel("State of charge")
bottom.set_xlabel("Time (s)")
top.legend()
plt.show()

# We plot the local state of charge at the end of the charge, one value in
# each cell, gathered from all processes with
# {py:func}`gather_grid <sumfem.plotting.gather_grid>`. We draw the electrode
# in millimetres, widened to show its width:

grid = gather_grid(charged)
if MPI.COMM_WORLD.rank == 0:
    grid.points[:, 0] *= 4e3
    grid.points[:, 1] *= 1e3
    plotter = pyvista.Plotter(window_size=[480, 640])
    plotter.add_mesh(grid, scalars="soc", scalar_bar_args={"title": "SOC"})
    plotter.view_xy()
    plotter.show()

# ## References
#
# ```{footbibliography}
# ```
