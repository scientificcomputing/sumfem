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
#   fibres
# - Discretize the concentrations with piecewise constants, the upwind finite
#   volume scheme, which keeps fronts free of oscillations
# - Name the dimensionless numbers of the flow from the expressions of the
#   model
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
# permeability follows from the porosity and the fibre diameter by the
# Kozeny-Carman relation, see
# {py:func}`kozeny_carman <sumfem.models.kozeny_carman>`.
#
# The half-cell is that of {eq}`half-cell` in {doc}`vanadium_half_cell_1d`,
# with three changes. The Nernst-Planck fluxes carry the ions with
# $\mathbf{u}$. The flow brings the concentrations of the reservoir in at the
# inlet instead of the membrane, the ions leave with the flow at the outlet, and
# the membrane passes the current of the cell as protons. The reaction takes
# the concentrations at the surface of the fibres, which mass transfer from
# the pores, at the rate $k_m (c - c_s)$, ties to the concentrations $c$ of
# the pores, with a mass-transfer coefficient $k_m$ from the correlation of
# {footcite}`Krishnamurthy2011`, see
# {py:class}`~sumfem.electrochemistry.MassTransferButlerVolmer`. These are the
# boundary conditions and kinetics of {footcite}`Aghabarari2026` (Sections II B 4
# and II C).
# The flow is steady and does not depend on the electrochemistry, so it is
# solved once, first.
#
# We import the relevant packages:

# + tags=["hide-input"]
from pathlib import Path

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
# The cell is a rectangle of triangles, as the piecewise constant
# concentrations below need simplices, with its sides marked. They are
# located with a tolerance relative to the height, see
# {ref}`units-length-scale`:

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

# The porous electrode is the carbon felt of {doc}`vanadium_half_cell_1d`,
# whose fibres of several micrometres {footcite}`Barzegari2026` now matter: their
# diameter sets the permeability and the mass transfer. RFBniCS
# {footcite}`Aghabarari2026` uses a diameter far below that range, kept in a
# comment:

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
# The density and the viscosity of the electrolyte are parameters that the
# flow and the half-cell share, as are the inlet velocity and the outlet
# pressure. The inlet velocity is about that of the lowest flow rate of the
# experiments of {footcite}`MunozPerales2022`, whose electrode is as thick as
# this one. The flow depends on the gradient of the pressure alone, so the
# pressure is the gauge pressure, zero at the outlet: an offset as large as
# the atmospheric pressure would cost the small pressure drop its digits.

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

# The pressure drop $\mu v_{\text{in}} H / K$ of the uniform flow through the
# electrode is the scale of the pressure.
# {py:func}`value_at_defaults <sumfem.symbolic.value_at_defaults>` evaluates
# it, an expression of parameters, at their defaults:

# +
pressure_drop = symbolic.value_at_defaults(
    viscosity * inlet_velocity * height / electrode.permeability()
)
p = symbolic.Field("p", domain, ("Lagrange", 1), unit=syu.pascal, scale=pressure_drop)
# -

# {py:class}`Darcy <sumfem.models.Darcy>` is the flow of {eq}`darcy`, and a
# {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>` its inflow. Its system
# is checked for units and solved in dimensionless form, see
# {ref}`units-scaling`:

darcy = Darcy("darcy", p, electrode.permeability(), viscosity)
flow = darcy + BoundaryFlux("inflow", p, inlet_velocity, ("Inlet",))
flow_system = symbolic.build_system(flow, check_units=True, factorize_equations=True)
outlet = symbolic.DirichletBC(p, "Outlet", outlet_pressure)

# ## The half-cell
#
# The ions and the reservoir are those of {doc}`vanadium_half_cell_1d`, with
# sulfate from electroneutrality:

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

# The half-cell is the negative one of {doc}`vanadium_half_cell_1d`, with its
# couple. The superficial velocity of the flow carries the ions and drives the mass
# transfer to the fibres, which a velocity switches on. The flow carries the
# ions out at the `outlet`, and the membrane passes the current as protons with
# `proton_flux`.
#
# The concentrations are piecewise constants, see
# {ref}`vanadium-2d-piecewise-constants` for why. A
# {py:class}`~sumfem.electrochemistry.FiniteVolumeHalfCell` transports each ion
# by the upwind finite volume scheme of
# {py:class}`~sumfem.electrochemistry.FiniteVolumeNernstPlanck`. The flow brings
# the reservoir's concentrations in at the `inlet`, through integrals over the
# inlet facets:

# +
couple = RedoxCouple(
    reduced="V2",
    oxidized="V3",
    rate_constant=2.5e-7 * syu.m / syu.second,
    formal_potential=-0.36 * syu.volt,
    oxidation_on_discharge=True,
)
cell = FiniteVolumeHalfCell(
    domain,
    ions,
    reservoir,
    couple,
    electrode,
    velocity=darcy.superficial_velocity,
    outlet=("Outlet",),
    inlet=("Inlet",),
    proton_flux=True,
    density=density,
    viscosity=viscosity,
)
# -

# The flow and the half-cell are discretized together, so they share their
# parameters, with the quadrature degree of the nonlinear kinetics bounded as
# in {doc}`vanadium_half_cell_1d`. A {py:class}`Solver <sumfem.solvers.Solver>`
# solves the flow:

disc = discrete.discretize(
    [flow_system, outlet, cell.model],
    discrete.DomainMaps({domain: marked}),
    max_quadrature_degree=4,
)
solvers.Solver(disc[flow_system], [outlet]).solve()

# With a uniform permeability, the flow is uniform, and the pressure falls
# linearly from the inlet to the outlet by $\mu v_{\text{in}} H / K$. Linear
# elements hold it exactly, so the pressure drop and the outflow, the flux of
# the superficial velocity through the outlet, match it to round-off:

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
# The flow past the fibres has the [Reynolds
# number](https://dimless.org/docs/numbers/reynolds/) $\rho |\mathbf{u}| d /
# \mu$ of the fibre diameter $d$, which the kinetics compute, and sets the
# [Sherwood number](https://dimless.org/docs/numbers/sherwood/) $k_m d / D$
# of the mass transfer by the correlation of
# {py:class}`~sumfem.electrochemistry.MassTransferButlerVolmer`.
# Along the electrode, the [mass Péclet
# number](https://dimless.org/docs/numbers/mass-peclet/) $v_{\text{in}} H / D$
# of V²⁺ compares the transport by the flow with diffusion. Their means over
# the electrode:

# +
reaction = cell.reaction
reynolds = disc.assemble_scalar(reaction.reynolds_number() * domain.dx()) / area
d_V2 = float(disc.value(cell.electrolyte.diffusivity("V2")))
d_fibre = float(disc.value(electrode.fiber_diameter))
(k_V2, _) = reaction.mass_transfer_coefficients()
sherwood = disc.assemble_scalar(k_V2 * domain.dx()) / area * d_fibre / d_V2
peclet = v_in * height / d_V2
print(f"Reynolds number of the fibres: {reynolds:.3g}")
print(f"Sherwood number of V2+: {sherwood:.3g}")
print(f"Mass Peclet number of V2+ along the electrode: {peclet:.3g}")
assert reynolds < 1 and peclet > 1
# -

# The flow is creeping, so Darcy's law holds, yet it carries the ions along
# the electrode faster than they diffuse.
#
# (vanadium-2d-piecewise-constants)=
# ## Piecewise constants keep the concentrations within their bounds
#
# Continuous concentrations overshoot and undershoot at a front that the mesh
# does not resolve. Such a front forms where electrolyte of one state of
# charge meets another, e.g. where the reservoir's electrolyte flows into a
# charged electrode. Two numbers tell whether a cell resolves a front of V²⁺.
# The first is the mesh Péclet number of a cell $K$ of diameter $h_K$:
#
# $$
# \begin{aligned}
#   \mathrm{Pe}_K &= \frac{|\mathbf{u}| h_K}{2 D}.
# \end{aligned}
# $$ (mesh-peclet)
#
# - The mesh Péclet number compares the transport by the flow across a cell
#   with diffusion. For steady advection and diffusion in one dimension,
#   continuous linear elements are free of oscillations only where
#   $\mathrm{Pe}_K \le 1$ {footcite}`BrooksHughes1982`.
# - The diffusion length $\sqrt{D \Delta t}$ of a time step $\Delta t$
#   compares with the size of a cell. Where it is much shorter, a step leaves
#   a front as a jump across one cell.
#
# We evaluate the largest mesh Péclet number of the cells, and the diffusion
# length of the steps of the test below over the height of a cell:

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
flush_step = 10.0
diffusion_length = np.sqrt(d_V2 * flush_step) / (height / cells[1])
print(f"Largest mesh Peclet number of V2+: {largest_peclet:.3g}")
print(f"Diffusion length of a step over the cell height: {diffusion_length:.3g}")
assert largest_peclet < 1 and diffusion_length < 0.5
# -

# The mesh Péclet number stays below one, so the flow alone does not steepen
# a front beyond what a cell can represent. In one step, however, diffusion
# spreads a front over only a fraction of a cell. After a step, the front is
# therefore still a jump across one cell. We test both discretizations at
# such a front. The helper `flush` starts a half-cell at a lower state of
# charge than the reservoir, and lets the reservoir's electrolyte flow in at
# rest. After each step, it records the extremes of the V²⁺ concentration and
# gathers its values for an animation:


# +
def flush(
    cls: type[HalfCell],
    state_of_charge: float,
    steps: int,
    dt: float,
    **options,
) -> tuple[float, float, list[tuple[float, pyvista.UnstructuredGrid | None]]]:
    """Let the reservoir's electrolyte flow into a half-cell at rest.

    Args:
        cls: The class of the half-cell.
        state_of_charge: The uniform state of charge at the start.
        steps: The number of time steps.
        dt: The time step, in seconds.
        options: More arguments of the half-cell.

    Returns:
        The smallest and the largest V2+ concentration over the steps, in
        mol/m^3, and the time and the grid of the V2+ concentration after
        each step, the grids on the first process only.
    """
    flushed = cls(
        domain,
        ions,
        reservoir,
        couple,
        electrode,
        velocity=darcy.superficial_velocity,
        outlet=("Outlet",),
        proton_flux=True,
        density=density,
        viscosity=viscosity,
        **options,
    )
    conditions = flushed.inlet_conditions("Inlet") if cls is RedoxHalfCell else []
    flushed_disc = discrete.discretize(
        [flow_system, outlet, flushed.model, *conditions],
        discrete.DomainMaps({domain: marked}),
        max_quadrature_degree=4,
    )
    solvers.Solver(flushed_disc[flow_system], [outlet]).solve()
    flushed.initialize(flushed_disc)
    vanadium = sum(flushed.reservoir_concentration(ion) for ion in ("V2", "V3"))
    c = {
        ion: flushed_disc.function(flushed.concentrations[ion]) for ion in ("V2", "V3")
    }
    c["V2"].x.array[:] = state_of_charge * vanadium
    c["V3"].x.array[:] = (1 - state_of_charge) * vanadium
    flushed_disc.set({flushed.current: 0.0})
    simulation = solvers.Simulation(
        flushed_disc,
        flushed.model,
        conditions,
        clock=symbolic.Clock(domain, dt=dt),
        scheme=solvers.BDF(1),
        petsc_options={"snes_linesearch_type": "bt", "snes_max_it": 100},
        factorize_equations=True,
        time_scale=dt,
    )
    ranges: list[tuple[float, float]] = []
    frames: list[tuple[float, pyvista.UnstructuredGrid | None]] = []

    def record(t: float, step: int) -> None:
        """Record the extremes and the grid of V2+ after a step.

        Args:
            t: The time after the step, in seconds.
            step: The number of the step.
        """
        ranges.append(function_range(c["V2"]))
        frames.append((t, gather_grid(c["V2"], name="c_V2")))

    simulation.run(num_steps=steps, callback=record)
    lows, highs = zip(*ranges, strict=True)
    return min(lows), max(highs), frames


# -

# The V²⁺ concentration must stay between its value at the start and the
# reservoir's. We flush both half-cells, and measure how far each leaves these
# bounds, relative to the jump between them:

# +
flush_charge = 0.25
upper = cell.reservoir_concentration("V2")
lower = flush_charge * (upper + cell.reservoir_concentration("V3"))
flush_frames = {}
excursion = {}
for label, cls in (
    ("continuous", RedoxHalfCell),
    ("piecewise constant", FiniteVolumeHalfCell),
):
    options = {} if cls is RedoxHalfCell else {"inlet": ("Inlet",)}
    low, high, flush_frames[label] = flush(
        cls, flush_charge, steps=12, dt=flush_step, **options
    )
    excursion[label] = max(lower - low, high - upper) / (upper - lower)
    print(f"Largest excursion of {label} V2+, over the jump: {excursion[label]:.3g}")
assert excursion["continuous"] > 0.1 and excursion["piecewise constant"] < 0.01
# -

# The continuous concentrations undershoot by a large part of the jump, the
# piecewise constants by a small fraction of it. We animate the V²⁺
# concentration of both near the inlet, one frame per step. The concentration
# barely varies across the width of the electrode, so we raise each surface by
# its excess over the start, and view it from the side. A grey plane marks the
# start, so an undershoot dips below it:


# +
def create_relief(
    grid: pyvista.UnstructuredGrid,
    bounds: tuple[float, float],
    relief: float,
    region: float,
) -> pyvista.UnstructuredGrid:
    """Create a surface of V2+ near the inlet, raised by its excess over the start.

    Args:
        grid: The V2+ concentration, as point or cell data, in metres.
        bounds: The V2+ concentrations at the start and in the reservoir.
        relief: The height of the jump from the start to the reservoir, in
            millimetres.
        region: The distance from the inlet that the surface covers, in
            millimetres.

    Returns:
        The surface in millimetres, coloured by the concentration.
    """
    grid = grid.copy()
    grid.points[:] *= 1e3
    if "c_V2" in grid.cell_data:
        # Each cell keeps its constant value, rather than the mean of its
        # neighbours at shared points
        grid = grid.separate_cells().cell_data_to_point_data()
    grid = grid.clip(normal="y", origin=(0.0, region, 0.0))
    start, reservoir = bounds
    grid["height"] = relief * (grid["c_V2"] - start) / (reservoir - start)
    return grid.warp_by_scalar("height", normal=(0.0, 0.0, 1.0))


# -

# + tags=["hide-input"]
relief, region = 1.0, 1.0
if MPI.COMM_WORLD.rank == 0:
    plotter = pyvista.Plotter(shape=(1, 2), off_screen=True, window_size=[1000, 450])
    plotter.open_gif(Path("vanadium_half_cell_2d.gif"), fps=3)
    for step in range(len(flush_frames["continuous"])):
        plotter.clear()
        for column, (label, frames) in enumerate(flush_frames.items()):
            t, grid = frames[step]
            surface = create_relief(grid, (lower, upper), relief, region)
            x0, x1, y0, y1, _, _ = surface.bounds
            plotter.subplot(0, column)
            plotter.add_text(f"{label}, t = {t:.0f} s", font_size=10)
            plotter.add_mesh(
                surface,
                scalars="c_V2",
                clim=[lower, upper],
                show_scalar_bar=column == 1,
                scalar_bar_args={
                    "title": "V2+ (mol/m3)",
                    "vertical": True,
                    "position_x": 0.8,
                    "position_y": 0.1,
                },
            )
            start = pyvista.Plane(
                center=((x0 + x1) / 2, (y0 + y1) / 2, 0.0),
                direction=(0.0, 0.0, 1.0),
                i_size=x1 - x0,
                j_size=y1 - y0,
            )
            plotter.add_mesh(start, color="grey", opacity=0.6)
            # The same frame in both views, from below the start to the reservoir
            frame = pyvista.Box((x0, x1, y0, y1, -0.5 * relief, relief))
            plotter.add_mesh(frame.outline(), color="lightgrey")
            plotter.view_yz()
            plotter.camera.Elevation(20)
            plotter.camera.Azimuth(-20)
            plotter.enable_parallel_projection()
            plotter.reset_camera()
        plotter.write_frame()
    plotter.close()
# -

# <img src="./vanadium_half_cell_2d.gif" alt="V2+ during the flush" width="800px">
#
# A linear scheme of higher order cannot keep the concentrations within their
# bounds. Godunov's theorem {footcite}`Godunov1959` states why: a linear
# scheme for advection that creates no new extrema is at most first-order
# accurate. We therefore accept first order, and use the piecewise constant
# concentrations of {py:class}`~sumfem.electrochemistry.FiniteVolumeHalfCell`:
#
# - The upwind flux of the drift creates no new extrema.
# - Each ion is conserved in every cell.
# - The concentrations converge at first order.
#
# ## Charge, rest and discharge
#
# The schedule of {doc}`vanadium_half_cell_1d`, run by a
# {py:class}`Simulation <sumfem.solvers.Simulation>` in parts, one for each
# current and step size. The simulation's model is the half-cell alone: the
# flow does not depend on the electrochemistry and its inputs are fixed, so
# every step takes the pressure solved above as known, and the velocity from
# it, without solving the flow again. The initial state is at rest, and the
# reference time of the time derivatives is the largest step:

# +
schedule = (
    ("charge", 0.5, ((20, 0.1), (10, 1.0), (10, 10.0))),
    ("rest", 0.0, ((5, 0.1), (5, 1.0), (10, 10.0))),
    ("discharge", 0.5, ((20, 0.1), (10, 1.0), (10, 10.0))),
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
# the state of charge. At the end of the charge, the local state of charge,
# the share of V²⁺ in the vanadium at each point, is kept for a plot:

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

# Charging raises the state of charge and discharging lowers it. The flow
# now renews the electrolyte, so at rest it carries the charged electrolyte
# out and brings the reservoir's in: the state of charge falls back towards
# that of the reservoir. Sulfate, which follows from electroneutrality, stays
# positive, see
# {py:meth}`minimum_balanced_concentration
# <sumfem.electrochemistry.HalfCell.minimum_balanced_concentration>`:

# +
steps = {mode: np.diff(charge[modes == mode]) for mode in ("charge", "discharge")}
rest = charge[modes == "rest"]
print(f"State of charge after charge: {charge[modes == 'charge'][-1]:.6f}")
print(f"State of charge after rest: {rest[-1]:.6f}")
print(f"State of charge at the end: {charge[-1]:.6f}")
assert np.all(steps["charge"] > 0) and np.all(steps["discharge"] < 0)
assert np.all(np.diff(rest) < 0)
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

# The local state of charge at the end of the charge, one value in each cell,
# gathered from all processes with
# {py:func}`gather_grid <sumfem.plotting.gather_grid>`. The
# electrode is drawn in millimetres, widened to show its width:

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
