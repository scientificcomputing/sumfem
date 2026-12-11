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

# # A vanadium half-cell in three dimensions, with flow channels
#
# This demo runs the half-cell of {doc}`vanadium_half_cell_2d` in a
# flow-through electrode with two channels, as the 3D example of
# [RFBniCS](https://github.com/Ah-Aghabarari/RFBniCS) {footcite}`Aghabarari2026`.
# It shows how to:
#
# - Build a mesh with physical groups in [Gmsh](https://gmsh.info), in
#   memory, and mark it with them
# - Solve the flow of the electrolyte through the electrode and along the
#   channels, Brinkman-Forchheimer in the electrode and Navier-Stokes in the
#   channels, from a creeping-flow start
# - Couple the half-cell to the flow in the electrode and the channels, with
#   the current of the cell balanced between the membrane and the smaller
#   current collector
# - Discretize the concentrations with piecewise constants, which stay
#   positive near the end of a charge, unlike continuous ones
# - Correct the transport for the discrete flow, which is not divergence
#   free in each cell
# - Reuse the LU factorization of the Jacobian over Newton iterations and
#   time steps
#
# ## The model
#
# The electrode is a thin plate. Two channels lie against its front: the
# electrolyte enters through the inlet channel, crosses the electrode along
# its height and leaves through the outlet channel. The front of the
# electrode that the channels leave free is the current collector, and its
# back the membrane. In the electrode, of porosity $\varepsilon$, the
# superficial velocity $\mathbf{u}$ and the pressure $p$ follow
# Brinkman-Forchheimer flow, with the Darcy drag of the permeability $K$
# and the inertial drag of the Forchheimer coefficient $\beta$:
#
# $$
# \begin{aligned}
#   \frac{\rho}{\varepsilon^2} (\mathbf{u} \cdot \nabla) \mathbf{u}
#   - \nabla \cdot \left( \frac{2 \mu}{\varepsilon}
#   \boldsymbol{\epsilon}(\mathbf{u}) \right) + \nabla p
#   + \frac{\mu}{K} \mathbf{u} + \rho \beta |\mathbf{u}| \mathbf{u}
#   &= 0, \\
#   \nabla \cdot \mathbf{u} &= 0,
# \end{aligned}
# $$ (brinkman-forchheimer)
#
# with the symmetric gradient $\boldsymbol{\epsilon}$, see
# {py:class}`BrinkmanForchheimer <sumfem.models.BrinkmanForchheimer>`. In
# the channels, $\varepsilon = 1$ and the drag vanishes: the flow is
# Navier-Stokes flow. The velocity is given at the inlet and vanishes on the
# walls, the current collector and the membrane. The outlet is free of
# stress. The Forchheimer coefficient is Ergun's, an estimate for fibers,
# see {py:func}`ergun_coefficient <sumfem.models.ergun_coefficient>`.
#
# The half-cell is that of {doc}`vanadium_half_cell_2d`, with the
# electrolyte also in the channels, where it is stored and transported
# without porosity and without reaction.
#
# We import the relevant packages:

# + tags=["hide-input"]
from mpi4py import MPI

import dolfinx.fem
import dolfinx.io.gmsh
import dolfinx.mesh
import gmsh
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
from sumfem.models import Brinkman, BrinkmanForchheimer, GradDiv, NavierStokes, Stokes
from sumfem.plotting import gather_grid
from sumfem.post_processing import function_range

# -

# ## The mesh
#
# The geometry is the flow-through flow field of RfbFoam
# {footcite}`Barzegari2026`, as RFBniCS {footcite}`Aghabarari2026` (Table III)
# builds it: a plate electrode, and two channels with rounded ends that open
# at its front. We build it in millimetres. A channel is a box with a
# cylinder at each end:


# +
def rounded_channel(
    x_start: float, x_depth: float, y_center: float, z_start: float, z_end: float
) -> int:
    """A channel of unit width along z with rounded ends, open along x."""
    radius = 0.5
    box = gmsh.model.occ.addBox(
        x_start, y_center - radius, z_start, x_depth, 2 * radius, z_end - z_start
    )
    caps = [
        gmsh.model.occ.addCylinder(x_start, y_center, z, x_depth, 0.0, 0.0, radius)
        for z in (z_start, z_end)
    ]
    fused, _ = gmsh.model.occ.fuse([(3, box)], [(3, cap) for cap in caps])
    return fused[0][1]


# -

# We fragment the electrode and the channels into one conforming mesh, with
# the electrode and each channel a physical group of cells. We mark each
# boundary surface by its position:
#
# - The open ends of the channels are the inlet and the outlet.
# - The front of the electrode that the channels leave free is the current
#   collector.
# - The back of the electrode is the membrane.
# - All other surfaces are walls.


# +
def flow_through_electrode(sizes: tuple[float, float]) -> None:
    """The Gmsh model of the half-cell, meshed with cells of the given sizes."""
    height, width, thickness, depth = 15.0, 17.0, 0.42, 1.0
    z_start, z_end, y_inlet, y_outlet = 1.5, 13.5, 1.0, 16.0
    electrode = gmsh.model.occ.addBox(depth, 0.0, 0.0, thickness, width, height)
    channels = [
        rounded_channel(0.0, depth, y, z_start, z_end) for y in (y_inlet, y_outlet)
    ]
    gmsh.model.occ.synchronize()
    _, fragments = gmsh.model.occ.fragment([(3, electrode)], [(3, c) for c in channels])
    gmsh.model.occ.synchronize()
    for name, entities in zip(
        ("Electrode", "InletChannel", "OutletChannel"), fragments, strict=True
    ):
        tags = [tag for dim, tag in entities if dim == 3]
        gmsh.model.addPhysicalGroup(3, tags, name=name)
    surfaces: dict[str, list[int]] = {
        "Inlet": [],
        "Outlet": [],
        "CurrentCollector": [],
        "Membrane": [],
        "Walls": [],
    }
    tol = 1e-4
    for dim, tag in gmsh.model.getEntities(2):
        cells, _ = gmsh.model.getAdjacencies(dim, tag)
        if len(cells) == 2:
            # An interface between the electrode and a channel
            continue
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
        if np.isclose(xmin, 0.0, atol=tol) and np.isclose(xmax, 0.0, atol=tol):
            y = 0.5 * (ymin + ymax)
            near_inlet = abs(y - y_inlet) < abs(y - y_outlet)
            surfaces["Inlet" if near_inlet else "Outlet"].append(tag)
        elif np.isclose(xmin, depth, atol=tol) and np.isclose(xmax, depth, atol=tol):
            surfaces["CurrentCollector"].append(tag)
        elif np.isclose(xmin, depth + thickness, atol=tol) and np.isclose(
            xmax, depth + thickness, atol=tol
        ):
            surfaces["Membrane"].append(tag)
        else:
            surfaces["Walls"].append(tag)
    for name, tags in surfaces.items():
        gmsh.model.addPhysicalGroup(2, tags, name=name)
    gmsh.option.setNumber("Mesh.MeshSizeMin", sizes[0])
    gmsh.option.setNumber("Mesh.MeshSizeMax", sizes[1])
    gmsh.model.mesh.generate(3)


# -

# The first process builds the model, and
# {py:func}`model_to_mesh <dolfinx.io.gmsh.model_to_mesh>` distributes it
# without a file. The piecewise constant concentrations couple the cells
# across their facets, so each process also holds the cells across the
# facets of its own as ghosts. To keep the demo short, the mesh is coarse,
# with a few cells across the electrode. RFBniCS meshes far finer. Gmsh
# scales coordinates only when it writes a file, so we scale them from
# millimetres to metres here.
# {py:meth}`MeshData.from_gmsh <sumfem.discrete.MeshData.from_gmsh>` names
# the markers after the physical groups:

# +
mesh_sizes_mm = (0.2, 0.5)
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
if MPI.COMM_WORLD.rank == 0:
    flow_through_electrode(sizes=mesh_sizes_mm)
data = dolfinx.io.gmsh.model_to_mesh(
    gmsh.model,
    MPI.COMM_WORLD,
    0,
    gdim=3,
    ghost_mode=dolfinx.mesh.GhostMode.shared_facet,
)
gmsh.finalize()
data.mesh.geometry.x[:] *= 1e-3
mesh_sizes = tuple(1e-3 * size for size in mesh_sizes_mm)
marked = discrete.MeshData.from_gmsh(data)
thickness = 0.42e-3
domain = symbolic.Domain.from_mesh("cell", data.mesh, length_scale=thickness)
num_cells = data.mesh.topology.index_map(3).size_global
print(f"Cells: {num_cells}")
# -

# ## The electrode and the electrolyte
#
# The electrode of {doc}`vanadium_half_cell_2d` fills the cells marked
# `Electrode`, and the channels fill the others. The flow and the half-cell
# share the density and the viscosity of the electrolyte. The inlet velocity
# is that of the faster flow rate of the RfbFoam runs
# {footcite}`Barzegari2026`:

# +
electrode = PorousElectrode(
    "electrode",
    domain,
    markers=("Electrode",),
    porosity=0.94,
    conductivity=3402.1 * syu.siemens / syu.m,
    specific_area=2.3e4 / syu.m,
    fiber_diameter=8.0 * syu.micrometer,  # RFBniCS: 0.5 micrometre
    kozeny_carman_constant=5.55,
    pore_length=100.0 * syu.micrometer,
)
channels = ("InletChannel", "OutletChannel")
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
    default=0.0137852 * syu.m / syu.second,
    unit=syu.m / syu.second,
    doc="Velocity at the inlet",
)
# -

# ## The flow
#
# The velocity uses quadratic and the pressure linear elements, the
# Taylor-Hood pair. The inlet velocity scales the velocity. As in
# {doc}`vanadium_half_cell_2d`, the pressure drop of Darcy flow across the
# height of the electrode scales the pressure:

# +
height = 15e-3
pressure_scale = symbolic.value_at_defaults(
    viscosity * inlet_velocity * height / electrode.permeability()
)
u = symbolic.Field(
    "u",
    domain,
    ("Lagrange", 2, (3,)),
    unit=syu.m / syu.second,
    scale=symbolic.value_at_defaults(inlet_velocity),
)
p = symbolic.Field("p", domain, ("Lagrange", 1), unit=syu.pascal, scale=pressure_scale)
# -

# The flow of {eq}`brinkman-forchheimer` is the sum of
# {py:class}`BrinkmanForchheimer <sumfem.models.BrinkmanForchheimer>` in the
# electrode and {py:class}`NavierStokes <sumfem.models.NavierStokes>` in the
# channels. Grad-div stabilization, {py:class}`GradDiv <sumfem.models.GradDiv>`,
# has a weight that RFBniCS takes as a small part of the viscosity. The
# creeping-flow part, {py:class}`Brinkman <sumfem.models.Brinkman>` and
# {py:class}`Stokes <sumfem.models.Stokes>`, is linear, and its solution
# starts Newton's method for the whole flow. We check both systems for units
# and solve them in dimensionless form:

# +
grad_div = GradDiv("grad_div", u, 1e-3 * viscosity)
creeping = (
    Brinkman(
        "electrode_creeping_flow",
        u,
        p,
        electrode.porosity,
        electrode.permeability(),
        viscosity,
        markers=electrode.markers,
    )
    + Stokes("channel_creeping_flow", u, p, viscosity, markers=channels)
    + grad_div
)
flow = (
    BrinkmanForchheimer(
        "electrode_flow",
        u,
        p,
        electrode.porosity,
        electrode.permeability(),
        electrode.forchheimer(),
        viscosity,
        density,
        markers=electrode.markers,
    )
    + NavierStokes("channel_flow", u, p, viscosity, density, markers=channels)
    + grad_div
)
flow_systems = [
    symbolic.build_system(model, check_units=True, factorize_equations=True)
    for model in (creeping, flow)
]
flow_bcs = [
    symbolic.DirichletBC(u, "Inlet", ufl.as_vector([inlet_velocity, 0.0, 0.0])),
    symbolic.DirichletBC(u, ("Walls", "CurrentCollector", "Membrane"), 0.0),
]
# -

# ## The half-cell
#
# The ions, the reservoir, the electrolyte with the flow's density and
# viscosity, and the half-cell are those of {doc}`vanadium_half_cell_2d`, with
# its mass transfer, and with the `channels` added to the half-cell.
# The channels partly cover the current collector, so the membrane is larger
# than the collector. The cell's current density, given at the membrane, is
# therefore scaled at the collector by the ratio of their areas.
#
# The velocity of Taylor-Hood elements is not divergence free in each cell.
# The half-cell corrects for this divergence, so that a uniform
# concentration stays uniform. On the `walls`, as on the current collector
# and the outlet, the least-squares gradients of the concentrations have no
# normal component:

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
couple = RedoxCouple(
    reduced="V2",
    oxidized="V3",
    rate_constant=2.5e-7 * syu.m / syu.second,
    formal_potential=-0.36 * syu.volt,
    oxidation_on_discharge=True,
)
cell = FiniteVolumeHalfCell(
    domain,
    electrolyte,
    reservoir,
    couple,
    electrode,
    channels=channels,
    velocity=u,
    mass_transfer=FiberCorrelation(),
    outlet=("Outlet",),
    inlet=("Inlet",),
    walls=("Walls",),
    proton_flux=True,
)
# -

# ## Solving the flow
#
# We discretize everything together, and solve the creeping flow and then
# the whole flow:

# +
disc = discrete.discretize(
    [*flow_systems, *flow_bcs, cell.model],
    discrete.DomainMaps({domain: marked}),
    max_quadrature_degree=4,
)
for name, system in zip(("Creeping flow", "Flow"), flow_systems, strict=True):
    solver = solvers.Solver(disc[system], flow_bcs)
    solver.solve()
    print(f"{name}: {solver.iterations} Newton iterations")
# -

# The inertia and the Forchheimer drag change the creeping flow only a
# little, so Newton's method needs few iterations for the whole flow. The
# Taylor-Hood velocity is not divergence free cell by cell. The constants are
# among the test functions of the pressure, however, so the flow conserves
# mass over the whole domain. The outflow therefore matches the inflow to
# round-off:

# +
n = ufl.FacetNormal(domain)
inflow = -disc.assemble_scalar(ufl.dot(u, n) * domain.ds("Inlet"))
outflow = disc.assemble_scalar(ufl.dot(u, n) * domain.ds("Outlet"))
print(f"Outflow over inflow: {outflow / inflow:.8f}")
assert inflow > 0 and np.isclose(outflow, inflow, rtol=1e-8)
# -

# ## Continuous concentrations become negative at the inlet channel's opening
#
# We repeat the test of {ref}`vanadium-2d-piecewise-constants` on this mesh.
# We evaluate the mesh Péclet number {eq}`mesh-peclet` at the center of each
# cell, and take its largest value:

# +
cell_space = dolfinx.fem.functionspace(data.mesh, ("DG", 0))
mesh_peclet = dolfinx.fem.Function(cell_space)
d_V2 = float(disc.value(cell.electrolyte.diffusivity("V2")))
mesh_peclet.interpolate(
    dolfinx.fem.Expression(
        disc[ufl.sqrt(ufl.dot(u, u)) * ufl.CellDiameter(domain) / (2 * d_V2)],
        cell_space.element.interpolation_points,
    )
)
_, largest_peclet = function_range(mesh_peclet)
print(f"Largest mesh Peclet number of V2+: {largest_peclet:.3g}")
assert largest_peclet > 1
# -

# The flow is faster than that of {doc}`vanadium_half_cell_2d`, and the
# cells are larger, so the largest mesh Péclet number is larger too.
#
# The helper `charge_near_end` is that of {doc}`vanadium_half_cell_2d`, with
# the channels and the flow of this demo. It stops after the step in which
# V³⁺ first becomes negative, if it does, and returns the V³⁺ concentration
# of the last step for a plot:

# +
current_density = 60.0
end_of_charge = 0.95
vanadium = reservoir["V2"] + reservoir["V3"]
near_end = {
    **reservoir,
    "V2": end_of_charge * vanadium,
    "V3": (1 - end_of_charge) * vanadium,
}


Point = tuple[float, ...]
Grid = pyvista.UnstructuredGrid | None


def charge_near_end(
    cls: type[HalfCell], steps: int, dt: float, ramp: int, **options
) -> tuple[list[tuple[float, float]], Point, Grid]:
    """Charge a half-cell from the uniform state of a reservoir near full charge.

    Args:
        cls: The class of the half-cell.
        steps: The largest number of time steps.
        dt: The time step, in seconds.
        ramp: The number of steps over which the current rises.
        options: More arguments of the half-cell.

    Returns:
        The time and the smallest V3+ concentration, in mol/m^3, after each
        step, the point of the smallest concentration after the last step,
        in millimetres, and the grid of the V3+ concentration after it, on
        the first process only.
    """
    half = cls(
        domain,
        electrolyte,
        near_end,
        couple,
        electrode,
        channels=channels,
        velocity=u,
        mass_transfer=FiberCorrelation(),
        outlet=("Outlet",),
        proton_flux=True,
        **options,
    )
    conditions = half.inlet_conditions("Inlet") if cls is RedoxHalfCell else []
    half_disc = discrete.discretize(
        [*flow_systems, *flow_bcs, half.model, *conditions],
        discrete.DomainMaps({domain: marked}),
        max_quadrature_degree=4,
    )
    for system in flow_systems:
        solvers.Solver(half_disc[system], flow_bcs).solve()
    half.balance_currents(half_disc)
    half.initialize(half_disc)
    v3 = half_disc.function(half.concentrations["V3"])
    simulation = solvers.Simulation(
        half_disc,
        half.model,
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
        half_disc.set({half.current: -fraction * current_density})
        simulation.run(
            num_steps=1,
            callback=lambda t, _: smallest.append((t, function_range(v3)[0])),
        )
        if smallest[-1][1] < 0:
            break
    points = v3.function_space.tabulate_dof_coordinates()
    owned = v3.function_space.dofmap.index_map.size_local
    values = v3.x.array[:owned]
    local = (values.min(), *(1e3 * points[np.argmin(values)]))
    lowest = min(MPI.COMM_WORLD.allgather(local))
    return smallest, lowest[1:], gather_grid(v3, name="c_V3")


# -

# We charge the continuous half-cell until its V³⁺ becomes negative, and the
# piecewise constant one over as many steps:

# +
results = {"continuous": charge_near_end(RedoxHalfCell, steps=40, dt=0.5, ramp=10)}
steps_taken = len(results["continuous"][0])
results["piecewise constant"] = charge_near_end(
    FiniteVolumeHalfCell,
    steps=steps_taken,
    dt=0.5,
    ramp=10,
    inlet=("Inlet",),
    walls=("Walls",),
)
smallest = {label: result[0] for label, result in results.items()}
where = {label: result[1] for label, result in results.items()}
grids = {label: result[2] for label, result in results.items()}
lowest = {label: min(c for _, c in values) for label, values in smallest.items()}
for label, value in lowest.items():
    point = ", ".join(f"{x:.2f}" for x in where[label])
    print(f"Smallest V3+ of the {label} half-cell: {value:.4g} mol/m3 at ({point}) mm")
assert lowest["continuous"] < 0 < lowest["piecewise constant"]
# -

# The continuous V³⁺ becomes negative, while the piecewise constants stay
# positive:

fig, ax = plt.subplots()
for label, values in smallest.items():
    times, lows = zip(*values, strict=True)
    ax.plot(times, lows, label=label)
ax.axhline(0.0, color="grey", linewidth=0.8)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Smallest V3+ (mol/m3)")
ax.legend()
plt.show()

# The continuous V³⁺ becomes negative at the edge of the inlet channel's
# opening into the electrode. There, the flow from the channel enters the
# electrode beside electrolyte that barely moves, and the velocity changes
# sharply across a cell. We show V³⁺ near the inlet on the section across
# the channels through the point of the smallest continuous value, with the
# same colours for both half-cells. The continuous concentrations undershoot
# next to the opening, while the piecewise constants stay close to the
# reservoir's value:

# + tags=["hide-input"]
region = 3.0
if MPI.COMM_WORLD.rank == 0:
    plotter = pyvista.Plotter(shape=(1, 2), window_size=[1000, 450])
    sections = {}
    for label, grid in grids.items():
        grid = grid.copy()
        grid.points[:] *= 1e3
        cut = grid.slice(normal="z", origin=where["continuous"])
        sections[label] = cut.clip(normal="y", origin=(0.0, region, 0.0))
    limits = [
        min(cut["c_V3"].min() for cut in sections.values()),
        float(near_end["V3"] / concentration),
    ]
    for column, (label, cut) in enumerate(sections.items()):
        plotter.subplot(0, column)
        plotter.add_text(label, font_size=10)
        plotter.add_mesh(
            cut,
            scalars="c_V3",
            clim=limits,
            show_scalar_bar=column == 1,
            scalar_bar_args={"title": "V3+ (mol/m3)"},
        )
        plotter.view_xy()
        plotter.enable_parallel_projection()
    plotter.show()
# -

# ```{admonition} A linear scheme of higher order cannot avoid these undershoots
# :class: note
#
# Godunov's theorem rules out a linear scheme of higher order that avoids
# such undershoots, see {ref}`vanadium-2d-piecewise-constants`. The
# piecewise constants are therefore the discretization of this demo.
# ```
#
# ## Charge, rest and discharge
#
# The half-cell starts at rest, with the current balanced between the membrane
# and the collector, and follows the schedule of
# {doc}`vanadium_half_cell_2d`. As there, the simulation's model is the
# half-cell alone, and every step takes the velocity solved above as known.
#
# ```{admonition} The schedule reuses each LU factorization
# :class: note
#
# The LU factorization of the Jacobian is the costliest part of a Newton
# iteration on this mesh. Within a time step, the Jacobian changes little
# from one Newton iteration to the next. We therefore factorize it at the
# first iteration of each step, and reuse the factorization in the following
# iterations as the preconditioner of GMRES. We do not reuse it across steps:
# the step size changes by orders of magnitude between the parts of the
# schedule, and a factorization from a step of another size is a poor
# preconditioner. The helper above factorizes anew in every Newton iteration
# instead, as its current changes at every step of the ramp.
# ```

# +
petsc_options = {
    "snes_linesearch_type": "bt",
    "snes_max_it": 100,
    "ksp_type": "gmres",
    "ksp_rtol": 1e-10,
    "ksp_max_it": 200,
    "snes_lag_preconditioner": 5,
    "snes_lag_preconditioner_persists": False,
}
cell.balance_currents(disc)
cell.initialize(disc)
schedule = (
    ("charge", current_density, ((20, 0.1), (10, 1.0), (10, 10.0))),
    ("rest", 0.0, ((5, 0.1), (5, 1.0), (10, 10.0))),
    ("discharge", current_density, ((20, 0.1), (10, 1.0), (10, 10.0))),
)
sign = {"charge": -1.0, "rest": 0.0, "discharge": 1.0}
largest_step = max(dt for *_, steps in schedule for _, dt in steps)
clock = symbolic.Clock(domain, dt=schedule[0][2][0][1])
simulation = solvers.Simulation(
    disc,
    cell.model,
    [],
    clock=clock,
    scheme=solvers.BDF(1),
    petsc_options=petsc_options,
    check_units=True,
    factorize_equations=True,
    time_scale=largest_step,
)
# -

# As in {doc}`vanadium_half_cell_2d`, the simulation runs in parts, and we
# keep the local state of charge at the end of the charge:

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

# As in {doc}`vanadium_half_cell_2d`, charging raises the state of charge
# and discharging lowers it. The voltage is lower on charge than on
# discharge. Sulfate stays positive:

# +
reservoir_charge = float(reservoir["V2"] / vanadium)
ends = {mode: charge[modes == mode][-1] for mode in ("charge", "rest", "discharge")}
for mode, value in ends.items():
    print(f"State of charge after {mode}: {value:.6f}")
assert ends["charge"] > reservoir_charge > ends["discharge"]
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

# We plot the local state of charge at the end of the charge on the
# membrane side of the electrode, in millimetres:

grid = gather_grid(charged)
if MPI.COMM_WORLD.rank == 0:
    grid.points[:] *= 1e3
    plotter = pyvista.Plotter(window_size=[640, 640])
    plotter.add_mesh(grid, scalars="soc", scalar_bar_args={"title": "SOC"})
    plotter.view_yz(negative=True)
    plotter.show()

# ## References
#
# ```{footbibliography}
# ```
