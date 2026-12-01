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

# # A porous electrode benchmark
#
# This example solves the porous-electrode benchmark of
# {cite}`Wang2025` in one, two and three dimensions.
# The numerical solutions are verified against a high-accuracy
# reference solution of the one-dimensional problem, as described
# in {ref}`electrode-validation`. It demonstrates how to:
#
# - Model electronic and ionic charge transport in a porous electrode
#   using {ref}`SUMFEM's electrochemistry components <electrode-electrochemistry>`,
#   {ref}`generic components <electrode-generic>`, and
#   {ref}`plain UFL <electrode-ufl>`
# - Specify physical units, check dimensional consistency, and
#   scale the governing equations
# - Reduce the coupled charge-conservation equations to
#   {ref}`one equation for the overpotential <electrode-one-equation>`
#
# ## The model
#
# In macrohomogeneous porous-electrode theory
# {cite}`NewmanTiedemann1975`, the microscopic pore structure is
# not explicitly resolved. Instead, volume averaging represents
# the solid and electrolyte phases as two overlapping continua,
# each with its own electric potential. This approach is known
# as the dual-continuum model {cite}`Wang2025`.
# This benchmark considers a secondary current distribution
# model, in which electronic and ionic conduction are coupled
# through Butler-Volmer reaction kinetics. Species transport
# and concentration variations are neglected. This approximation
# is appropriate when concentration gradients and their effects
# on electrochemical kinetics are sufficiently small.
# The effective conductivities, exchange current density,
# equilibrium potential, and temperature are prescribed constants.
# The electrode has a thickness $W$. The solid-phase electric
# potential is $\phi_e$, with effective electronic conductivity
# $\sigma$, while the electrolyte potential is $\phi_l$, with
# effective ionic conductivity $\kappa$.
#
# Electrochemical reactions at the solid-electrolyte interface
# transfer current between the two phases. The specific
# interfacial surface area $a$ is the electrochemically active
# interface area per unit electrode volume.
# The volumetric interfacial current-transfer term is
# $a\,i(\eta)$, where $i(\eta)$ follows Butler-Volmer kinetics
# {cite}`Butler1924,ErdeyGruzVolmer1930`. Its sign determines
# the direction of current transfer. The exchange current
# density is denoted by $i_0$:
#
# $$
# \begin{aligned}
#   -\nabla \cdot (\sigma \nabla \phi_e) + a\, i(\eta) &= 0, \\
#   -\nabla \cdot (\kappa \nabla \phi_l) - a\, i(\eta) &= 0, \\
#   i(\eta) &= i_0 \left(e^{F \eta / (2 R T)} - e^{-F \eta / (2 R T)}\right), \\
#   \eta &= \phi_e - \phi_l - E_{eq},
# \end{aligned}
# $$ (electrode)
#
# Here, $\eta$ is the overpotential and $E_{eq}$ is the
# equilibrium potential. The Butler-Volmer expression assumes
# a one-electron reaction with symmetric anodic and cathodic
# charge-transfer coefficients of 0.5.
# A signed applied current density $j$ is prescribed at the
# current collector ($x=0$) and membrane ($x=W$).
# For positive $j$, conventional current enters the electrode
# through the solid at the current collector and leaves
# through the electrolyte at the membrane. For negative $j$,
# as used in this benchmark, the current direction is reversed:
#
# $$
# \begin{aligned}
#   \sigma \nabla \phi_e \cdot n &= j \quad \text{on the current collector}, \\
#   \kappa \nabla \phi_l \cdot n &= -j \quad \text{on the membrane},
# \end{aligned}
# $$ (electrode-currents)
#
# Here, $n$ denotes the outward unit normal to the electrode
# boundary. No current crosses the remaining boundaries.
#
# We import the relevant packages required for this modelling

# + tags=["hide-input"]
import os
from collections.abc import Callable, Sequence

from mpi4py import MPI

import dolfinx.fem
import dolfinx.mesh
import matplotlib.pyplot as plt
import numpy as np
import pyvista
import sympy.physics.units as syu
import ufl
from basix.ufl import element
from scipy.integrate import solve_bvp

from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import Electrolyte, ExchangeCurrentButlerVolmer
from sumfem.models import (
    BoundaryFlux,
    Conduction,
    Diffusion,
    Source,
    butler_volmer,
)
from sumfem.plotting import gather_grid
from sumfem.post_processing import interpolate_to_line
from sumfem.symbolic.si import to_si

# Images in the book, unless PYVISTA_JUPYTER_BACKEND chooses another backend
if "PYVISTA_JUPYTER_BACKEND" not in os.environ:
    pyvista.set_jupyter_backend("static")
# -

# ## The electrode
#
# The electrode is a rectangle of width $W$ and height $H$, of
# quadrilaterals, in the precision of PETSc's real type, which assembly and
# solvers use. The potentials are of degree two.
# The number of cells across the electrode is also used
# in the one- and three-dimensional examples below:

cell_name = "quadrilateral"
degree = 2
width, height = 5e-3, 1e-1
cells_across = 50
dtype = dolfinx.default_real_type
rectangle = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD,
    [[0.0, 0.0], [width, height]],
    [cells_across, 40],
    cell_type=dolfinx.mesh.to_type(cell_name),
    dtype=dtype,
)

# The current collector and the membrane are located by their coordinates.
# The tolerance of the locators is relative to the width and to the
# precision of the coordinates, as an absolute one, such as the default of
# {py:func}`np.isclose <numpy.isclose>`, does not scale with the size of the
# electrode, see {ref}`units-length-scale`. The symbolic domain has the width
# as its length scale.


# +
def mark(
    mesh: dolfinx.mesh.Mesh, dim: int, width: float, tolerance: float
) -> discrete.MeshData:
    """The current collector at x = 0 and the membrane at x = width."""
    return discrete.MeshData.from_locators(
        mesh,
        {
            dim: {
                "CurrentCollector": lambda x: np.isclose(x[0], 0.0, atol=tolerance),
                "Membrane": lambda x: np.isclose(x[0], width, atol=tolerance),
            }
        },
        boundary=dim > 0,
    )


tolerance = 100 * float(np.finfo(dtype).eps) * width
marked = mark(rectangle, 1, width, tolerance)
domain = symbolic.Domain.from_mesh("electrode", rectangle, length_scale=width)
# -

# The parameters have the values of the benchmark, in their units, so that
# sumfem can check the units, see {ref}`units-checking`, and scale the
# equations, see {ref}`units-scaling`. The potentials are fields in volts,
# of a typical size of a tenth of a volt:

# +
S, m, A, V = syu.siemens, syu.meter, syu.ampere, syu.volt


def create_parameters(domain: symbolic.Domain) -> dict[str, symbolic.Parameter]:
    """The parameters of the benchmark on a domain."""
    values = {
        "sigma": (103.1891, S / m, "Effective electronic conductivity of the solid"),
        "kappa": (5.9514, S / m, "Effective ionic conductivity of the electrolyte"),
        "a": (1.64e4, 1 / m, "Specific interfacial surface area"),
        "i0": (2.7657, A / m**2, "Exchange current density"),
        "E_eq": (-0.1609, V, "Equilibrium potential"),
        "j": (-400.0, A / m**2, "Applied current density"),
    }
    return {
        name: symbolic.Parameter(name, domain, default=value, unit=unit, doc=doc)
        for name, (value, unit, doc) in values.items()
    }


def create_potentials(
    domain: symbolic.Domain, degree: int
) -> tuple[symbolic.Field, ...]:
    """The potentials of the solid and of the electrolyte."""
    return tuple(
        symbolic.Field(name, domain, ("Lagrange", degree), unit=V, scale=0.1)
        for name in ("phi_e", "phi_l")
    )


parameters = create_parameters(domain)
phi_e_field, phi_l_field = create_potentials(domain, degree)
maps = discrete.DomainMaps({domain: marked})
# -

# The same mathematical model is implemented below in three
# ways: using dedicated electrochemistry components, generic
# SUMFEM components, and plain UFL.
# All three implementations produce equivalent numerical solutions.
#
# (electrode-electrochemistry)=
# ## With the models of electrochemistry
#
# {py:mod}`sumfem.electrochemistry` provides reusable
# components for electrochemical models.
# An {py:class}`~sumfem.electrochemistry.Electrolyte`
# object provides shared electrochemical parameters,
# including Faraday's constant $F$, the gas constant
# $R$, and temperature $T$.
# In this benchmark, individual ionic species are not
# explicitly represented. Ionic conduction is instead
# modeled using a prescribed effective electrolyte
# conductivity.
#
# The model is assembled by combining components for
# solid-phase conduction, electrolyte conduction,
# interfacial electrochemical reactions, and applied
# boundary currents. Each component contributes one
# or more terms to the governing equations
# {eq}`electrode` and {eq}`electrode-currents`.
# Each component is assigned a name for identification
# and for naming any parameters it creates.
#
# - {py:class}`Conduction <sumfem.models.Conduction>`
#   represents Ohmic conduction for a specified electric
#   potential and conductivity. By default, it acts
#   throughout the computational domain, but optional
#   cell markers can restrict it to selected regions.
#
# - {py:class}`~sumfem.electrochemistry.ExchangeCurrentButlerVolmer`
#   takes the solid and electrolyte potentials, together
#   with an `Electrolyte` object containing shared
#   electrochemical parameters. It introduces the
#   interfacial reaction current $a\,i(\eta)$ into the
#   two charge-conservation equations with opposite
#   signs, ensuring conservation of total current.
#   The exchange current density, equilibrium potential,
#   charge-transfer coefficients, and specific
#   interfacial surface area are keyword arguments.
#
# - {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>`
#   prescribes the signed inward current density on
#   selected boundaries. The solid-phase component
#   receives $j$ at the current collector, while the
#   electrolyte-phase component receives $-j$ at the
#   membrane. For positive $j$, conventional current
#   flows from the current collector toward the membrane.
#   For negative $j$, as used in this benchmark,
#   the current direction is reversed.
#   Boundary markers specify where each flux is applied.
#
# The conduction and boundary-current terms are
# implemented using generic components from
# {py:mod}`sumfem.models`, while the electrochemical
# reaction is implemented using
# {py:class}`~sumfem.electrochemistry.ExchangeCurrentButlerVolmer`:


# +
def electrode(
    parameters: dict[str, symbolic.Parameter],
    electrolyte: Electrolyte,
    phi_e: symbolic.Field,
    phi_l: symbolic.Field,
) -> tuple[symbolic.Residual, ExchangeCurrentButlerVolmer]:
    reaction = ExchangeCurrentButlerVolmer(
        "reaction",
        phi_e,
        phi_l,
        electrolyte,
        exchange_current=parameters["i0"],
        equilibrium_potential=parameters["E_eq"],
        anodic_transfer=0.5,
        cathodic_transfer=0.5,
        specific_area=parameters["a"],
    )
    model = (
        Conduction("solid", phi_e, parameters["sigma"])
        + Conduction("electrolyte", phi_l, parameters["kappa"])
        + reaction
        + BoundaryFlux("collector", phi_e, parameters["j"], ("CurrentCollector",))
        + BoundaryFlux("membrane", phi_l, -parameters["j"], ("Membrane",))
    )
    return model, reaction


electrolyte = Electrolyte("electrolyte", domain)
model, reaction = electrode(parameters, electrolyte, phi_e_field, phi_l_field)
# -

# The units are checked, the equations scaled, and the model solved:


# +
def solve(
    model: symbolic.Residual, maps: discrete.DomainMaps
) -> discrete.Discretization:
    system = symbolic.build_system(model, check_units=True, factorize_equations=True)
    disc = discrete.discretize([system], maps)
    solvers.Solver(disc[system]).solve()
    return disc


disc = solve(model, maps)
# -

# The integral of the volumetric interfacial current density
# over the electrode must equal the signed applied current
# per unit out-of-plane depth, $jH$, where $H$ is the height
# of the current collector:

# +
reacted = disc.assemble_scalar(reaction.source() * domain.dx())
applied = parameters["j"].default_si * height
print(f"Reacted over applied current: {reacted / applied}")
assert np.isclose(reacted, applied, rtol=1e-8)
# -

# Because the geometry, material properties, and boundary
# conditions are uniform in the $y$-direction, the
# overpotential depends only on the coordinate $x$ across
# the electrode thickness. It is visualized using
# [PyVista](https://pyvista.org), with data gathered from
# all processes by
# {py:func}`gather_grid <sumfem.plotting.gather_grid>`:


# +
def overpotential(
    disc: discrete.Discretization,
    phi_e: symbolic.Field,
    reaction: ExchangeCurrentButlerVolmer,
) -> dolfinx.fem.Function:
    space = disc.function_space(phi_e)
    eta = dolfinx.fem.Function(space, name="eta")
    expression = disc[reaction.overpotential()]
    eta.interpolate(
        dolfinx.fem.Expression(expression, space.element.interpolation_points)
    )
    return eta


eta_2d = overpotential(disc, phi_e_field, reaction)
grid = gather_grid(eta_2d)
if MPI.COMM_WORLD.rank == 0:
    plotter = pyvista.Plotter(window_size=[640, 480])
    plotter.add_mesh(grid, scalars="eta", scalar_bar_args={"title": "eta (V)"})
    plotter.view_xy()
    plotter.show()
# -

# Only currents are prescribed, and the potentials enter the reaction only
# through their difference, so both potentials are determined up to the
# same constant: their difference is what the model determines, and what the
# formulations below are compared by:


# +
def potential_difference(disc: discrete.Discretization) -> np.ndarray:
    return disc.function(phi_e_field).x.array - disc.function(phi_l_field).x.array


def relative_difference(disc: discrete.Discretization, reference: np.ndarray) -> float:
    difference = np.abs(potential_difference(disc) - reference).max()
    return difference / np.abs(reference).max()


reference_difference = potential_difference(disc)
# -

# (electrode-generic)=
# ## With generic components
#
# When using generic SUMFEM components, Faraday's constant
# $F$, the gas constant $R$, and temperature $T$ are defined
# explicitly. The constants
# {py:data}`FARADAY <sumfem.symbolic.FARADAY>` and
# {py:data}`GAS_CONSTANT <sumfem.symbolic.GAS_CONSTANT>`
# are expressed in SI units, and the temperature is set
# to 298.15 K, matching the default used by the
# `Electrolyte` object above:

# +
C, J, K, mol = syu.coulomb, syu.joule, syu.kelvin, syu.mol
F = symbolic.Parameter(
    "F", domain, default=to_si(symbolic.FARADAY, C / mol), unit=C / mol
)
R = symbolic.Parameter(
    "R", domain, default=to_si(symbolic.GAS_CONSTANT, J / (mol * K)), unit=J / (mol * K)
)
T = symbolic.Parameter("T", domain, default=298.15, unit=K)
# -

# The electrochemical reaction is represented by source
# terms in the two charge-conservation equations of
# {eq}`electrode`. The interfacial current density is
# calculated using
# {py:func}`butler_volmer <sumfem.models.butler_volmer>`,
# which takes the overpotential normalized by the thermal
# voltage $RT/F$. By default, both charge-transfer
# coefficients are 0.5:

# +
eta = phi_e_field - phi_l_field - parameters["E_eq"]
current = parameters["a"] * butler_volmer(parameters["i0"], eta / (R * T / F))
generic = (
    Conduction("solid", phi_e_field, parameters["sigma"])
    + Conduction("electrolyte", phi_l_field, parameters["kappa"])
    + Source("solid_reaction", phi_e_field, -current)
    + Source("electrolyte_reaction", phi_l_field, current)
    + BoundaryFlux("collector", phi_e_field, parameters["j"], ("CurrentCollector",))
    + BoundaryFlux("membrane", phi_l_field, -parameters["j"], ("Membrane",))
)
generic_difference = relative_difference(solve(generic, maps), reference_difference)
print(f"Relative difference of phi_e - phi_l: {generic_difference:.1e}")
assert generic_difference < 1e-10
# -

# (electrode-ufl)=
# ## In plain UFL
#
# The governing equations and boundary terms of
# {eq}`electrode` and {eq}`electrode-currents`
# are expressed directly using UFL, without predefined
# SUMFEM physics components. The resulting residual is
# then passed to `symbolic.UFLResidual` for discretization
# and solution through SUMFEM.
# The symbolic mesh uses the same cell type as the
# two-dimensional electrode, with boundary markers
# 1 and 2 representing the current collector and membrane:

# +
mesh = ufl.Mesh(element("Lagrange", cell_name, 1, shape=(2,)))
Q_e = ufl.FunctionSpace(mesh, element("Lagrange", cell_name, degree))
Q_l = ufl.FunctionSpace(mesh, element("Lagrange", cell_name, degree))
phi_e, phi_l = ufl.Coefficient(Q_e), ufl.Coefficient(Q_l)
v_e, v_l = ufl.TestFunctions(ufl.MixedFunctionSpace(Q_e, Q_l))
sigma, kappa, a, i0, E_eq, j, F_c, R_c, T_c = (ufl.Constant(mesh) for _ in range(9))

eta_ufl = phi_e - phi_l - E_eq
x = F_c * eta_ufl / (R_c * T_c)
reaction_ufl = a * i0 * (ufl.exp(x / 2) - ufl.exp(-x / 2))
ds = ufl.Measure("ds", domain=mesh)
residual = (
    ufl.inner(sigma * ufl.grad(phi_e), ufl.grad(v_e)) * ufl.dx
    + ufl.inner(kappa * ufl.grad(phi_l), ufl.grad(v_l)) * ufl.dx
    + reaction_ufl * v_e * ufl.dx
    - reaction_ufl * v_l * ufl.dx
    - j * v_e * ds(1)
    + j * v_l * ds(2)
)
# -

# {py:class}`UFLResidual <sumfem.symbolic.UFLResidual>` turns it into a
# residual of sumfem, as introduced in
# {doc}`../../docs/getting_started/01_poisson_in_ufl`: the coefficients become
# the potentials, the constants the parameters above, the UFL mesh the
# domain, and the boundary markers 1 and 2 the current collector and the
# membrane:

# +
plain = symbolic.UFLResidual(
    "electrode",
    residual,
    [phi_e, phi_l],
    domains={mesh: domain},
    markers={"ds": {1: "CurrentCollector", 2: "Membrane"}},
    terminals={
        phi_e: phi_e_field,
        phi_l: phi_l_field,
        sigma: parameters["sigma"],
        kappa: parameters["kappa"],
        a: parameters["a"],
        i0: parameters["i0"],
        E_eq: parameters["E_eq"],
        j: parameters["j"],
        F_c: F,
        R_c: R,
        T_c: T,
    },
)
plain_difference = relative_difference(solve(plain, maps), reference_difference)
print(f"Relative difference of phi_e - phi_l: {plain_difference:.1e}")
assert plain_difference < 1e-10
# -

# ## One-dimensional modelling
#
# In one dimension, the same components solve the problem across an
# electrode of a given width, on an interval of a given number of cells,
# marked with a tolerance as above. The overpotential and the current that
# reacts are returned, so that the solution can be checked:


# +
def across(
    width: float, cells: int, degree: int, tolerance: float
) -> tuple[dolfinx.fem.Function, float]:
    interval = dolfinx.mesh.create_interval(
        MPI.COMM_WORLD, cells, [0.0, width], dtype=dtype
    )
    line = symbolic.Domain.from_mesh("line", interval, length_scale=width)
    phi_e, phi_l = create_potentials(line, degree)
    model, reaction = electrode(
        create_parameters(line), Electrolyte("electrolyte", line), phi_e, phi_l
    )
    disc = solve(
        model, discrete.DomainMaps({line: mark(interval, 0, width, tolerance)})
    )
    reacted = disc.assemble_scalar(reaction.source() * line.dx())
    return overpotential(disc, phi_e, reaction), reacted


# -

# With the width of the rectangle and as many cells across it, the reaction
# carries the applied current density:

# +
eta_1d, reacted_1d = across(width, cells_across, degree, tolerance)
print(f"Reacted over applied current: {reacted_1d / parameters['j'].default_si}")
assert np.isclose(reacted_1d, parameters["j"].default_si, rtol=1e-8)
# -

# ## Three-dimensional modelling
#
# A box of hexahedra, finely resolved across the electrode and coarsely
# along it, where the solution is constant. The reaction carries the applied
# current, through the current collector of area $H^2$:

# +
box = dolfinx.mesh.create_box(
    MPI.COMM_WORLD,
    [np.zeros(3), np.array([width, height, height])],
    [cells_across, 4, 4],
    cell_type=dolfinx.mesh.CellType.hexahedron,
    dtype=dtype,
)
solid = symbolic.Domain.from_mesh("box", box, length_scale=width)
parameters_3d = create_parameters(solid)
phi_e_3d, phi_l_3d = create_potentials(solid, degree)
model_3d, reaction_3d = electrode(
    parameters_3d, Electrolyte("electrolyte", solid), phi_e_3d, phi_l_3d
)
disc_3d = solve(model_3d, discrete.DomainMaps({solid: mark(box, 2, width, tolerance)}))
eta_3d = overpotential(disc_3d, phi_e_3d, reaction_3d)

reacted_3d = disc_3d.assemble_scalar(reaction_3d.source() * solid.dx())
applied_3d = parameters_3d["j"].default_si * height**2
print(f"Reacted over applied current: {reacted_3d / applied_3d}")
assert np.isclose(reacted_3d, applied_3d, rtol=1e-8)
# -

# (electrode-one-equation)=
# ## One equation for the overpotential
#
# When the effective conductivities and equilibrium
# potential are spatially constant, the two
# charge-conservation equations can be combined into
# a single equation for the overpotential.
# Dividing the equations in {eq}`electrode` by their
# respective conductivities and subtracting them gives
#
# $$
# \begin{aligned}
#   -\Delta \eta + \left(\frac{1}{\sigma} + \frac{1}{\kappa}\right) a\, i(\eta)
#   &= 0, \\
#   \nabla \eta \cdot n &= \frac{j}{\sigma}
#   \quad \text{on the current collector}, \\
#   \nabla \eta \cdot n &= \frac{j}{\kappa} \quad \text{on the membrane},
# \end{aligned}
# $$ (overpotential-equation)
#
# This is a nonlinear reaction-diffusion equation for
# the overpotential. Although the reduced equation
# retains Butler-Volmer reaction kinetics, it does not
# require dedicated SUMFEM electrochemistry components.
# It is implemented using the generic components
# {py:class}`Diffusion <sumfem.models.Diffusion>`,
# {py:class}`Source <sumfem.models.Source>`, and
# {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>`,
# together with the parameters $F$, $R$, and $T$
# defined above. Integrating the reaction term provides
# another check of the applied current balance:

# +
eta_field = symbolic.Field("eta", domain, ("Lagrange", degree), unit=V, scale=0.1)
thermal = R * T / F
current_density = butler_volmer(parameters["i0"], eta_field / thermal, 0.5, 0.5)
resistivity = 1 / parameters["sigma"] + 1 / parameters["kappa"]
reduced = (
    Diffusion("diffusion", eta_field, 1.0)
    + Source("reaction", eta_field, -resistivity * parameters["a"] * current_density)
    + BoundaryFlux(
        "collector",
        eta_field,
        parameters["j"] / parameters["sigma"],
        ("CurrentCollector",),
    )
    + BoundaryFlux(
        "membrane", eta_field, parameters["j"] / parameters["kappa"], ("Membrane",)
    )
)
disc_eta = solve(reduced, maps)
eta_reduced = disc_eta.function(eta_field)

reacted_eta = disc_eta.assemble_scalar(parameters["a"] * current_density * domain.dx())
print(f"Reacted over applied current: {reacted_eta / applied}")
assert np.isclose(reacted_eta, applied, rtol=1e-8)
# -

# (electrode-validation)=
# ## Numerical verification
#
# The solution depends only on $x$. Across the electrode,
# the electrolyte current density $i_l$ varies from zero
# at the current collector to the prescribed current
# density $j$ at the membrane. Its magnitude increases
# toward the membrane. For constant conductivities,
# the overpotential $\eta$ and the electrolyte current
# density $i_l$ satisfy
#
# $$
# \begin{aligned}
#   \eta' &= \frac{i_l - j}{\sigma} + \frac{i_l}{\kappa}, \\
#   i_l' &= a\, i(\eta), \quad i_l(0) = 0, \quad i_l(W) = j,
# \end{aligned}
# $$ (electrode-reduced)
#
# This system forms a boundary-value problem solved using
# {py:func}`scipy.integrate.solve_bvp`, with all physical
# parameters expressed in SI units. The solver starts
# from a prescribed initial mesh and adaptively refines
# it to satisfy the specified numerical tolerances,
# subject to a maximum number of mesh nodes:


# +
def reference_solution(
    parameters: dict[str, symbolic.Parameter],
    electrolyte: Electrolyte,
    points: np.ndarray,
    tolerance: float,
    max_nodes: int,
) -> Callable[[np.ndarray], np.ndarray]:
    sigma, kappa, a, i0, j = (
        parameters[n].default_si for n in ("sigma", "kappa", "a", "i0", "j")
    )
    F, R, T = (c.default_si for c in (electrolyte.F, electrolyte.R, electrolyte.T))

    def system(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        eta, current = y
        reaction = i0 * 2 * np.sinh(F * eta / (2 * R * T))
        return np.vstack([(current - j) / sigma + current / kappa, a * reaction])

    def boundary(y0: np.ndarray, yW: np.ndarray) -> np.ndarray:
        return np.array([y0[1], yW[1] - j])

    solution = solve_bvp(
        system,
        boundary,
        points,
        np.zeros((2, points.size)),
        tol=tolerance,
        bc_tol=tolerance,
        max_nodes=max_nodes,
    )
    assert solution.success, solution.message
    return lambda x: solution.sol(x)[0]


# -

# A strict solver tolerance is used to obtain a high-accuracy
# numerical reference solution for comparison with the finite-element
# solutions. The overpotential exhibits steep spatial variations
# near the membrane, which are resolved through adaptive mesh
# refinement. A sufficiently fine initial mesh and a large maximum
# number of nodes are specified to avoid restricting the refinement:

reference = reference_solution(
    parameters,
    electrolyte,
    np.linspace(0, width, 100),
    tolerance=1e-9,
    max_nodes=100_000,
)

# Each numerical solution is compared with the reference solution
# along a line through the middle of the electrode, extending from
# the current collector to the membrane. The error is calculated
# as the root-mean-square difference between the interpolated
# numerical and reference solutions, normalized by the maximum
# absolute value of the reference overpotential, estimated at
# 200 uniformly distributed points.
# The numerical solution is interpolated onto the line using
# the same polynomial degree as the original finite-element
# approximation:


# +
def line_error(
    eta: dolfinx.fem.Function,
    reference: Callable[[np.ndarray], np.ndarray],
    start: Sequence[float],
    end: Sequence[float],
    degree: int,
    points: int,
) -> float:
    line = interpolate_to_line(eta, start, end, points, ("Lagrange", degree))
    x = line.function_space.tabulate_dof_coordinates()[:, 0]
    expected = dolfinx.fem.Function(line.function_space)
    expected.x.array[:] = reference(x)
    form = dolfinx.fem.form((line - expected) ** 2 * ufl.dx)
    comm = line.function_space.mesh.comm
    squared = comm.allreduce(dolfinx.fem.assemble_scalar(form), op=MPI.SUM)
    length = np.linalg.norm(np.subtract(end, start))
    scale = np.abs(reference(np.linspace(start[0], end[0], 200))).max()
    return np.sqrt(squared / length) / scale


middle = height / 2
lines = {
    "2D": (eta_2d, [0.0, middle], [width, middle]),
    "1D": (eta_1d, [0.0], [width]),
    "3D": (eta_3d, [0.0, middle, middle], [width, middle, middle]),
    "One equation": (eta_reduced, [0.0, middle], [width, middle]),
}
errors = {
    name: line_error(eta, reference, start, end, degree, points=25)
    for name, (eta, start, end) in lines.items()
}
for name, value in errors.items():
    print(f"{name}: relative error {value:.1e}")
assert all(value < 1e-5 for value in errors.values())
# -

# Across the electrode, the solution in one dimension and the reference:

x_dofs = eta_1d.function_space.tabulate_dof_coordinates()[:, 0]
order = np.argsort(x_dofs)
x_plot = np.linspace(0, width, 200)
plt.plot(1e3 * x_plot, reference(x_plot), "k-", label="Reference")
plt.plot(1e3 * x_dofs[order], eta_1d.x.array[order], "o", label="Finite elements")
plt.xlabel("x (mm)")
plt.ylabel("Overpotential (V)")
plt.legend()
plt.show()

# (electrode-convergence)=
# ### Convergence
#
# For a smooth solution, Lagrange elements of degree $p$ are known to
# converge at order $p + 1$ in the $L^2$ norm as the cell size $h$ is
# refined, see Chapter 0 of {cite}`BrennerScott2008`. Halving the cell size
# divides the error by $2^{p+1}$, so the observed rate
#
# $$
# r = \log_2 \frac{e_h}{e_{h/2}}
# $$ (convergence-rate)
#
# approaches $p + 1$. The fixed points of the line above would limit the
# error under refinement, so the solution across the electrode is compared
# with the reference in the relative $L^2$ norm over the whole interval. The
# reference is interpolated in a degree above that of the solution, so that
# its interpolation error falls faster than the error measured:
#


# +
def l2_error(
    eta: dolfinx.fem.Function,
    reference: Callable[[np.ndarray], np.ndarray],
    degree: int,
) -> float:
    mesh = eta.function_space.mesh
    space = dolfinx.fem.functionspace(mesh, ("Lagrange", degree + 2))
    expected = dolfinx.fem.Function(space)
    expected.interpolate(lambda x: reference(x[0]))

    def integral(expression: ufl.core.expr.Expr) -> float:
        form = dolfinx.fem.form(expression**2 * ufl.dx)
        return mesh.comm.allreduce(dolfinx.fem.assemble_scalar(form), op=MPI.SUM)

    return np.sqrt(integral(eta - expected) / integral(expected))


# -

# The interval is refined twice from a coarse mesh, for the degrees one to
# three. The coarsest mesh resolves the reaction layer at the membrane, and
# the finest stays far above the tolerance of the reference. The rate
# {eq}`convergence-rate` exceeds $p + 1/2$ on every refinement:

# +
refinements = (8, 16, 32)
for p_degree in (1, 2, 3):
    errors_h = np.array(
        [
            l2_error(across(width, n, p_degree, tolerance)[0], reference, p_degree)
            for n in refinements
        ]
    )
    rates = np.log2(errors_h[:-1] / errors_h[1:])
    print(
        f"Degree {p_degree}: errors {', '.join(f'{e:.1e}' for e in errors_h)}, "
        f"rates {', '.join(f'{r:.2f}' for r in rates)}"
    )
    assert (rates > p_degree + 0.5).all()
# -
# The observed convergence rates approach the theoretical
# orders of 2, 3, and 4 for polynomial degrees 1, 2,
# and 3, respectively. This supports the expected
# spatial accuracy of the finite-element discretization
# for the benchmark.
#

# ### A thicker electrode
#
# In a sufficiently thick electrode, the lower effective
# ionic conductivity of the electrolyte compared with
# the electronic conductivity of the solid causes most
# of the electrochemical reaction to occur near the
# membrane. The reaction rate is much lower throughout
# the remaining electrode, although a smaller reaction
# region may also develop near the current collector.
# The characteristic reaction penetration depth is
# primarily determined by the effective conductivities
# and electrochemical kinetics. When the electrode
# thickness increases while these parameters remain
# unchanged, the reaction region occupies a smaller
# fraction of the total electrode thickness.
# Here, the electrode thickness is increased from 5 mm
# to 50 mm while retaining the same material properties
# and reaction kinetics. The same SUMFEM components and
# initial guess are used.
# Retaining the original number of elements would
# substantially reduce the resolution of the localized
# reaction region. Therefore, the number of elements
# across the electrode is increased from 50 to 200.
# The one-dimensional reference solver starts from
# 100 points distributed across the thicker electrode
# and adaptively refines the mesh:

# +
thick = 10 * width
thick_tolerance = 100 * float(np.finfo(dtype).eps) * thick
eta_thick, _ = across(thick, 4 * cells_across, degree, thick_tolerance)
reference_thick = reference_solution(
    parameters,
    electrolyte,
    np.linspace(0, thick, 100),
    tolerance=1e-9,
    max_nodes=100_000,
)
error_thick = l2_error(eta_thick, reference_thick, degree)
print(f"Thick electrode: relative error {error_thick:.1e}")
assert error_thick < 1e-4
# -

# The integrated reaction-current balance is not checked here
# because the default quadrature degree may be insufficient
# to accurately integrate the rapidly varying nonlinear
# reaction term near the membrane.
# The overpotential distribution across the thicker electrode
# is plotted below alongside the reference solution to
# illustrate the localized reaction region near the membrane:

x_thick = eta_thick.function_space.tabulate_dof_coordinates()[:, 0]
order_thick = np.argsort(x_thick)
x_plot_thick = np.linspace(0, thick, 400)
plt.plot(1e3 * x_plot_thick, reference_thick(x_plot_thick), "k-", label="Reference")
plt.plot(
    1e3 * x_thick[order_thick],
    eta_thick.x.array[order_thick],
    ".",
    label="Finite elements",
)
plt.xlabel("x (mm)")
plt.ylabel("Overpotential (V)")
plt.legend()
plt.show()

# ## References
#
# ```{bibliography}
# :filter: docname in docnames
# ```
