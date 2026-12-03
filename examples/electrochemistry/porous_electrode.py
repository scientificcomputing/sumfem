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

# # A porous electrode benchmark: two potentials coupled by Butler-Volmer kinetics
#
# In this example, we solve the porous electrode benchmark of {cite}`Wang2025`
# in one, two and three dimensions. To verify the solutions, we compare them
# with an accurate solution of the problem reduced to one dimension, see
# {ref}`electrode-verification`. We show how to:
#
# - Model the electronic and ionic conduction in a porous electrode with
#   sumfem's {ref}`models of electrochemistry <electrode-electrochemistry>`,
#   with its {ref}`generic components <electrode-generic>` alone, and in
#   {ref}`plain UFL <electrode-ufl>`
# - Give the parameters units, check them, and solve the model scaled
# - Reduce the model to
#   {ref}`one equation for the overpotential <electrode-one-equation>`
#
# ## A dual-continuum model of the electrode
#
# Porous electrode theory {cite}`NewmanTobias1962,NewmanTiedemann1975` does
# not resolve the pores of the electrode, which are filled with electrolyte.
# Instead, it averages the solid and the electrolyte over small volumes, so
# that both become continua that coexist at every point, each with its own
# potential. Wang et al. {cite}`Wang2025` frame this model as a
# dual-continuum model, after the double-porosity model of the flow through
# fissured rock {cite}`Barenblatt1960`. There, two pressures coexist at every
# point, and liquid flows between them in proportion to their difference.
#
# ```{admonition} Model simplifications
# :class: note
#
# Following {cite}`Wang2025`, we
#
# - neglect the transport of species, which holds where the concentrations
#   vary little;
# - take the temperature as uniform, neglecting the heat of the current and
#   of the reaction;
# - take the porosity of the electrode as uniform;
# - assume a one-electron reaction with symmetric transfer coefficients.
#
# All coefficients of the model are therefore constant. In general, the
# conductivity of the electrolyte, the exchange current density and the
# equilibrium potential vary with the concentrations and the temperature.
# The effective conductivities and the specific area also vary with the
# porosity. The current changes the coefficients only indirectly, through
# the concentrations and the heat.
#
# The reaction then couples only the conduction in the two phases.
# Electrochemists call this a secondary current distribution: it includes
# the ohmic and the kinetic losses, but not those of mass transport.
# ```
#
# In an electrode of thickness $W$, the solid has the potential $\phi_e$ and
# the effective electronic conductivity $\sigma$. The electrolyte has the
# potential $\phi_l$ and the effective ionic conductivity $\kappa$. At their
# interface, of active area $a$ per unit volume, the reaction carries the
# current $a\, i(\eta)$ from the solid to the electrolyte. Butler-Volmer
# kinetics {cite}`Butler1924,ErdeyGruzVolmer1930` give $i(\eta)$ from the
# exchange current density $i_0$:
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
# with the overpotential $\eta$ and the equilibrium potential $E_{eq}$. The
# applied current density $j$ enters the solid through the current collector
# at $x = 0$. It leaves the electrolyte through the membrane at $x = W$. The
# benchmark applies a negative $j$, which reverses the direction of the
# current. The reaction is then a reduction, as when the negative electrode
# of a battery charges:
#
# $$
# \begin{aligned}
#   \sigma \nabla \phi_e \cdot n &= j \quad \text{on the current collector}, \\
#   \kappa \nabla \phi_l \cdot n &= -j \quad \text{on the membrane},
# \end{aligned}
# $$ (electrode-currents)
#
# with the outward unit normal $n$. No current crosses the other boundaries.
#
# We use the following packages:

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

# ## Mesh, boundaries and parameters
#
# We mesh the electrode, a rectangle of width $W$ and height $H$, with
# quadrilaterals. We give the mesh the precision of PETSc's real type, which
# assembly and the solvers use, and the potentials the degree two. We reuse the
# number of cells across the electrode in the other dimensions below:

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

# We locate the current collector and the membrane by their coordinates. We
# make the tolerance relative to the width and to the precision of the
# coordinates. An absolute tolerance, such as the default of
# {py:func}`np.isclose <numpy.isclose>`, would not scale with the size of the
# electrode, see {ref}`units-length-scale`. We give the symbolic domain the
# width as its length scale.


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

# We give the parameters the values of the benchmark in their units. With these
# units, we check the equations, see {ref}`units-checking`, and scale them, see
# {ref}`units-scaling`. We define the potentials as fields in volts, of a
# typical size of a tenth of a volt:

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

# ## Three formulations of the model in two dimensions
#
# Below, we write the model three times, from the highest-level interface to
# the lowest: with the models of electrochemistry, with sumfem's generic
# components, and in plain UFL. At each level down, we write more of the
# equations ourselves and control more of them. All three give the same
# solution.
#
# (electrode-electrochemistry)=
# ### With the models of electrochemistry
#
# {py:mod}`sumfem.electrochemistry` holds the models of electrochemistry. They
# share the parameters of an {py:class}`~sumfem.electrochemistry.Electrolyte`:
# Faraday's constant $F$, the gas constant $R$ and the temperature $T$, with
# their units. We resolve no ions, so the electrolyte conducts with the
# effective conductivity $\kappa$ alone.
#
# We write the model as a sum of components, each of which adds one or more
# terms of {eq}`electrode` and {eq}`electrode-currents`. We give each component
# a name. The name identifies the component in messages and prefixes the
# parameters it creates:
#
# - {py:class}`Conduction <sumfem.models.Conduction>` is the Ohmic
#   conduction term of each equation of {eq}`electrode`. It takes the
#   potential and the conductivity. Unless given the markers of cells, it
#   acts on the whole domain.
# - {py:class}`~sumfem.electrochemistry.ExchangeCurrentButlerVolmer` is the
#   reaction. It takes the potentials of the solid and of the electrolyte,
#   and the electrolyte. It adds the current $a\, i(\eta)$ to the equation
#   of the solid and subtracts it from that of the electrolyte, so the total
#   current is conserved. Its exchange current density, equilibrium
#   potential, transfer coefficients and specific area are keyword
#   arguments.
# - {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>` is the applied
#   current of {eq}`electrode-currents`. It takes the potential and the
#   current that enters through the boundary per unit area: $j$ into the
#   solid on the current collector, and $-j$ into the electrolyte on the
#   membrane. Its markers name where it acts.
#
# {ref}`The formulation in plain UFL <electrode-ufl>` writes out the weak form
# that these components assemble.
#
# We take the conductions and the applied currents from the generic components
# of {py:mod}`sumfem.models`. Only the reaction is a model of electrochemistry:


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

# We check the units, scale the equations and solve the model:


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

# The reaction carries all of the applied current. Per unit depth out of the
# plane, its integral over the electrode therefore equals $jH$, where $H$ is
# the height of the current collector:

# +
reacted = disc.assemble_scalar(reaction.source() * domain.dx())
applied = parameters["j"].default_si * height
print(f"Reacted over applied current: {reacted / applied}")
assert np.isclose(reacted, applied, rtol=1e-8)
# -

# The geometry, the coefficients and the boundary conditions are uniform in
# $y$. The overpotential therefore varies across the electrode alone. We gather
# it from all processes with {py:func}`gather_grid
# <sumfem.plotting.gather_grid>` and plot it with
# [PyVista](https://pyvista.org):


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

# We prescribe only currents, and the potentials enter the reaction only
# through their difference. Both potentials are therefore determined only up to
# the same constant. Their difference is unique, so we compare the formulations
# below by it:


# +
def potential_difference(disc: discrete.Discretization) -> np.ndarray:
    return disc.function(phi_e_field).x.array - disc.function(phi_l_field).x.array


def relative_difference(disc: discrete.Discretization, reference: np.ndarray) -> float:
    difference = np.abs(potential_difference(disc) - reference).max()
    return difference / np.abs(reference).max()


reference_difference = potential_difference(disc)
# -

# (electrode-generic)=
# ### With sumfem's generic components
#
# Without the models of electrochemistry, we define $F$, $R$ and $T$ as
# parameters of their own. For $F$ and $R$, we take the exact constants
# {py:data}`FARADAY <sumfem.symbolic.FARADAY>` and {py:data}`GAS_CONSTANT
# <sumfem.symbolic.GAS_CONSTANT>` in SI units. For $T$, we take the room
# temperature, the default of the electrolyte above:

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

# We then add the reaction to each equation of {eq}`electrode` as a source. We
# compute its current density with {py:func}`butler_volmer
# <sumfem.models.butler_volmer>`, which takes the overpotential over the
# thermal voltage $R T / F$. By default, its transfer coefficients are
# symmetric:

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
# ### With plain UFL
#
# We write the weak form of {eq}`electrode` and {eq}`electrode-currents` in
# plain UFL, as in a UFL file of DOLFINx, without the components of sumfem. We
# use a mesh of the same cells, with the boundary markers 1 and 2 for the
# current collector and the membrane:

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

# We turn this form into a residual of sumfem with {py:class}`UFLResidual
# <sumfem.symbolic.UFLResidual>`, as introduced in
# {doc}`../../docs/getting_started/01_poisson_in_ufl`. We map the coefficients
# to the potentials, and the constants to the parameters above. We map the UFL
# mesh to the domain, and the boundary markers 1 and 2 to the current collector
# and the membrane:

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

# ## The same model in one and three dimensions
#
# The components do not depend on the dimension of the mesh. We therefore
# reuse `electrode` unchanged on an interval and on a box, and check the
# current balance on each.
#
# ### On an interval
#
# We solve the problem across an electrode of a given width. We mesh it as an
# interval of a given number of cells, and mark it with a tolerance as above.
# We return the overpotential and the current that reacts, so that we can check
# the solution:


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

# ### On a box
#
# We mesh a box with hexahedra, finely across the electrode and coarsely along
# it, where the solution is constant. Again, the reaction carries the applied
# current, which passes through the current collector of area $H^2$:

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
# ## Reduction to one equation for the overpotential
#
# With constant conductivities and equilibrium potential, we can eliminate the
# two potentials. We divide each equation of {eq}`electrode` by its
# conductivity and subtract them, which gives one equation for the
# overpotential,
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
# a nonlinear reaction-diffusion equation. It keeps the Butler-Volmer kinetics
# but needs no model of electrochemistry. As in {ref}`electrode-generic`, we
# write it on the rectangle with the generic components {py:class}`Diffusion
# <sumfem.models.Diffusion>`, {py:class}`Source <sumfem.models.Source>` and
# {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>`, and the parameters
# $F$, $R$ and $T$ defined there. By integrating the reaction, we check that it
# carries the applied current here too:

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

# (electrode-verification)=
# ## Verification against a one-dimensional reference
#
# The solution depends on $x$ alone. Across the electrode, the current density
# $i_l$ of the electrolyte grows in magnitude from zero at the current
# collector to $j$ at the membrane. With constant conductivities, the
# overpotential and $i_l$ solve
#
# $$
# \begin{aligned}
#   \eta' &= \frac{i_l - j}{\sigma} + \frac{i_l}{\kappa}, \\
#   i_l' &= a\, i(\eta), \quad i_l(0) = 0, \quad i_l(W) = j,
# \end{aligned}
# $$ (electrode-reduced)
#
# a boundary value problem. We solve it with
# {py:func}`scipy.integrate.solve_bvp`, with the values of the parameters and
# of the electrolyte in SI. The solver starts from a mesh of the given points.
# It refines the mesh until the residual is below the tolerance, and stops with
# an error past the given number of nodes:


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

# We choose the tolerance far below the errors of the finite elements, so the
# reference is exact for the comparison. The solution varies most in a reaction
# layer at the membrane, which the solver resolves by refining. To leave it
# room, we start from points as fine as the finite elements, and set the limit
# of nodes far above what the refinement needs:

reference = reference_solution(
    parameters,
    electrolyte,
    np.linspace(0, width, 100),
    tolerance=1e-9,
    max_nodes=100_000,
)

# We compare each solution with the reference on a line across the middle of
# its electrode, from the current collector to the membrane. We measure the
# error as the root mean square of the difference, over the largest magnitude
# of the reference overpotential, sampled at uniformly spaced points. We
# interpolate the solution on the line with its own degree, at a number of
# points that resolves it:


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

# Across the electrode, we plot the solution in one dimension and the
# reference:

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
# ### Convergence under mesh refinement
#
# For a smooth solution, Lagrange elements of degree $p$ converge at order $p +
# 1$ in the $L^2$ norm as the cell size $h$ is refined, see Chapter 0 of
# {cite}`BrennerScott2008`. Halving the cell size then divides the error by
# $2^{p+1}$, so the observed rate
#
# $$
# r = \log_2 \frac{e_h}{e_{h/2}}
# $$ (convergence-rate)
#
# approaches $p + 1$. On the line above, the fixed points would limit the error
# under refinement. We therefore compare the solution with the reference in the
# relative $L^2$ norm over the whole interval. We interpolate the reference in
# a degree above that of the solution, so that its interpolation error falls
# faster than the error measured:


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

# We refine the interval twice from a coarse mesh, for the degrees one to
# three. Already the coarsest mesh resolves the reaction layer at the membrane,
# and the finest keeps the error far above the tolerance of the reference. On
# every refinement, the rate {eq}`convergence-rate` exceeds $p + 1/2$:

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

# For each degree, the rates approach $p + 1$.
#
# ### Reaction layers in a thicker electrode
#
# Because the electrolyte conducts less than the solid, most of the reaction in
# a thicker electrode takes place in a layer at the membrane. A weaker layer
# forms at the current collector, where the current passes between the solid
# and the collector. Between the layers, the overpotential is nearly uniform.
# The coefficients and the kinetics, not the electrode, set the thickness of
# the layers, the penetration depth of the reaction. The thicker the electrode,
# the smaller the part of it they take.
#
# We solve the problem on a thicker electrode with the same components, from
# the same initial guess. With the same number of cells across, few cells would
# fall in the layers, so we use more. We start the reference from points across
# the thicker electrode:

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

# Here, we skip the check of the current balance. The integral of the reaction
# over the steep layer needs a higher quadrature degree than the default
# estimate gives. Across the thick electrode, we plot the overpotential and its
# reaction layers:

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
