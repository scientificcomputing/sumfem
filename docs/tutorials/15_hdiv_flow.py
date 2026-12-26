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

# # Divergence-free flow in H(div)
#
# This tutorial illustrates how to:
#
# - Discretize the velocity of a flow with Brezzi–Douglas–Marini elements
#   {cite}`BrezziDouglasMarini1985`, whose discrete velocity is free of
#   divergence
# - Add the facet terms of the viscous stress with the interior penalty and
#   Nitsche models of {doc}`../high_peclet/02_weighted_averages`
# - Compare the method with Taylor–Hood elements {cite}`TaylorHood1973` on a
#   manufactured solution
# - Show that its velocity, unlike the Taylor–Hood velocity, does not change
#   with a force that changes only the pressure
#
# ## Flow through a porous medium with inertia
#
# The flow fills the unit square $\Omega$. The superficial velocity
# $\mathbf{u}$ and the pressure $p$ satisfy the Brinkman–Forchheimer
# equations of {py:class}`BrinkmanForchheimer
# <sumfem.models.BrinkmanForchheimer>` {cite}`Barzegari2026,Yoon2025`, with
# the porosity $\varepsilon$, the permeability $\kappa$, the viscosity $\mu$,
# the density $\rho$ and the inertial drag coefficient $\beta$. In the pores,
# the viscosity and the density of the convection take the effective values
#
# $$
# \begin{aligned}
#   \mu_e &= \frac{\mu}{\varepsilon}, \\
#   \rho_e &= \frac{\rho}{\varepsilon^2}.
# \end{aligned}
# $$ (hdiv-effective)
#
# The viscous term is the divergence of the stress, which is a viscous flux
# in the sense of {doc}`../high_peclet/02_weighted_averages`:
#
# $$
# \begin{aligned}
#   \mathbf{F}(\mathbf{u}, \nabla \mathbf{u})
#     &= 2 \mu_e\, \boldsymbol{\epsilon}(\mathbf{u}) - p \mathbf{I}, \\
#   \boldsymbol{\epsilon}(\mathbf{u})
#     &= \frac{1}{2} \left( \nabla \mathbf{u} + \nabla \mathbf{u}^\top
#     \right).
# \end{aligned}
# $$ (hdiv-stress)
#
# With a force $\mathbf{f}$ and the boundary value $\mathbf{g}$, the momentum
# and mass balances are
#
# $$
# \begin{aligned}
#   -\nabla \cdot \mathbf{F}(\mathbf{u}, \nabla \mathbf{u})
#     + \rho_e (\nabla \mathbf{u}) \mathbf{u}
#     + \frac{\mu}{\kappa} \mathbf{u}
#     + \rho \beta |\mathbf{u}| \mathbf{u} &= \mathbf{f}
#     &&\text{in } \Omega, \\
#   \nabla \cdot \mathbf{u} &= 0 &&\text{in } \Omega, \\
#   \mathbf{u} &= \mathbf{g} &&\text{on } \partial\Omega.
# \end{aligned}
# $$ (hdiv-strong)
#
# The modules that are used are imported:

# +
from mpi4py import MPI

import dolfinx.mesh
import matplotlib.pyplot as plt
import numpy as np
import ufl

from sumfem import discrete, models, solvers, symbolic
from sumfem.post_processing import NormType, integrate, norm

# -

# The manufactured velocity is free of divergence. The pressure has an
# amplitude $A$, a parameter, so that we can strengthen it later without
# changing the velocity:
#
# $$
# \begin{aligned}
#   \mathbf{u}_e &= \begin{pmatrix} \sin(\pi x) \\
#     -\pi y \cos(\pi x) \end{pmatrix}, \\
#   p_e &= A \sin(\pi x) \cos(\pi y).
# \end{aligned}
# $$ (hdiv-exact)


# +
def create_exact_flow(x, amplitude):
    """Create the manufactured velocity and pressure.

    Args:
        x: The spatial coordinates.
        amplitude: The amplitude ``A`` of the pressure.

    Returns:
        The velocity, free of divergence, and the pressure.
    """
    velocity = ufl.as_vector(
        (ufl.sin(ufl.pi * x[0]), -ufl.pi * x[1] * ufl.cos(ufl.pi * x[0]))
    )
    pressure = amplitude * ufl.sin(ufl.pi * x[0]) * ufl.cos(ufl.pi * x[1])
    return velocity, pressure


# -

# The coefficients are of order one, except the permeability, so that the
# drag of the medium matters:

domain = symbolic.Domain("square", "triangle")
amplitude = symbolic.Parameter("amplitude", domain, default=1.0)
porosity, permeability, forchheimer = 0.2, 1e-2, 5.0
viscosity, density = 1.0, 1.0
mu_e = viscosity / porosity
rho_e = density / porosity**2
u_e, p_e = create_exact_flow(ufl.SpatialCoordinate(domain), amplitude)

# The force is the left-hand side of {eq}`hdiv-strong` at the manufactured
# solution, and the boundary value is the manufactured velocity,
# $\mathbf{g} = \mathbf{u}_e$:

stress = 2 * mu_e * ufl.sym(ufl.grad(u_e)) - p_e * ufl.Identity(2)
force = (
    -ufl.div(stress)
    + rho_e * ufl.grad(u_e) * u_e
    + viscosity / permeability * u_e
    + density * forchheimer * ufl.sqrt(ufl.dot(u_e, u_e)) * u_e
)

# ## Taylor–Hood elements need only the cell terms
#
# We multiply the momentum balance by a test function $\mathbf{w}$ and the
# mass balance by a test function $q$, and integrate the stress by parts.
# For continuous velocities, the boundary value is imposed strongly, so the
# test functions vanish on the boundary, and the integration leaves no
# facet terms:
#
# $$
# \begin{aligned}
#   a_\mathcal{K}(\mathbf{u}, p; \mathbf{w}, q) &= \sum_{K \in \mathcal{K}}
#     \int_K \mathbf{F}(\mathbf{u}, \nabla \mathbf{u}) : \nabla \mathbf{w}
#     - q\, \nabla \cdot \mathbf{u} \,\mathrm{d}x \\
#   &\quad + \sum_{K \in \mathcal{K}} \int_K \left( \rho_e (\nabla \mathbf{u})
#     \mathbf{u} + \frac{\mu}{\kappa} \mathbf{u} + \rho \beta |\mathbf{u}|
#     \mathbf{u} - \mathbf{f} \right) \cdot \mathbf{w} \,\mathrm{d}x.
# \end{aligned}
# $$ (hdiv-cells)
#
# A {py:class}`BrinkmanForchheimer <sumfem.models.BrinkmanForchheimer>` flow
# and a {py:class}`Source <sumfem.models.Source>` for the force give
# $a_\mathcal{K}$:


# +
def create_flow(velocity_element, pressure_element):
    """Create the velocity, the pressure, the flow and the force.

    Args:
        velocity_element: The element of the velocity.
        pressure_element: The element of the pressure.

    Returns:
        The velocity, the pressure, the flow and the force.
    """
    u = symbolic.Field("u", domain, velocity_element)
    p = symbolic.Field("p", domain, pressure_element)
    flow = models.BrinkmanForchheimer(
        "flow", u, p, porosity, permeability, forchheimer, viscosity, density
    )
    return u, p, flow, models.Source("force", u, force)


# -

# We take the lowest-order Taylor–Hood pair, $\mathbb{P}_2$–$\mathbb{P}_1$:
# continuous velocities of degree two and continuous pressures of degree one.
# Its velocity is free of divergence only in the weak sense, against the
# continuous pressures:

u_th, p_th, flow_th, force_th = create_flow(("Lagrange", 2, (2,)), ("Lagrange", 1))
taylor_hood = flow_th + force_th

# ## Brezzi–Douglas–Marini velocities are free of divergence
#
# The Brezzi–Douglas–Marini space of degree $k$ holds the vector polynomials
# of degree $k$ in each cell whose normal component is continuous across the
# facets {cite}`BrezziDouglasMarini1985`. We pair it with discontinuous
# pressures of degree $k - 1$ {cite}`John2017` (Section 4.4):
#
# $$
# \begin{aligned}
#   V_h &= \left\{ \mathbf{w} \in H(\mathrm{div}, \Omega) :
#     \mathbf{w}|_K \in \mathbb{P}_k(K)^2
#     \text{ for all } K \in \mathcal{K} \right\}, \\
#   Q_h &= \left\{ q \in L^2(\Omega) : q|_K \in \mathbb{P}_{k-1}(K)
#     \text{ for all } K \in \mathcal{K} \right\}.
# \end{aligned}
# $$ (hdiv-spaces)
#
# The spaces $V_h$ and $Q_h$ are the last two spaces of a discrete
# [de Rham complex](https://defelement.org/de-rham.html)
# {cite}`John2017` (Section 4.3), {cite}`Scroggs2026` (Section 2.2), so the
# divergence maps $V_h$ into $Q_h$. The mass balance therefore holds for the
# test function $q = \nabla \cdot \mathbf{u}_h$, and the divergence vanishes
# pointwise:
#
# $$
# \begin{aligned}
#   \nabla \cdot \mathbf{u}_h &= 0 \text{ in } \Omega.
# \end{aligned}
# $$ (hdiv-free)
#
# The tangential component may jump. The interior penalty terms of
# {doc}`../high_peclet/02_weighted_averages` enforce its continuity weakly,
# with the stress {eq}`hdiv-stress` as the flux. The stress is linear in the
# gradient and symmetric, so by
# {eq}`weighted-test-flux-symmetric` the symmetric terms test the jumps with
#
# $$
# \begin{aligned}
#   \mathcal{G}(\mathbf{v}) &= 2 \mu_e\, \boldsymbol{\epsilon}(\mathbf{w}).
# \end{aligned}
# $$ (hdiv-test-flux)
#
# The facet terms of the viscous term are the consistency, symmetry and
# penalty terms of {cite}`John2017` (Eq. (4.20)). With the vector jumps
# $[\![\mathbf{u}]\!]$ and the weights {eq}`weighted-weights` of $\mu_e$,
# they are
#
# $$
# \begin{aligned}
#   a_I(\mathbf{u}, \mathbf{w}) &= \sum_{F \in \mathcal{F}_I} \int_F
#     \frac{\alpha \gamma}{h_F}\, [\![\mathbf{u}]\!] \cdot [\![\mathbf{w}]\!]
#     - \{\mathbf{F}(\mathbf{u}, \nabla \mathbf{u})\}_\omega \mathbf{n}
#     \cdot [\![\mathbf{w}]\!]
#     - \{\mathcal{G}(\mathbf{u})\}_\omega \mathbf{n} \cdot [\![\mathbf{u}]\!]
#     \,\mathrm{d}s, \\
#   a_B(\mathbf{u}, \mathbf{w}) &= \sum_{F \in \mathcal{F}_B} \int_F
#     \frac{\alpha \mu_e}{h_F}\, (\mathbf{u} - \mathbf{g}) \cdot \mathbf{w}
#     - \mathbf{F}(\mathbf{u}, \nabla \mathbf{u}) \mathbf{n} \cdot \mathbf{w}
#     - \mathcal{G}(\mathbf{g}) \mathbf{n} \cdot (\mathbf{u} - \mathbf{g})
#     \,\mathrm{d}s.
# \end{aligned}
# $$ (hdiv-viscous-facets)
#
# The pressure enters only the consistency terms. On an interior facet, the
# part $-p\mathbf{I}$ of the flux tests the jump of the normal component of
# $\mathbf{w}$, which is continuous in $V_h$:
#
# $$
# \begin{aligned}
#   \{p \mathbf{I}\}_\omega \mathbf{n} \cdot [\![\mathbf{w}]\!]
#   &= \{p\}_\omega [\![\mathbf{w} \cdot \mathbf{n}]\!] = 0.
# \end{aligned}
# $$ (hdiv-pressure-interior)
#
# On the boundary, the normal component of the velocity is imposed strongly,
# so the test functions have none:
#
# $$
# \begin{aligned}
#   p \mathbf{I} \mathbf{n} \cdot \mathbf{w}
#   &= p\, \mathbf{w} \cdot \mathbf{n} = 0.
# \end{aligned}
# $$ (hdiv-pressure-boundary)
#
# Nitsche's method therefore imposes only the tangential component of the
# boundary value.
#
# The exact velocity has no jumps, so the cell term of the convection is
# consistent without facet terms. The weighted interior penalty and Nitsche
# models take the stress, the flow's `viscous_flux`, as their flux:


# +
def create_hdiv_facets(u, flow, penalty):
    """Create the facet terms of the viscous term.

    Args:
        u: The velocity, of a Brezzi–Douglas–Marini element.
        flow: The flow, whose stress is the viscous flux.
        penalty: The penalty constant ``alpha``.

    Returns:
        The sum of the interior penalty and Nitsche's method.
    """
    flux = flow.viscous_flux
    return models.WeightedInteriorPenalty(
        "interior_viscous", u, mu_e, penalty, flux=flux
    ) + models.NitscheDirichlet("wall_viscous", u, mu_e, u_e, penalty, flux=flux)


# -

# As in {doc}`../high_peclet/02_weighted_averages`, the penalty constant
# grows with the square of the degree:

degree = 2
u_bdm, p_bdm, flow_bdm, force_bdm = create_flow(("BDM", degree), ("DG", degree - 1))
hdiv = flow_bdm + force_bdm + create_hdiv_facets(u_bdm, flow_bdm, 10.0 * degree**2)

# ## Both methods solve the same problem
#
# The pressure is unique only up to a constant, and the linear solver,
# MUMPS, finds the null pivot of that constant. For the discontinuous
# pressure on coarse meshes, the workspace that MUMPS estimates falls short,
# so we give it room with its control parameter `ICNTL(14)`, the increase of
# the estimate in percent. Both methods use the same options.

options = {"mat_mumps_icntl_14": 100}

# We mark the whole boundary and impose the exact velocity on it with a
# Dirichlet condition. For Taylor–Hood elements, the condition fixes the whole
# velocity. For Brezzi–Douglas–Marini elements, the degrees of freedom on a
# boundary facet are moments of the normal component, so the condition fixes
# only that component. Nitsche's method imposes the tangential component. To
# compare the pressures, we shift each discrete pressure so that its mean
# equals the mean of the exact pressure:


# +
def create_marked_square(n):
    """Create the unit square of triangles with its boundary marked.

    Args:
        n: The number of cells in each direction.

    Returns:
        The mesh data, with the boundary marked ``"Boundary"``.
    """
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, n, n)
    return discrete.MeshData.from_locators(
        mesh, {1: {"Boundary": lambda x: np.full(x.shape[1], True)}}, boundary=True
    )


def solve_flow(model, u, p, marked, pressure_amplitude):
    """Solve a flow and measure its errors.

    Args:
        model: The model of the flow.
        u: The velocity.
        p: The pressure.
        marked: The mesh data, with the boundary marked ``"Boundary"``.
        pressure_amplitude: The amplitude ``A`` of the exact pressure.

    Returns:
        The L2 errors of the velocity and of the shifted pressure, and the
        H(div) error of the velocity.
    """
    disc = discrete.discretize([model], discrete.DomainMaps({domain: marked}))
    disc.set({amplitude: pressure_amplitude})
    bcs = [symbolic.DirichletBC(u, "Boundary", u_e)]
    solvers.Solver(disc[model], bcs, options).solve()
    u_h, p_h = disc.function(u), disc.function(p)
    x = ufl.SpatialCoordinate(marked.mesh)
    velocity, pressure = create_exact_flow(x, pressure_amplitude)
    shift = (integrate(p_h) - integrate(pressure)) / integrate(1.0, marked.mesh)
    return (
        norm(u_h - velocity, NormType.L2),
        norm(p_h - shift - pressure, NormType.L2),
        norm(u_h - velocity, NormType.Hdiv),
    )


# -

# ## The $L^2$ errors converge at the same rates
#
# We solve both methods on a sequence of meshes, each with half the cell
# size of the one before:

methods = {
    "Taylor–Hood": (taylor_hood, u_th, p_th),
    "Brezzi–Douglas–Marini": (hdiv, u_bdm, p_bdm),
}
sizes = (8, 16, 32)
errors = {label: np.zeros((len(sizes), 3)) for label in methods}
for i, n in enumerate(sizes):
    marked = create_marked_square(n)
    for label, (model, u, p) in methods.items():
        errors[label][i] = solve_flow(model, u, p, marked, 1.0)

# The rate between two meshes is the base-two logarithm of the ratio of
# their errors:

for label, rows in errors.items():
    rates = np.log2(rows[:-1] / rows[1:])
    print(label)
    for n, row in zip(sizes, rows):
        print(
            f"  n = {n:2d}: velocity {row[0]:.2e}, pressure {row[1]:.2e}, "
            f"velocity in H(div) {row[2]:.2e}"
        )
    print(
        f"  rates of the finest pair: velocity {rates[-1, 0]:.2f}, "
        f"pressure {rates[-1, 1]:.2f}, velocity in H(div) {rates[-1, 2]:.2f}"
    )

# In the $L^2$ norm, both velocities converge at the optimal order $k + 1$,
# and both pressures at least at the optimal order $k$, so the facet terms are
# consistent with the cell terms. The error in the $H(\mathrm{div})$ norm adds
# the error of the divergence to the $L^2$ error. The exact velocity is free
# of divergence, so this addition is the divergence of the discrete velocity.
# For Taylor–Hood elements, the divergence dominates the error and converges
# one order slower. For Brezzi–Douglas–Marini elements, the two errors agree,
# because the divergence vanishes, as {eq}`hdiv-free` predicts. On these
# meshes, the pressure of the Brezzi–Douglas–Marini elements is the less
# accurate of the two.
#
# ## A divergence-free velocity ignores gradient forces
#
# The pressure enters {eq}`hdiv-strong` only through the stress
# {eq}`hdiv-stress`, which adds the term $\nabla p$ to the momentum balance.
# If $(\mathbf{u}, p)$ solves {eq}`hdiv-strong` with the force $\mathbf{f}$,
# then $(\mathbf{u}, p + \varphi)$ solves it with the force
# $\mathbf{f} + \nabla \varphi$. A gradient force therefore changes only the
# pressure {cite}`John2017` (Eq. (1.4)). Raising the amplitude $A$ of
# {eq}`hdiv-exact` by $\delta$ adds such a force, with
# $\varphi = \delta \sin(\pi x) \cos(\pi y)$, through the term $\nabla p_e$ of
# the force. A divergence-free velocity is blind to it. For a test function
# $\mathbf{w}$ in $H(\mathrm{div}, \Omega)$ with $\nabla \cdot \mathbf{w} = 0$
# and $\mathbf{w} \cdot \mathbf{n} = 0$ on $\partial\Omega$, integration by
# parts gives
#
# $$
# \begin{aligned}
#   \int_\Omega \nabla \varphi \cdot \mathbf{w} \,\mathrm{d}x
#   &= -\int_\Omega \varphi\, \nabla \cdot \mathbf{w} \,\mathrm{d}x
#     + \int_{\partial\Omega} \varphi\, \mathbf{w} \cdot \mathbf{n}
#     \,\mathrm{d}s = 0.
# \end{aligned}
# $$ (hdiv-gradient-orthogonal)
#
# The Brezzi–Douglas–Marini test functions that satisfy the discrete mass
# balance are free of divergence by {eq}`hdiv-free`, so the force drops out
# of the momentum balance. Taylor–Hood test functions that satisfy it may
# have a divergence, so the force enters.
#
# We raise the amplitude on one mesh and measure the velocity errors:

amplitudes = np.logspace(0, 4, 5)
marked = create_marked_square(16)
velocity_errors = {
    label: [solve_flow(model, u, p, marked, a)[0] for a in amplitudes]
    for label, (model, u, p) in methods.items()
}

# The velocity error of the Taylor–Hood elements grows with the amplitude,
# while that of the Brezzi–Douglas–Marini elements does not change:

fig, ax = plt.subplots(figsize=(6, 4))
for (label, values), marker in zip(velocity_errors.items(), ("o", "s")):
    ax.loglog(amplitudes, values, marker=marker, label=label)
ax.set_xlabel("Amplitude $A$ of the pressure")
ax.set_ylabel(r"$\|\mathbf{u}_h - \mathbf{u}_e\|_{L^2}$")
ax.set_title("Velocity error under a gradient force")
ax.legend()
ax.grid(True, which="major", alpha=0.3)
plt.show()

# For a strong gradient force, the Brezzi–Douglas–Marini velocity is
# therefore the more accurate, although its pressure was the less accurate
# for the weak force above.

# ## References
#
# ```{bibliography}
# :filter: docname in docnames
# ```
