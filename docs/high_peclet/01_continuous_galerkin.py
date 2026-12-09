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

# # Continuous Galerkin
#
# This part solves an advection-diffusion-reaction problem whose flow
# dominates its diffusion, and whose diffusivity jumps across an interface.
# We state the problem and a test problem with a known solution, and show
# that the standard continuous Galerkin method oscillates through the whole
# domain where the mesh does not resolve the boundary layer of the solution.
# {doc}`02_weighted_averages`, {doc}`03_two_point_fluxes` and
# {doc}`04_hybrid_finite_volumes` derive methods that keep the error in the
# layer, and {doc}`05_comparison` compares them.
#
# ## The advection-diffusion-reaction problem
#
# We consider the advection-diffusion-reaction equation on a bounded
# polyhedral domain $\Omega \subset \mathbb{R}^d$, $d \in \{1, 2, 3\}$: find
# $u \in H^1(\Omega)$ such that
#
# $$
# \begin{aligned}
#   -\nabla \cdot (\kappa \nabla u) + \boldsymbol{\beta} \cdot \nabla u
#     + \mu u &= f \text{ in } \Omega, \\
#   u &= g \text{ on } \partial \Omega,
# \end{aligned}
# $$ (galerkin-problem)
#
# where
#
# - $\kappa \in L^\infty(\Omega)$ is the diffusivity, constant on each part
#   $\Omega_i$ of a partition of $\Omega$,
# - $\boldsymbol{\beta} \in W^{1,\infty}(\Omega)^d$ is the flow,
# - $\mu \in L^\infty(\Omega)$ is the reaction coefficient,
# - $f \in L^2(\Omega)$ is the source,
# - $g \in H^{1/2}(\partial\Omega)$ is the boundary value, the trace of a
#   function of $H^1(\Omega)$.
#
# The problem is well posed if the diffusivity is positive and the reaction
# outweighs half the divergence of the flow, as assumed in eq. (2.6) of
# Section 2.1.1 of Di Pietro and Ern {footcite}`DiPietro2012`: there is a
# $\mu_0 > 0$ such that
#
# $$
# \begin{aligned}
#   \kappa|_{\Omega_i} &= \kappa_i > 0, \\
#   \mu - \tfrac{1}{2} \nabla \cdot \boldsymbol{\beta}
#     &\geq \mu_0 \text{ a.e. in } \Omega.
# \end{aligned}
# $$ (galerkin-assumptions)
#
# The modules that are used are imported:

# +
import logging

from mpi4py import MPI

import dolfinx.mesh
import matplotlib.pyplot as plt
import numpy as np
import sympy.physics.units as syu
import ufl
from myst_nb import glue

from sumfem import discrete, models, solvers, symbolic
from sumfem.post_processing import evaluate_over_line, norm

# -

# (galerkin-method)=
# ## The continuous Galerkin method has no upwinding
#
# The continuous Galerkin method seeks $u$ in the continuous Lagrange
# elements $V_h$ of degree $k$, and tests with the functions $w \in V_{h,0}$
# of $V_h$ that vanish on the boundary. We multiply {eq}`galerkin-problem` by
# $w$, integrate over $\Omega$, and integrate the diffusion by parts, where
# the boundary term vanishes with $w$:
#
# $$
# \begin{aligned}
#   a(u, w) &= \int_\Omega \kappa \nabla u \cdot \nabla w
#     + \left( \boldsymbol{\beta} \cdot \nabla u + \mu u - f \right) w
#     \,\mathrm{d}x.
# \end{aligned}
# $$ (galerkin-weak-form)
#
# The method finds $u \in V_h$, with $u = g$ at the degrees of freedom on
# the boundary, such that
#
# $$
# \begin{aligned}
#   a(u, w) &= 0 \text{ for all } w \in V_{h,0}.
# \end{aligned}
# $$ (galerkin-discrete)
#
# The flow enters only in strong form, so the method has no upwinding.
#
# Each term of $a$ is a model of sumfem:
# {py:class}`Diffusion <sumfem.models.Diffusion>`, the flow in
# {py:class}`ConvectiveAdvection <sumfem.models.ConvectiveAdvection>`, the
# reaction as the decay of $u$ in a
# {py:class}`Reaction <sumfem.models.Reaction>`, and a
# {py:class}`Source <sumfem.models.Source>`. The models integrate over the
# whole domain, cell by cell, and know nothing of the discretization. Their
# sum is the model of the equation of {eq}`galerkin-problem`:


# +
def create_advection_diffusion_reaction(u, kappa, beta, mu, f):
    """Create the model of the advection-diffusion-reaction equation.

    Args:
        u: The unknown.
        kappa: The diffusivity.
        beta: The velocity of the flow.
        mu: The reaction coefficient.
        f: The source.

    Returns:
        The sum of the models of the diffusion, the flow, the reaction and
        the source.
    """
    return (
        models.Diffusion("diffusion", u, kappa)
        + models.ConvectiveAdvection("flow", u, beta)
        + models.Reaction("reaction", {u: 1}, {}, forward_rate=mu)
        + models.Source("source", u, f)
    )


# -

# The continuous Galerkin method is this model, with the boundary condition:


# +
def create_continuous_galerkin_problem(u, kappa, beta, mu, f, g):
    """Create the model of the continuous Galerkin method and its condition.

    Args:
        u: The unknown, of a continuous element.
        kappa: The diffusivity.
        beta: The velocity of the flow.
        mu: The reaction coefficient.
        f: The source.
        g: The boundary value.

    Returns:
        The model of the equation, and the condition u = g on the boundary.
    """
    model = create_advection_diffusion_reaction(u, kappa, beta, mu, f)
    return model, [symbolic.DirichletBC(u, "Boundary", g)]


# -

# ## The test problem with a boundary layer
#
# On the unit square, the flow $\boldsymbol{\beta} = (0, b)$ is constant, so
# a reaction coefficient $\mu > 0$ satisfies {eq}`galerkin-assumptions` with
# $\mu_0 = \mu$. The diffusivity is $\kappa_L$ on the left half and
# $\kappa_R$ on the right half. We set the data in SI units:

kappa_left, reaction = 0.1, 0.1
kappa_right = 0.1 * kappa_left
speeds = {"slow": 0.1, "fast": 1000.0}

# The data carry units for the dimensional analysis below, as in
# {doc}`../tutorials/03_units`. The diffusivity is constant in each cell, so
# we make it a
# {py:class}`KnownCoefficient <sumfem.symbolic.KnownCoefficient>` of degree
# zero, whose values we set after discretization:

m, s = syu.meter, syu.second
domain = symbolic.Domain("square", "triangle")
kappa = symbolic.KnownCoefficient(
    "kappa", domain, ("DG", 0), unit=m**2 / s, scale=kappa_right
)
mu = symbolic.Parameter("mu", domain, default=reaction, unit=1 / s)
x = ufl.SpatialCoordinate(domain)

# ### The manufactured solution has a layer at the outflow
#
# The manufactured solution has a boundary layer at the outflow $y = 1$, of
# the width $\ell$ that the flow and the diffusion give it on each half:
#
# $$
# \begin{aligned}
#   \ell &= \frac{\kappa}{b}, \\
#   u &= \cos^2(\pi x) \left( 1 - e^{(y - 1)/\ell} \right)
#     + \frac{\kappa_L}{2 \kappa} \cos(\pi x) \sin(\pi y).
# \end{aligned}
# $$ (jump-solution)
#
# We write it as a function of the coordinates, the diffusivity and the
# speed, in UFL for the models and the error, or in NumPy for the figures:


# +
def create_exact_solution(x, kappa, speed, module=ufl):
    """Create the manufactured solution, with the layer of the flow on each half.

    Args:
        x: The spatial coordinates.
        kappa: The diffusivity.
        speed: The speed of the flow.
        module: The module of the functions, ``ufl`` or ``numpy``.

    Returns:
        The solution.
    """
    layer = 1 - module.exp((x[1] - 1) * speed / kappa)
    smooth = kappa_left / (2 * kappa) * module.sin(module.pi * x[1])
    return module.cos(module.pi * x[0]) * (
        module.cos(module.pi * x[0]) * layer + smooth
    )


# -

# We plot its layer on each half, and its values along a horizontal line
# through the jump, at the slow flow:

# + tags=["hide-input"]
if MPI.COMM_WORLD.rank == 0:
    grid = np.linspace(0.0, 1.0, 401)
    fig, (layers, line) = plt.subplots(1, 2, figsize=(10, 4))
    for half, diffusivity in (("left", kappa_left), ("right", kappa_right)):
        width = diffusivity / speeds["slow"]
        layers.plot(grid, 1 - np.exp((grid - 1) / width), label=f"{half} half")
    layers.set(xlabel="$y$", ylabel=r"$1 - e^{(y - 1)/\ell}$")
    layers.legend()
    middle = np.full_like(grid, 0.5)
    halves = np.where(grid < 0.5, kappa_left, kappa_right)
    line.plot(grid, create_exact_solution((grid, middle), halves, speeds["slow"], np))
    line.axvline(0.5, color="k", linestyle="--")
    line.set(xlabel="$x$", ylabel="$u(x, 1/2)$")
    glue("jump-solution-plot", fig, display=False)
    plt.close(fig)
# -

# ```{glue:figure} jump-solution-plot
# :name: jump-solution-figure
#
# The manufactured solution {eq}`jump-solution` at the slow flow. Left: its
# layer at the outflow $y = 1$ solves
# $-\kappa\, \partial_y^2 v + b\, \partial_y v = 0$. Its width
# $\ell = \kappa / b$ is smaller on the right half, where the diffusivity is
# smaller, and shrinks as the flow speeds up. Right: $u$ is continuous across
# the jump, dashed, where its slope changes by the ratio of the
# diffusivities. The flux $\kappa\, \partial_x u$ is therefore continuous
# too, as for the solution of {eq}`galerkin-problem`: $\cos^2(\pi x)$
# vanishes with its derivative at $x = 1/2$, and $\cos(\pi x)$ vanishes
# there.
# ```
#
# The solution lies in $H^1(\Omega)$, as it is smooth on each half and
# continuous across the jump, so the boundary value $g$, its trace, lies in
# $H^{1/2}(\partial\Omega)$. The source $f$ follows from it in each cell,
# where the diffusivity is constant.
#
# ### The Péclet numbers of the problem and of the meshes
#
# For each speed, we create the flow, the exact solution, which is also the
# boundary value $g$, and the source.
# {py:func}`pi_groups <sumfem.symbolic.pi_groups>` then finds the
# dimensionless groups of the model of the equation, with the length scale
# and the diffusivity repeating, as in {doc}`../tutorials/03_units`. The
# flow is the speed times its direction, as ufl-units factorizes only scalar
# quantities:

# +
# ufl-units logs its analysis; the groups are printed here instead
logging.getLogger("ufl_units").setLevel(logging.ERROR)
flows, exacts, sources, peclets = {}, {}, {}, {}
for case, speed in speeds.items():
    b = symbolic.Parameter("b", domain, default=speed, unit=m / s)
    beta = flows[case] = b * ufl.as_vector((0.0, 1.0))
    exact = exacts[case] = create_exact_solution(x, kappa, b)
    sources[case] = (
        -ufl.div(kappa * ufl.grad(exact)) + ufl.dot(beta, ufl.grad(exact)) + mu * exact
    )
    u = symbolic.Field("u", domain, ("Lagrange", 1))
    system = symbolic.build_system(
        create_advection_diffusion_reaction(u, kappa, beta, mu, sources[case])
    )
    groups = symbolic.pi_groups(system, repeating=[domain, kappa])
    if MPI.COMM_WORLD.rank == 0:
        print(f"{case} flow:")
        for group in groups:
            print(f"  {group.expression} = {group.value:.3g}")
    # The Peclet number is the group with the speed
    peclets[case] = next(
        g.value for g in groups if "b" in {str(q) for q in g.expression.free_symbols}
    )
# -

# The group with the speed is the Péclet number $\mathrm{Pe}$ of the right
# half, whose diffusivity is the scale of $\kappa$. The mesh is not part of
# the symbolic problem. On a mesh with $n$ cells along each side, the mesh
# Péclet number $\mathrm{Pe}_n$ takes the side $L / n$ of a square in place
# of the length scale $L$, with the usual factor one half:
#
# $$
# \begin{aligned}
#   \mathrm{Pe} &= \frac{b L}{\kappa} = \frac{L}{\ell}, \\
#   \mathrm{Pe}_n &= \frac{\mathrm{Pe}}{2 n} = \frac{L}{2 n \ell}.
# \end{aligned}
# $$ (galerkin-peclet)
#
# We create unit squares of crossed triangles, each refined from the last.
# Each has an even number of cells along each side, so that the line between
# the halves lies on facets, and marks the whole boundary for the boundary
# condition:

# +
sizes = [16, 32, 64]
meshes = {}
for n in sizes:
    mesh = dolfinx.mesh.create_unit_square(
        MPI.COMM_WORLD, n, n, diagonal=dolfinx.mesh.DiagonalType.crossed
    )
    meshes[n] = discrete.MeshData.from_locators(
        mesh, {1: {"Boundary": lambda x: np.full(x.shape[1], True)}}, boundary=True
    )
# -

# ## Errors over the whole square and upstream of the layer
#
# We solve every method of this part on each mesh in the same way. We set the
# diffusivity by interpolating a conditional on the coordinates, which gives
# each cell the value of its half, as the mesh fits the halves. The
# conditional is only data for the known coefficient. On a facet between the
# halves, both sides would evaluate it at the same points, so it is well
# defined only in integrals over the cells. We measure the error of $u$ in
# the $L^2$ norm over the whole square, and over the region upstream of the
# layer, below a horizontal line that lies on facets of every mesh. The
# function prints the errors and their rates, and returns the solution on
# the coarsest mesh for a plot:

# +
kappa_of_halves = ufl.conditional(ufl.lt(x[0], 0.5), kappa_left, kappa_right)
known = {kappa: kappa_of_halves}
upstream_top = 0.75


def compute_errors(label, model, bcs, speed, meshes):
    """Solve on each mesh, print the errors and their rates, and return them.

    Args:
        label: The name of the method in the printout.
        model: The model of the method.
        bcs: Its boundary conditions.
        speed: The speed of the flow.
        meshes: The meshes, coarsest first.

    Returns:
        The errors over the whole square and upstream of the layer, a row per
        mesh, and the solution on the coarsest mesh.
    """
    errors, solutions = [], []
    for marked in meshes.values():
        maps = discrete.DomainMaps({domain: marked})
        disc = discrete.discretize([model, *bcs], maps)
        disc.set({c: value for c, value in known.items() if c in disc})
        solution = solvers.Solver(disc[model], bcs).solve()[0]
        y = ufl.SpatialCoordinate(marked.mesh)
        difference = solution - create_exact_solution(y, disc[kappa], speed)
        upstream = ufl.conditional(ufl.lt(y[1], upstream_top), 1.0, 0.0)
        errors.append([norm(difference), norm(upstream * difference)])
        solutions.append(solution)
    errors = np.array(errors)
    rates = np.round(np.log2(errors[:-1] / errors[1:]), 2)
    if MPI.COMM_WORLD.rank == 0:
        print(f"{label}:")
        for column, region in enumerate(("whole square", "upstream")):
            print(f"  {region}: errors {errors[:, column]}, rates {rates[:, column]}")
    return errors, solutions[0]


# -

# ## Continuous Galerkin converges at slow flow and oscillates at fast flow
#
# To see how the mesh Péclet number affects the method, we solve it for
# degrees one and two at both speeds, and print the mesh Péclet numbers
# {eq}`galerkin-peclet`:

# +
errors, coarsest = {}, {}
for case, speed in speeds.items():
    if MPI.COMM_WORLD.rank == 0:
        peclet = [peclets[case] / (2 * n) for n in sizes]
        print(f"{case} flow, mesh Peclet numbers {np.round(peclet, 3)}")
    for degree in (1, 2):
        u = symbolic.Field("u", domain, ("Lagrange", degree))
        model, bcs = create_continuous_galerkin_problem(
            u, kappa, flows[case], mu, sources[case], exacts[case]
        )
        key = ("CG", case, degree)
        errors[key], coarsest[key] = compute_errors(
            f"CG{degree}, {case} flow", model, bcs, speed, meshes
        )
# -

# At the slow flow, the method converges at the rate of degree plus one
# across the jump:

# +
for degree in (1, 2):
    slow = errors["CG", "slow", degree][:, 0]
    assert np.log2(slow[:-1] / slow[1:]).min() > degree + 1 - 0.15
# -

# At the fast flow, no mesh resolves the layer. Upstream of the layer, the
# error is of the same size as over the whole square:

# +
for degree in (1, 2):
    whole, upstream = errors["CG", "fast", degree].T
    assert np.all(upstream > whole / 2)
# -

# We plot the solutions on the coarsest mesh at the fast flow along a
# vertical line through the layer, in the right half where the diffusivity is
# smaller, together with the exact solution:

# + tags=["hide-input"]
line_x = 0.7
exact_y = np.linspace(0.0, 1.0, 2001)
exact_u = create_exact_solution(
    (np.full_like(exact_y, line_x), exact_y), kappa_right, speeds["fast"], np
)
profiles = {}
for degree in (1, 2):
    points, values = evaluate_over_line(
        coarsest["CG", "fast", degree], [line_x, 0.0], [line_x, 1.0], 401
    )
    gathered = MPI.COMM_WORLD.gather((points[:, 1], values[:, 0]), root=0)
    if MPI.COMM_WORLD.rank == 0:
        y_values = np.concatenate([p for p, _ in gathered])
        u_values = np.concatenate([v for _, v in gathered])
        order = np.argsort(y_values)
        profiles[degree] = (y_values[order], u_values[order])

if MPI.COMM_WORLD.rank == 0:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(exact_y, exact_u, "k-", label="exact")
    for degree, style in ((1, ".-"), (2, "x-")):
        ax.plot(*profiles[degree], style, markersize=3, label=f"CG{degree}")
    ax.set(xlabel="$y$", ylabel=f"$u({line_x}, y)$")
    ax.set_title("Continuous Galerkin, fast flow")
    ax.legend()
    plt.show()
# -

# The continuous solutions alternate from one node to the next along the
# whole line, far from the exact one.
#
# In conclusion, continuous Galerkin converges at the full order where the
# mesh resolves the layer. Without upwinding, it spreads the error of an
# unresolved layer over the whole domain.

# ## References
#
# ```{footbibliography}
# ```
