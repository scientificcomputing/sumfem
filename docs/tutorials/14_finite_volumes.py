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

# # Finite volumes on simplices
#
# Of degree zero, the discontinuous Galerkin method of
# {doc}`13_weighted_averages` is a finite volume scheme. Its unknown is
# constant in each cell and has no gradient there, so the diffusion needs
# fluxes between the values of neighbouring cells. We derive the two-point
# fluxes, their correction on meshes whose facets are not orthogonal to the
# segments between the centroids, and hybrid finite volumes, which need no
# correction. We relate the hybrid scheme to the mixed method of the
# lowest-order Raviart-Thomas element, and compare the schemes with
# continuous Galerkin on the test problem of {doc}`13_weighted_averages`.
#
# ## The problem
#
# We solve the advection-diffusion-reaction equation of
# {doc}`13_weighted_averages` on a polyhedral domain
# $\Omega \subset \mathbb{R}^d$: find $u$ such that
#
# $$
# \begin{aligned}
#   -\nabla \cdot (\kappa \nabla u) + \boldsymbol{\beta} \cdot \nabla u
#     + \mu u &= f \text{ in } \Omega, \\
#   u &= g \text{ on } \partial \Omega,
# \end{aligned}
# $$ (volumes-problem)
#
# with the diffusivity $\kappa$ constant on each part of a partition of
# $\Omega$, the flow $\boldsymbol{\beta}$, the reaction coefficient $\mu$,
# the source $f$ and the boundary value $g$. A mesh $\mathcal{K}$ of
# simplices fits the partition. Its facets are the interior facets
# $\mathcal{F}_I$, each shared by two cells $K^\pm$, with the normal
# $\mathbf{n}$ out of $K^+$ and the jump $[\![q]\!] = q^+ - q^-$, and the
# boundary facets $\mathcal{F}_B$, with the outward normal $\mathbf{n}$. The
# unknown and the test functions are constant in each cell:
#
# $$
# \begin{aligned}
#   V_h^0 &= \left\{ w \in L^2(\Omega) :
#     w|_K \in \mathbb{P}_0(K) \text{ for all } K \in \mathcal{K} \right\}.
# \end{aligned}
# $$ (volumes-space)
#
# Tested with a function of $V_h^0$, the gradients in the cells vanish, and
# of the terms in the cells only the reaction and the source remain:
#
# $$
# \begin{aligned}
#   a_\mathcal{K}^0(u, w) &= \sum_{K \in \mathcal{K}} \int_K
#     \left( \mu u - f \right) w \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-cells)
#
# The flow enters through the upwinding $b_I$ of {eq}`weighted-flow` and the
# inflow $b_B$ of {eq}`weighted-inflow`, derived in
# {doc}`13_weighted_averages`. For degree zero, they are the upwind finite
# volume scheme of Section 9.2 of {footcite}`EYMARD2000713`. The diffusion
# needs terms on the facets, which this tutorial derives.
#
# The modules that are used are imported:

# +
from mpi4py import MPI

import dolfinx.mesh
import matplotlib.pyplot as plt
import numpy as np
import sympy.physics.units as syu
import ufl

from sumfem import discrete, models, solvers, symbolic
from sumfem.post_processing import evaluate_over_line, norm

# -

# ## Two-point fluxes
#
# The two-point fluxes of finite volumes take the difference of the values in
# the two cells of a facet, with harmonic weights where the diffusivity jumps
# (Section 7.1 of {footcite}`EYMARD2000713`). On a
# simplex $K$ of dimension $d$, the centroid lies at $1 / (d + 1)$ of the
# height $h$ of $K$ over its facet $F$, and $|K| = h\, |F| / d$, so its
# distance to $F$ is $\delta_K$. The diffusivities of the two cells of a facet
# act in series over these distances, with the transmissibility $T$:
#
# $$
# \begin{aligned}
#   \delta_K &= \frac{h}{d + 1} = \frac{d}{d + 1}\, \frac{|K|}{|F|}, \\
#   T &= \frac{1}{\delta_{K^+} / \kappa^+ + \delta_{K^-} / \kappa^-}, \\
#   a_I^0(u, w) &= \sum_{F \in \mathcal{F}_I} \int_F
#     T\, [\![u]\!]\, [\![w]\!] \,\mathrm{d}s, \\
#   a_B^0(u, w) &= \sum_{F \in \mathcal{F}_B} \int_F
#     \frac{\kappa}{\delta_K}\, (u - g)\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-two-point)
#
# {py:func}`~sumfem.models.centroid_to_facet_distance` computes $\delta_K$:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: centroid_to_facet_distance
# :start-at: d = domain
# :prepend: def centroid_to_facet_distance(domain):
# ```
#
# {py:func}`~sumfem.models.transmissibility` computes $T$ from it:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: transmissibility
# :start-at: delta, kappa
# :prepend: def transmissibility(domain, diffusivity):
# ```
#
# {py:class}`TwoPointFlux <sumfem.models.TwoPointFlux>` holds $a_I^0$, as the
# flux $\hat{F}$ of an {py:class}`InteriorFlux <sumfem.models.InteriorFlux>`,
# whose residual is $\sum_F \int_F \hat{F}\, [\![w]\!] \,\mathrm{d}s$:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: TwoPointFlux
# :start-at: def __init__
# :prepend: class TwoPointFlux(InteriorFlux):
# ```
#
# {py:class}`TwoPointDirichlet <sumfem.models.TwoPointDirichlet>` holds $a_B^0$,
# as the inflow of a {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>`:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: TwoPointDirichlet
# :start-at: def __init__
# :prepend: class TwoPointDirichlet(BoundaryFlux):
# ```

# The two-point flux is consistent only where the segment between the
# centroids $\mathbf{c}^\pm$ of the two cells of a facet is orthogonal to it
# (Definition 9.1 of {footcite}`EYMARD2000713`). Elsewhere, the over-relaxed
# correction of Jasak {footcite}`Jasak1996` splits the normal into the
# direction $\mathbf{d}$ of that segment, which the two-point flux takes, and
# a remainder $\mathbf{k}$ along the facet, whose flux it takes with a
# gradient $\mathbf{G}$ of $u$ in each cell (Eqs. (3)-(4) of
# {footcite}`Darwish2017`). Both parts take the same diffusivity of the facet,
# $\kappa_T$, that of the two-point flux. On a boundary facet, the point
# $\mathbf{x}$ of the facet takes the place of the other centroid (Eqs.
# (24)-(25) of {footcite}`Darwish2017`):
#
# $$
# \begin{aligned}
#   \mathbf{d} &= \mathbf{c}^- - \mathbf{c}^+, \\
#   \mathbf{k} &= \mathbf{n} - \frac{\mathbf{d}}{\mathbf{d} \cdot \mathbf{n}}, \\
#   \mathbf{k}_B &= \mathbf{n}
#     - \frac{\mathbf{x} - \mathbf{c}}{(\mathbf{x} - \mathbf{c}) \cdot \mathbf{n}}, \\
#   \kappa_T &= T\, (\delta_{K^+} + \delta_{K^-}), \\
#   c(\mathbf{G}, w) &= -\sum_{F \in \mathcal{F}_I} \int_F
#     \kappa_T\, \mathbf{k} \cdot \{\mathbf{G}\}\, [\![w]\!] \,\mathrm{d}s
#     - \sum_{F \in \mathcal{F}_B} \int_F
#     \kappa\, \mathbf{k}_B \cdot \mathbf{G}\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-correction)
#
# The centroids are those of the domain,
# {py:attr}`Domain.centroids <sumfem.symbolic.Domain.centroids>`, the mean of
# the vertices of each cell, which the forms evaluate from the mesh.
# {py:class}`NonOrthogonalCorrection <sumfem.models.NonOrthogonalCorrection>`
# holds the correction on the interior facets, the first sum of
# {eq}`volumes-correction`, as the flux of an
# {py:class}`InteriorFlux <sumfem.models.InteriorFlux>`:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: NonOrthogonalCorrection
# :start-at: def __init__
# :prepend: class NonOrthogonalCorrection(InteriorFlux):
# ```
#
# {py:class}`~sumfem.models.NonOrthogonalDirichletCorrection` holds the
# second sum, on the boundary, as an inflow:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: NonOrthogonalDirichletCorrection
# :start-at: def __init__
# :prepend: class NonOrthogonalDirichletCorrection(BoundaryFlux):
# ```

# The gradient is a second unknown, fitted in each cell by least squares to
# the values in the neighbouring cells, and to the boundary value on its
# boundary facets, which makes it exact for linear functions:
#
# $$
# \begin{aligned}
#   \mathbf{G}_K &= \operatorname*{arg\,min}_{\mathbf{G}}
#     \sum_{L} \frac{\left( \mathbf{G} \cdot (\mathbf{c}_L - \mathbf{c}_K)
#     - (u_L - u_K) \right)^2}{|\mathbf{c}_L - \mathbf{c}_K|^2}.
# \end{aligned}
# $$ (volumes-gradient)
#
# The sum it minimizes, over the facets of all the cells, is a
# {py:class}`Functional <sumfem.symbolic.Functional>` of the gradient and the
# unknown, as in {doc}`../getting_started/04_energy_functionals`. Its
# variation in the gradient alone, with the unknown held, gives the equations
# of the gradient, the normal equations of the fit.
# {py:class}`LeastSquaresMisfit <sumfem.models.LeastSquaresMisfit>` holds the
# terms of the neighbouring cells:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: LeastSquaresMisfit.functional
# :start-at: G, u, domain
# :prepend: "class LeastSquaresMisfit(Functional):\n    def functional(self):"
# ```
#
# On a boundary facet, the boundary value takes the place of the neighbour, in
# a {py:class}`BoundaryMisfit <sumfem.models.BoundaryMisfit>`, the weighted
# square $\frac{1}{2} \int_\Gamma \theta\, e^2 \,\mathrm{d}s$ of a misfit
# $e$. {py:class}`~sumfem.models.LeastSquaresDirichletMisfit` gives the misfit
# and weight of a boundary facet, and summed with
# {py:class}`LeastSquaresMisfit <sumfem.models.LeastSquaresMisfit>` it
# completes the fit:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: LeastSquaresDirichletMisfit
# :start-at: def __init__
# :prepend: class LeastSquaresDirichletMisfit(BoundaryMisfit):
# ```

# ### The two-point scheme
#
# The two-point scheme sums the cells {eq}`volumes-cells`, the two-point
# fluxes {eq}`volumes-two-point`, their correction {eq}`volumes-correction`
# and the flow: find $u \in V_h^0$ such that
#
# $$
# \begin{aligned}
#   a_\mathcal{K}^0(u, w) + a_I^0(u, w) + a_B^0(u, w) + c(\mathbf{G}, w)
#     + b_I(u, w) + b_B(u, w) &= 0 \text{ for all } w \in V_h^0,
# \end{aligned}
# $$ (volumes-two-point-scheme)
#
# with the gradient $\mathbf{G}$ of {eq}`volumes-gradient`. Its residual is
# the sum of their models and the variation of the misfit in the gradient.
# The correction can be turned off, to see what it does:


# +
def create_two_point_residual(u, kappa, beta, mu, f, g, centroids, correct=True):
    """Create the residual of the two-point scheme.

    Args:
        u: The unknown, piecewise constant.
        kappa: The diffusivity, constant in each cell.
        beta: The velocity of the flow.
        mu: The reaction coefficient.
        f: The source.
        g: The boundary value.
        centroids: The centroids of the cells.
        correct: Correct the two-point fluxes on non-orthogonal meshes.

    Returns:
        The sum of the models of the cells, the facets and the gradient.
    """
    model = (
        models.Reaction("reaction", {u: 1}, {}, forward_rate=mu)
        + models.Source("source", u, f)
        + models.TwoPointFlux("two_point", u, kappa)
        + models.TwoPointDirichlet("two_point_boundary", u, kappa, g)
        + models.InteriorUpwinding("interior_flow", u, beta)
        + models.InflowBoundary("inflow", u, beta, g)
    )
    if not correct:
        return model
    shape = (u.domain.geometric_dimension,)
    G = symbolic.Field("G", u.domain, ("DG", 0, shape))
    misfit = models.LeastSquaresMisfit(
        "gradient", G, u, centroids
    ) + models.LeastSquaresDirichletMisfit("gradient_boundary", G, u, centroids, g)
    return (
        model
        + models.NonOrthogonalCorrection("correction", u, G, kappa, centroids)
        + models.NonOrthogonalDirichletCorrection(
            "correction_boundary", u, G, kappa, centroids
        )
        + misfit.to_residual([G])
    )


# -

# ## The test problem
#
# We take the test problem of {doc}`13_weighted_averages`. On the unit
# square, the flow $\boldsymbol{\beta} = (0, b)$ is constant, the reaction
# coefficient $\mu$ is positive, and the diffusivity is $\kappa_L$ on the left
# half and $\kappa_R$ on the right half. The flow is slow or fast. In SI
# units:

kappa_left, reaction = 0.1, 0.1
kappa_right = 0.1 * kappa_left
speeds = {"slow": 0.1, "fast": 1000.0}

# The diffusivity is a
# {py:class}`KnownCoefficient <sumfem.symbolic.KnownCoefficient>` of degree
# zero, and the centroids of the cells are those of the domain:

m, s = syu.meter, syu.second
domain = symbolic.Domain("square", "triangle")
kappa = symbolic.KnownCoefficient(
    "kappa", domain, ("DG", 0), unit=m**2 / s, scale=kappa_right
)
centroids = domain.centroids
mu = symbolic.Parameter("mu", domain, default=reaction, unit=1 / s)
x = ufl.SpatialCoordinate(domain)

# The manufactured solution {eq}`jump-solution` has a boundary layer at the
# outflow $y = 1$, of the width $\delta = \kappa / b$ on each half, see
# {numref}`jump-solution-figure`. It is continuous with its flux across the
# jump of the diffusivity. In UFL for the models and the error, or in NumPy
# for the figures:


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

# The source follows from the solution in each cell, where the diffusivity is
# constant. The boundary value is the solution:

flows, exacts, sources = {}, {}, {}
for case, speed in speeds.items():
    b = symbolic.Parameter("b", domain, default=speed, unit=m / s)
    beta = flows[case] = b * ufl.as_vector((0.0, 1.0))
    exact = exacts[case] = create_exact_solution(x, kappa, b)
    sources[case] = (
        -ufl.div(kappa * ufl.grad(exact)) + ufl.dot(beta, ufl.grad(exact)) + mu * exact
    )

# The meshes are unit squares of crossed triangles, each refined from the
# last, with an even number of cells along each side so that the line between
# the halves lies on facets. On the crossed meshes, the segment between the
# centroids of the two cells of each facet is orthogonal to it, by symmetry,
# so the correction {eq}`volumes-correction` vanishes. Warping the meshes
# tilts the facets while it keeps the boundary and the line between the
# halves in place:


# +
def create_meshes(sizes, warp, comm=MPI.COMM_WORLD):
    """Create the crossed meshes of the unit square, warped along x.

    Args:
        sizes: The numbers of cells along each side, coarsest first.
        warp: The amplitude of the warp; zero keeps the crossed meshes.
        comm: The MPI communicator of the meshes.

    Returns:
        The meshes with the whole boundary marked, by the number of cells
        along each side.
    """
    meshes = {}
    for n in sizes:
        mesh = dolfinx.mesh.create_unit_square(
            comm, n, n, diagonal=dolfinx.mesh.DiagonalType.crossed
        )
        points = mesh.geometry.x
        points[:, 0] += (
            warp * np.sin(2 * np.pi * points[:, 0]) ** 2 * np.sin(np.pi * points[:, 1])
        )
        meshes[n] = discrete.MeshData.from_locators(
            mesh, {1: {"Boundary": lambda x: np.full(x.shape[1], True)}}, boundary=True
        )
    return meshes


sizes = [16, 32, 64]
warp = 0.05
meshes = create_meshes(sizes, 0.0)
warped = create_meshes(sizes, warp)
# -

# The coarsest of the warped meshes:

# + tags=["hide-input"]
if MPI.COMM_WORLD.rank == 0:
    coarse = create_meshes(sizes[:1], warp, MPI.COMM_SELF)[sizes[0]].mesh
    points = coarse.geometry.x
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.triplot(points[:, 0], points[:, 1], coarse.geometry.dofmap, linewidth=0.5)
    ax.axvline(0.5, color="k", linestyle="--")
    ax.set(xlabel="$x$", ylabel="$y$", aspect="equal")
    plt.show()
# -

# ## Solving the discrete problem
#
# Every scheme is solved on each mesh in the same way, as in
# {doc}`13_weighted_averages`. The diffusivity is set by interpolating a
# conditional on the coordinates, which gives each cell the value of its
# half. The error of the unknown, the first of the solution, is measured in
# the $L^2$ norm over the whole square, and over the region upstream of the
# layer, below a horizontal line on facets of every mesh. The errors and their
# rates are printed, and the solution on the coarsest mesh is returned for a
# plot:

# +
kappa_of_halves = ufl.conditional(ufl.lt(x[0], 0.5), kappa_left, kappa_right)
known = {kappa: kappa_of_halves}
upstream_top = 0.75


def compute_errors(label, model, bcs, speed, meshes):
    """Solve on each mesh, print the errors and their rates, and return them.

    Args:
        label: The name of the scheme in the printout.
        model: The model of the scheme.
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

# ## Two-point fluxes at slow and fast flow
#
# We solve the two-point scheme at both speeds on the crossed meshes. The mesh
# Péclet numbers {eq}`weighted-peclet` of the right half are printed with the
# side of a square as the cell size, $h = 1 / n$ for $n$ cells along each
# side:

# +
errors, coarsest = {}, {}
for case, speed in speeds.items():
    if MPI.COMM_WORLD.rank == 0:
        peclet = [speed / (2 * n * kappa_right) for n in sizes]
        print(f"{case} flow, mesh Peclet numbers {np.round(peclet, 3)}")
    u = symbolic.Field("u", domain, ("DG", 0))
    model = create_two_point_residual(
        u, kappa, flows[case], mu, sources[case], exacts[case], centroids
    )
    key = ("two-point", case)
    errors[key], coarsest[key] = compute_errors(
        f"two-point, {case} flow", model, [], speed, meshes
    )
# -

# At the slow flow, the scheme converges at first order across the jump. At
# the fast flow, no mesh resolves the layer, and the error over the whole
# square hardly decreases. Upstream of the layer, it converges at first
# order, as the flow carries the error of the layer downstream:

# +
slow = errors["two-point", "slow"][:, 0]
assert np.log2(slow[:-1] / slow[1:]).min() > 1 - 0.15
upstream = errors["two-point", "fast"][:, 1]
assert np.log2(upstream[:-1] / upstream[1:]).min() > 1 - 0.15
# -

# ## Two-point fluxes on non-orthogonal meshes
#
# At the slow flow, where the diffusion matters, we solve the two-point scheme
# on the warped meshes with the correction, and with the correction turned
# off:

# +
for correct in (True, False):
    u = symbolic.Field("u", domain, ("DG", 0))
    model = create_two_point_residual(
        u,
        kappa,
        flows["slow"],
        mu,
        sources["slow"],
        exacts["slow"],
        centroids,
        correct=correct,
    )
    label = "corrected" if correct else "uncorrected"
    errors[label], _ = compute_errors(label, model, [], speeds["slow"], warped)
# -

# With the correction, the scheme converges at first order, as on the crossed
# meshes. Without it, the rate falls as the meshes are refined: the
# two-point fluxes alone are not consistent on these meshes:

# +
for label, converges in (("corrected", True), ("uncorrected", False)):
    whole = errors[label][:, 0]
    assert (np.log2(whole[:-1] / whole[1:]).min() > 1 - 0.15) == converges
# -

# (volumes-hybrid)=
# ## Hybrid finite volumes need no correction on non-orthogonal meshes
#
# The correction needs a gradient in each cell, fitted to the values of its
# neighbours. Hybrid finite volumes, such as the SUSHI scheme of
# {footcite}`Eymard2010`, add an unknown on each facet instead, and compute
# the mean gradient over a cell from the unknowns on its own facets.
#
# ### The solution balances each cell and each facet
#
# A finite volume scheme starts from the balance of each cell. We take the
# diffusion of {eq}`volumes-problem` with the source $f$, as the flow and the
# reaction keep the terms of the two-point scheme:
#
# $$
# \begin{aligned}
#   -\nabla \cdot (\kappa \nabla u) &= f.
# \end{aligned}
# $$ (volumes-hybrid-diffusion)
#
# We integrate over a cell $K$ and apply the divergence theorem. Each facet
# $F$ of $K$ has a constant outward normal $\mathbf{n}_{KF}$, so the integral
# over $\partial K$ splits into the fluxes $F_{KF}$ out of $K$ through its
# facets, which carry away what the source produces in the cell:
#
# $$
# \begin{aligned}
#   \sum_{F \subset \partial K} F_{KF} &= \int_K f \,\mathrm{d}x, \\
#   F_{KF} &:= -\int_F \kappa \nabla u \cdot \mathbf{n}_{KF} \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-hybrid-cell-balance)
#
# An interior facet $F$ between the cells $K^+$ and $K^-$ has the opposite
# normals $\mathbf{n}_{K^-F} = -\mathbf{n}_{K^+F}$, and the flux
# $\kappa \nabla u \cdot \mathbf{n}$ of the solution is continuous across
# it. What leaves $K^+$ through $F$ thus enters $K^-$:
#
# $$
# \begin{aligned}
#   F_{K^+F} + F_{K^-F} &= 0.
# \end{aligned}
# $$ (volumes-hybrid-facet-balance)
#
# A hybrid finite volume scheme keeps both balances. It has an unknown in
# each cell $K$ and an unknown on each facet $F$, the means of $u$ over the
# cell and over the facet:
#
# $$
# \begin{aligned}
#   u_K &:= \frac{1}{|K|} \int_K u \,\mathrm{d}x, \\
#   \lambda_F &:= \frac{1}{|F|} \int_F u \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-hybrid-means)
#
# The cell balance {eq}`volumes-hybrid-cell-balance` is the equation of
# $u_K$, and the facet balance {eq}`volumes-hybrid-facet-balance` that of
# $\lambda_F$. The two cells of $F$ share $\lambda_F$, so $u$ is continuous
# across $F$ in the mean. Below, we show how the scheme
# approximates the fluxes in terms of $u_K$ and $\lambda_F$.
#
# ### The mean gradient over a cell is a function of its facet means
#
# The fluxes {eq}`volumes-hybrid-cell-balance` need the gradient of $u$. The
# divergence theorem, with the constant normals of the facets, gives the
# mean gradient $\nabla_K u$ over $K$ from the means over the facets:
#
# $$
# \begin{aligned}
#   \nabla_K u &:= \frac{1}{|K|} \int_K \nabla u \,\mathrm{d}x
#     = \frac{1}{|K|} \int_{\partial K} u\, \mathbf{n} \,\mathrm{d}s
#     = \frac{1}{|K|} \sum_{F \subset \partial K} |F|\, \lambda_F\,
#     \mathbf{n}_{KF}.
# \end{aligned}
# $$ (volumes-hybrid-mean-gradient)
#
# ### The mean gradient over a cell is that of a Crouzeix-Raviart function
#
# The unknowns {eq}`volumes-hybrid-means` of the scheme lie in two spaces:
#
# ```{admonition} The unknowns of the hybrid scheme
# :class: note
#
# - The cell unknowns $u_K$ are constant in each cell, as in the two-point
#   scheme.
# - The facet unknowns $\lambda_F$ are the degrees of freedom of a function
#   $\lambda$ of the
#   [Crouzeix-Raviart element](https://defelement.org/elements/crouzeix-raviart.html)
#   of degree one, whose functions are scalar and linear in each cell.
# ```
#
# The degree of freedom of $\lambda$ on a facet is its value at the centre
# $\mathbf{x}_F$. As $\lambda$ is linear in each cell, this value is its
# mean over the facet, as in {eq}`volumes-hybrid-means`:
#
# $$
# \begin{aligned}
#   \lambda_F &= \lambda(\mathbf{x}_F)
#     = \frac{1}{|F|} \int_F \lambda \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-hybrid-crouzeix-raviart)
#
# We write $\lambda_K$ for the restriction of $\lambda$ to $K$. Inserting
# $|F|\, \lambda_F = \int_F \lambda \,\mathrm{d}s$ from
# {eq}`volumes-hybrid-crouzeix-raviart` into the last sum of
# {eq}`volumes-hybrid-mean-gradient` gives:
#
# $$
# \begin{aligned}
#   \nabla_K u &= \frac{1}{|K|} \sum_{F \subset \partial K}
#     \mathbf{n}_{KF} \int_F \lambda \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-hybrid-facet-integrals)
#
# The divergence theorem turns the sum over the facets into an integral over
# the cell:
#
# $$
# \begin{aligned}
#   \nabla_K u &= \frac{1}{|K|} \int_K \nabla \lambda \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-cell-integral)
#
# The gradient of the linear $\lambda_K$ is constant, so the gradient of
# the cell is the gradient of $\lambda_K$:
#
# $$
# \begin{aligned}
#   \nabla_K u &= \nabla \lambda_K.
# \end{aligned}
# $$ (volumes-hybrid-cell-gradient)
#
# Unlike the gradient of the two-point scheme, the mean gradient needs no
# fit to the neighbouring cells and no correction, as it comes from the
# facets of $K$ alone. If the facet unknowns are the means of the solution
# $u$ over the facets, $\nabla \lambda_K$ is the exact mean of $\nabla u$
# over $K$, on any simplex. If $u$ is linear, the Crouzeix-Raviart function
# with these facet unknowns is $u$ itself, $\lambda_K = u$.
#
# We replace $\nabla u$ in the flux of {eq}`volumes-hybrid-cell-balance` by
# the mean gradient {eq}`volumes-hybrid-cell-gradient`. The mesh fits the
# parts of $\Omega$ on which $\kappa$ is constant, so $\kappa$ is a constant
# $\kappa_K$ in $K$. The mean gradient is constant in $K$ and the normal is
# constant on $F$, so the integral over $F$ is a product:
#
# $$
# \begin{aligned}
#   F_{KF} &\approx -\kappa_K\, |F|\, \nabla \lambda_K \cdot \mathbf{n}_{KF}.
# \end{aligned}
# $$ (volumes-hybrid-gradient-flux)
#
# ### The fluxes of the mean gradient cannot balance a cell
#
# We insert the fluxes {eq}`volumes-hybrid-gradient-flux` into the two
# balances. We write $\kappa^\pm$ for $\kappa$ in $K^\pm$, and
# $\mathbf{n} = \mathbf{n}_{K^+F}$ for the normal out of $K^+$, as in the
# two-point scheme. We write $\lambda^\pm$ for the restrictions
# $\lambda_{K^\pm}$ of $\lambda$. Both take the shared value $\lambda_F$ at
# the centre of $F$, but their gradients differ. The facet balance
# {eq}`volumes-hybrid-facet-balance` then makes the normal diffusive flux of
# $\lambda$ continuous across $F$:
#
# $$
# \begin{aligned}
#   \kappa^+ \nabla \lambda^+ \cdot \mathbf{n}
#     &= \kappa^- \nabla \lambda^- \cdot \mathbf{n}.
# \end{aligned}
# $$ (volumes-hybrid-gradient-facet)
#
# In the cell balance {eq}`volumes-hybrid-cell-balance`, $\kappa_K$ and
# $\nabla \lambda_K$ are the same for every facet of $K$, and factor out of
# the sum of the fluxes:
#
# $$
# \begin{aligned}
#   \sum_{F \subset \partial K} F_{KF}
#     &\approx -\kappa_K \nabla \lambda_K \cdot \sum_{F \subset \partial K}
#     |F|\, \mathbf{n}_{KF}.
# \end{aligned}
# $$ (volumes-hybrid-gradient-cell)
#
# The normals weighted by the areas of the facets sum to zero over the
# closed boundary of a cell:
#
# $$
# \begin{aligned}
#   \sum_{F \subset \partial K} |F|\, \mathbf{n}_{KF}
#     &= \int_{\partial K} \mathbf{n} \,\mathrm{d}s
#     = \int_K \nabla 1 \,\mathrm{d}x = \mathbf{0}.
# \end{aligned}
# $$ (volumes-hybrid-normals)
#
# The sum of the fluxes thus vanishes, and the cell balance
# {eq}`volumes-hybrid-cell-balance` reads:
#
# $$
# \begin{aligned}
#   0 &= \int_K f \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-unbalanced)
#
# No choice of the unknowns satisfies it unless the source has zero mean
# over $K$, and $u_K$ does not appear in it. The scheme needs a flux that
# depends on $u_K$ and carries the source out of $K$.
#
# ### The remainders tie the cell unknowns to the facets
#
# SUSHI builds this flux from the Taylor expansion of $u$ about the
# centroid $\mathbf{c}_K$ to first order. It takes the cell mean $u_K$ in
# place of $u(\mathbf{c}_K)$ and the mean gradient in place of
# $\nabla u(\mathbf{c}_K)$:
#
# $$
# \begin{aligned}
#   p_K(\mathbf{x}) &:= u_K + \nabla_K u \cdot (\mathbf{x} - \mathbf{c}_K).
# \end{aligned}
# $$ (volumes-hybrid-linear)
#
# For a linear $u$, both replacements are exact: the mean over $K$ is the
# value at the centroid, and the mean gradient is the gradient. The
# expansion $p_K$ then equals $u$.
#
# We define the remainder of a facet as the misfit between the facet mean
# $\lambda_F$ and the expansion $p_K$ at the centre $\mathbf{x}_F$ of the
# facet:
#
# $$
# \begin{aligned}
#   R_{KF} &:= \lambda_F - p_K(\mathbf{x}_F)
#     = \lambda_F - u_K - \nabla_K u \cdot (\mathbf{x}_F - \mathbf{c}_K).
# \end{aligned}
# $$ (volumes-hybrid-misfit)
#
# The linear $\lambda_K$ equals its own Taylor expansion about
# $\mathbf{c}_K$:
#
# $$
# \begin{aligned}
#   \lambda_F &= \lambda_K(\mathbf{c}_K)
#     + \nabla \lambda_K \cdot (\mathbf{x}_F - \mathbf{c}_K).
# \end{aligned}
# $$ (volumes-hybrid-taylor)
#
# With $\nabla_K u = \nabla \lambda_K$, the centres of the facets drop out of
# {eq}`volumes-hybrid-misfit`, and every remainder of the cell is the same:
#
# $$
# \begin{aligned}
#   R_{KF} &= \lambda_K(\mathbf{c}_K) - u_K.
# \end{aligned}
# $$ (volumes-hybrid-remainder)
#
# The remainder is thus the misfit between the cell unknown and the value of
# $\lambda_K$ at the centroid. SUSHI adds the remainders to the fluxes, with
# a positive constant $\alpha$ and the distance $\delta_K$ of
# {eq}`volumes-two-point`. The variation of the energy
# {eq}`volumes-hybrid-energy` below shares them equally among the $d + 1$
# facets of $K$, and the flux through a facet of $K$ becomes:
#
# $$
# \begin{aligned}
#   F_{KF} &\approx -\kappa_K\, |F|\, \nabla \lambda_K \cdot \mathbf{n}_{KF}
#     - \frac{W_K}{d + 1} R_{KF}, \\
#   W_K &:= \sum_{F \subset \partial K} \frac{\alpha\, \kappa_K |F|}{\delta_K}.
# \end{aligned}
# $$ (volumes-hybrid-full-flux)
#
# In the cell balance {eq}`volumes-hybrid-cell-balance`, the gradient parts
# cancel by {eq}`volumes-hybrid-gradient-cell` and
# {eq}`volumes-hybrid-normals`, and the remainders carry the source out of
# $K$:
#
# $$
# \begin{aligned}
#   W_K \left( u_K - \lambda_K(\mathbf{c}_K) \right)
#     &= \int_K f \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-remainder-balance)
#
# The cell balance now determines $u_K$ from the facet unknowns of its cell.
# The code evaluates $\lambda_K(\mathbf{c}_K)$ as
# $\lambda + \nabla \lambda \cdot (\mathbf{c}_K - \mathbf{x})$ at the
# quadrature points $\mathbf{x}$ of each facet.
#
# ````{admonition} SUSHI on any polyhedral cell
# :class: dropdown
#
# Eymard et al. write the mean gradient over a cell in the differences to the
# facets, as a flux is written. Subtracting $u_K$ times the zero sum
# {eq}`volumes-hybrid-normals` from {eq}`volumes-hybrid-mean-gradient`
# changes nothing, and gives their form:
#
# $$
# \begin{aligned}
#   \nabla_K u &= \frac{1}{|K|} \sum_{F \subset \partial K}
#     |F|\, (\lambda_F - u_K)\, \mathbf{n}_{KF}.
# \end{aligned}
# $$ (volumes-hybrid-gradient)
#
# The steps of {eq}`volumes-hybrid-mean-gradient` hold for any cell with
# flat facets. All the
# remainders of a cell vanish if and only if its values are those of one
# linear function. A simplex in $d$ dimensions has $d + 1$ facets, whose
# values always determine one linear function, which leaves only the misfit
# at the centroid of {eq}`volumes-hybrid-remainder`. A polyhedron with more
# facets has values that need not lie on one linear function. Its
# remainders then differ from facet to facet and penalize the part of $u$
# that is not linear.
# ````
#
# ### The diffusion is the variation of an energy
#
# The diffusion of the scheme is the variation, in both unknowns, of
#
# $$
# \begin{aligned}
#   E(u, \lambda) &= \frac{1}{2} \int_\Omega \kappa\, |\nabla \lambda|^2
#     \,\mathrm{d}x
#     + \frac{1}{2} \sum_K \sum_{F \subset \partial K} \int_F
#     \frac{\alpha\, \kappa_K}{\delta_K}
#     \left( \lambda_K(\mathbf{c}_K) - u_K \right)^2 \mathrm{d}s,
# \end{aligned}
# $$ (volumes-hybrid-energy)
#
# with $\alpha$ and $\delta_K$ of {eq}`volumes-hybrid-full-flux`. The gradient
# of $\lambda$ is exact for linear functions on any mesh of simplices, so the
# scheme needs no correction and no fit. A boundary value is a Dirichlet
# condition of the facet unknowns.
#
# ### The hybrid scheme is a mixed method in disguise
#
# The hybrid scheme is a mixed finite element method in disguise. A cell
# unknown enters {eq}`volumes-hybrid-energy` only through the remainder of
# its own cell. In pure diffusion with a source $f$ constant in each cell,
# the facet unknowns are then the solution of the Crouzeix-Raviart element,
# for any $\alpha$. The cell unknowns follow $\lambda$ at the centroids,
# with an offset set by $\alpha$. With the stabilization $\alpha_K^*$ in
# each cell, the cell unknowns are those of the mixed method of the
# lowest-order Raviart-Thomas element, and the mixed flux is $\boldsymbol
# \sigma$:
#
# $$
# \begin{aligned}
#   \int_\Omega \kappa\, \nabla \lambda \cdot \nabla \mu \,\mathrm{d}x
#     &= \int_\Omega f \mu \,\mathrm{d}x, \\
#   u_K &= \lambda_K(\mathbf{c}_K) + \frac{|K|\, f_K}{W_K}, \\
#   \alpha_K^* &= \frac{d^2 |K|^2}{M_K}
#     \left( \sum_{F \subset \partial K} \frac{|F|}{\delta_K} \right)^{-1}, \\
#   M_K &= \int_K |\mathbf{x} - \mathbf{c}_K|^2 \,\mathrm{d}x, \\
#   \boldsymbol\sigma &= -\kappa_K \nabla \lambda_K
#     + \frac{f_K}{d} (\mathbf{x} - \mathbf{c}_K).
# \end{aligned}
# $$ (volumes-hybrid-mixed)
#
# Here $W_K$ is that of {eq}`volumes-hybrid-full-flux`, $d$ is the dimension
# and $\mu$ any Crouzeix-Raviart function that
# vanishes where $\lambda$ is given. A reaction or a storage of the cell
# unknowns only replaces $f_K$ by $f_K$ minus their terms, so the identities
# hold with them too. Arnold and Brezzi {footcite}`ArnoldBrezzi1985` and
# Marini {footcite}`Marini1985` relate the mixed method to the
# Crouzeix-Raviart element in this way, and Droniou {footcite}`Droniou2014`
# reviews the family of hybrid schemes, in Section 4.
#
# ````{admonition} Derivation: the cell unknowns condense onto the facets
# :class: dropdown
#
# In the hybrid scheme, the variation of {eq}`volumes-hybrid-energy` minus
# $\int_\Omega f u \,\mathrm{d}x$ in $u_K$ gives the remainder. The
# variation in $\lambda$, with
# $\int_K \mu \,\mathrm{d}x = |K|\, \mu_K(\mathbf{c}_K)$ for a linear
# $\mu$, then gives the Crouzeix-Raviart equations:
#
# $$
# \begin{aligned}
#   W_K \left( \lambda_K(\mathbf{c}_K) - u_K \right) &= -|K|\, f_K, \\
#   \int_\Omega \kappa\, \nabla \lambda \cdot \nabla \mu \,\mathrm{d}x
#     &= \sum_K |K|\, f_K\, \mu_K(\mathbf{c}_K)
#     = \int_\Omega f \mu \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-condensed)
#
# In the mixed method, a Raviart-Thomas field of lowest order on $K$ is
# $\boldsymbol\sigma = \mathbf{a} + b\, (\mathbf{x} - \mathbf{c}_K)$. Its
# hybrid form has a multiplier $\lambda_F$ on each facet, and three
# equations: the flux law tested with each $\boldsymbol\tau$ of $K$, the
# balance of $K$, and the continuity of the normal flux across each facet:
#
# $$
# \begin{aligned}
#   \int_K \kappa^{-1} \boldsymbol\sigma \cdot \boldsymbol\tau \,\mathrm{d}x
#     - p_K \int_K \nabla \cdot \boldsymbol\tau \,\mathrm{d}x
#     + \sum_{F \subset \partial K} \lambda_F \int_F \boldsymbol\tau \cdot
#     \mathbf{n}_{KF} \,\mathrm{d}s &= 0, \\
#   \int_K \nabla \cdot \boldsymbol\sigma \,\mathrm{d}x &= |K|\, f_K, \\
#   \sum_{K \supset F} \int_F \boldsymbol\sigma \cdot \mathbf{n}_{KF}
#     \,\mathrm{d}s &= 0.
# \end{aligned}
# $$ (volumes-mixed-hybridized)
#
# The balance gives $b = f_K / d$. A constant $\boldsymbol\tau$ gives
# $\mathbf{a} = -\kappa_K \nabla \lambda_K$, with the divergence theorem of
# {eq}`volumes-hybrid-mean-gradient`. For
# $\boldsymbol\tau = \mathbf{x} - \mathbf{c}_K$, the normal component on $F$
# is $\delta_K$, and $|F|\, \delta_K = d\, |K| / (d + 1)$ for every facet.
# The mean of the $\lambda_F$ is $\lambda_K(\mathbf{c}_K)$, so this test gives
# the cell value:
#
# $$
# \begin{aligned}
#   p_K &= \lambda_K(\mathbf{c}_K) + \frac{f_K M_K}{d^2 \kappa_K |K|}.
# \end{aligned}
# $$ (volumes-mixed-cell)
#
# It equals $u_K$ of {eq}`volumes-hybrid-mixed` where
# $W_K = d^2 \kappa_K |K|^2 / M_K$, that is for $\alpha = \alpha_K^*$. The
# flux through a facet of $K$ is
# $-\kappa_K |F| \nabla \lambda_K \cdot \mathbf{n}_{KF} + |K|\, f_K / (d + 1)$.
# Its continuity, summed with the weights $\mu_F$, is
# $\int_\Omega \kappa \nabla \lambda \cdot \nabla \mu \,\mathrm{d}x =
# \int_\Omega f \mu \,\mathrm{d}x$ again, so the multipliers are the facet
# unknowns of the hybrid scheme.
# ````
#
# ### The models of the hybrid scheme
#
# {py:class}`HybridStabilization <sumfem.models.HybridStabilization>` holds
# the second term of {eq}`volumes-hybrid-energy`, a
# {py:class}`Functional <sumfem.symbolic.Functional>` of both unknowns:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: HybridStabilization.functional
# :start-at: u, lam, domain
# :prepend: "class HybridStabilization(Functional):\n    def functional(self):"
# ```
#
# {py:class}`HybridDiffusion <sumfem.models.HybridDiffusion>` sums the
# {py:class}`Diffusion <sumfem.models.Diffusion>` of the facet unknowns, the
# first term, with the variation of the second:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: HybridDiffusion
# :start-at: def __init__
# :prepend: class HybridDiffusion(ResidualSum):
# ```
#
# The residual of the hybrid scheme keeps the reaction, the source and the
# upwinding of the two-point scheme. The hybrid diffusion replaces the two-point
# fluxes, their correction and the fit, and a condition of the facet
# unknowns replaces the boundary value:


# +
def create_hybrid_residual(u, facet_values, kappa, beta, mu, f, g):
    """Create the residual of the hybrid scheme and its boundary condition.

    Args:
        u: The cell unknowns, piecewise constant.
        facet_values: The facet unknowns, of the Crouzeix-Raviart element.
        kappa: The diffusivity, constant in each cell.
        beta: The velocity of the flow.
        mu: The reaction coefficient.
        f: The source.
        g: The boundary value.

    Returns:
        The residual, and the boundary condition of the facet unknowns.
    """
    model = (
        models.Reaction("reaction", {u: 1}, {}, forward_rate=mu)
        + models.Source("source", u, f)
        + models.HybridDiffusion("diffusion", u, facet_values, kappa)
        + models.InteriorUpwinding("interior_flow", u, beta)
        + models.InflowBoundary("inflow", u, beta, g)
    )
    return model, symbolic.DirichletBC(facet_values, "Boundary", g)


# -

# ### The hybrid scheme matches the corrected two-point fluxes
#
# We solve it at the slow flow on the warped meshes:

# +
u = symbolic.Field("u", domain, ("DG", 0))
facet_values = symbolic.Field("u_F", domain, ("CR", 1))
model, boundary = create_hybrid_residual(
    u, facet_values, kappa, flows["slow"], mu, sources["slow"], exacts["slow"]
)
errors["hybrid"], _ = compute_errors(
    "hybrid", model, [boundary], speeds["slow"], warped
)
# -

# The hybrid scheme converges at first order without any correction. Its
# errors are those of the corrected two-point fluxes to within a few percent,
# as the piecewise constants dominate the error of both:

# +
whole = errors["hybrid"][:, 0]
assert np.log2(whole[:-1] / whole[1:]).min() > 1 - 0.15
assert np.allclose(whole, errors["corrected"][:, 0], rtol=0.05)
# -

# The corrected two-point fluxes have a gradient of $d$ components in each
# cell, and the hybrid scheme one unknown on each facet. A mesh of triangles
# has about one and a half facets per cell, so the hybrid scheme has fewer
# unknowns:

# +
finest = warped[sizes[-1]].mesh
tdim = finest.topology.dim
finest.topology.create_entities(tdim - 1)
cells, facets = (finest.topology.index_map(d).size_global for d in (tdim, tdim - 1))
unknowns = {"corrected": (1 + tdim) * cells, "hybrid": cells + facets}
if MPI.COMM_WORLD.rank == 0:
    print(f"Unknowns on the finest mesh: {unknowns}")
assert unknowns["hybrid"] < unknowns["corrected"]
# -

# We also solve the hybrid scheme at both speeds on the crossed meshes:

# +
for case, speed in speeds.items():
    u = symbolic.Field("u", domain, ("DG", 0))
    facet_values = symbolic.Field("u_F", domain, ("CR", 1))
    model, boundary = create_hybrid_residual(
        u, facet_values, kappa, flows[case], mu, sources[case], exacts[case]
    )
    key = ("hybrid", case)
    errors[key], coarsest[key] = compute_errors(
        f"hybrid, {case} flow", model, [boundary], speed, meshes
    )
# -

# On these meshes, the correction of the two-point fluxes vanishes. The two
# schemes then agree to within a few percent at both speeds, over the whole
# square and upstream of the layer:

# +
for case in speeds:
    assert np.allclose(errors["hybrid", case], errors["two-point", case], rtol=0.02)
# -

# (volumes-comparison)=
# ## Comparison with continuous Galerkin
#
# The standard continuous Galerkin method of
# {ref}`weighted-continuous-galerkin` keeps only the terms in the cells, with
# the continuous Lagrange elements, takes $u = g$ at the degrees of freedom
# on the boundary, and has no upwinding:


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
    model = (
        models.Diffusion("diffusion", u, kappa)
        + models.ConvectiveAdvection("flow", u, beta)
        + models.Reaction("reaction", {u: 1}, {}, forward_rate=mu)
        + models.Source("source", u, f)
    )
    return model, [symbolic.DirichletBC(u, "Boundary", g)]


# -

# We solve it with elements of degree one at the fast flow on the crossed
# meshes:

# +
u = symbolic.Field("u", domain, ("Lagrange", 1))
model, bcs = create_continuous_galerkin_problem(
    u, kappa, flows["fast"], mu, sources["fast"], exacts["fast"]
)
key = ("CG", "fast")
errors[key], coarsest[key] = compute_errors(
    "CG1, fast flow", model, bcs, speeds["fast"], meshes
)
# -

# At the fast flow, both schemes of degree zero are more accurate than the
# continuous elements of degree one, over the whole square and upstream of
# the layer:

# +
for scheme in ("two-point", "hybrid"):
    assert np.all(errors[scheme, "fast"] < errors["CG", "fast"])
# -

# The solutions on the coarsest mesh at the fast flow, along a vertical line
# through the layer in the right half, where the diffusivity is smaller, with
# the exact solution. The schemes of degree zero are shown as points, which
# show their jumps between the cells:

# + tags=["hide-input"]
line_x = 0.7
exact_y = np.linspace(0.0, 1.0, 2001)
exact_u = create_exact_solution(
    (np.full_like(exact_y, line_x), exact_y), kappa_right, speeds["fast"], np
)
profiles = {}
for key in (("CG", "fast"), ("two-point", "fast"), ("hybrid", "fast")):
    points, values = evaluate_over_line(
        coarsest[key], [line_x, 0.0], [line_x, 1.0], 401
    )
    gathered = MPI.COMM_WORLD.gather((points[:, 1], values[:, 0]), root=0)
    if MPI.COMM_WORLD.rank == 0:
        y_values = np.concatenate([p for p, _ in gathered])
        u_values = np.concatenate([v for _, v in gathered])
        order = np.argsort(y_values)
        profiles[key] = (y_values[order], u_values[order])

if MPI.COMM_WORLD.rank == 0:
    fig, panels = plt.subplots(1, 2, figsize=(10, 4))
    continuous, constant = panels
    for ax in panels:
        ax.plot(exact_y, exact_u, "k-", label="exact")
        ax.set_xlabel("$y$")
    continuous.plot(*profiles["CG", "fast"], ".-", label="CG1")
    # Crosses at every sixth point, so the dots underneath show between them
    for scheme, marker, every in (("two-point", ".", 1), ("hybrid", "x", 6)):
        constant.plot(
            *profiles[scheme, "fast"],
            marker,
            markersize=4 if marker == "x" else 2,
            markevery=every,
            linestyle="none",
            label=scheme,
        )
    continuous.set_ylabel(f"$u({line_x}, y)$")
    continuous.set_title("Continuous Galerkin, fast flow")
    constant.set_title("Degree zero, fast flow")
    for ax in panels:
        ax.legend()
    plt.show()
# -

# The continuous solution alternates from one node to the next along the
# whole line, far above the exact one. The schemes of degree zero follow the
# exact solution in steps of one value per cell up to the layer, and miss
# only its drop to the boundary value within the last cell. The two schemes
# lie on top of each other.
#
# In conclusion, the two-point fluxes make a finite volume scheme of first
# order, which needs the non-orthogonal correction where the facets are not
# orthogonal to the segments between the centroids. Hybrid finite volumes,
# with one unknown on each facet, reach the same accuracy without a
# correction, and with fewer unknowns. Both keep the error of an unresolved
# layer in the layer, where continuous Galerkin without upwinding spreads it
# over the whole domain.

# ## References
#
# ```{footbibliography}
# ```
