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

# # Two-point finite volumes
#
# Of degree zero, the discontinuous Galerkin method of
# {doc}`02_weighted_averages` is a finite volume scheme. Its unknown is
# constant in each cell and has no gradient there, so the diffusion needs
# fluxes between the values of neighbouring cells. We derive the two-point
# fluxes, and their correction on meshes whose facets are not orthogonal to
# the segments between the centroids. We test them on the test problem of
# {doc}`01_continuous_galerkin`, on crossed and on warped meshes.
#
# ## Constant test functions leave only the reaction and the source in the cells
#
# We solve the problem {eq}`galerkin-problem` of
# {doc}`01_continuous_galerkin` on a polyhedral domain
# $\Omega \subset \mathbb{R}^d$. A mesh $\mathcal{K}$ of simplices fits the
# parts of $\Omega$ on which the diffusivity $\kappa$ is constant. Each
# interior facet of the set $\mathcal{F}_I$ is shared by two cells $K^\pm$,
# with the normal $\mathbf{n}$ out of $K^+$ and the jump
# $[\![q]\!] = q^+ - q^-$. Each boundary facet of the set $\mathcal{F}_B$ has
# the outward normal $\mathbf{n}$. The unknown and the test functions are
# constant in each cell:
#
# $$
# \begin{aligned}
#   V_h^0 &= \left\{ w \in L^2(\Omega) :
#     w|_K \in \mathbb{P}_0(K) \text{ for all } K \in \mathcal{K} \right\}.
# \end{aligned}
# $$ (volumes-space)
#
# Tested with a function of $V_h^0$, the gradients in the cells vanish. Of
# the terms in the cells, only the reaction and the source remain:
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
# {doc}`02_weighted_averages`. For degree zero, these terms are the upwind
# finite volume scheme of Section 9.2 of {footcite}`EYMARD2000713`. The
# diffusion needs terms on the facets, which we derive next.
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

# ## Two-point fluxes carry the diffusion across the facets
#
# The two-point fluxes of finite volumes take the difference of the values in
# the two cells of a facet, with harmonic weights where the diffusivity jumps
# (Section 7.1 of {footcite}`EYMARD2000713`). On a simplex $K$, the centroid
# $\mathbf{c}_K$ lies at $1 / (d + 1)$ of the height of $K$ over its facet
# $F$. This height is $d\, |K| / |F|$, so the distance from the centroid to
# the facet depends on the facet:
#
# $$
# \begin{aligned}
#   \delta_{KF} &= \frac{d}{d + 1}\, \frac{|K|}{|F|}.
# \end{aligned}
# $$ (volumes-distance)
#
# Over these distances, the diffusivities $\kappa^\pm$ of the two cells of an
# interior facet act in series, with the transmissibility
#
# $$
# \begin{aligned}
#   T &= \frac{1}{\delta_{K^+F} / \kappa^+ + \delta_{K^-F} / \kappa^-}.
# \end{aligned}
# $$ (volumes-transmissibility)
#
# The two-point fluxes are the transmissibility times the jump on the
# interior facets, and $\kappa / \delta_{KF}$ times the misfit to the
# boundary value on the boundary facet $F$ of a cell $K$:
#
# $$
# \begin{aligned}
#   a_I^0(u, w) &= \sum_{F \in \mathcal{F}_I} \int_F
#     T\, [\![u]\!]\, [\![w]\!] \,\mathrm{d}s, \\
#   a_B^0(u, w) &= \sum_{F \in \mathcal{F}_B} \int_F
#     \frac{\kappa}{\delta_{KF}}\, (u - g)\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-two-point)
#
# {py:func}`~sumfem.models.centroid_to_facet_distance` computes
# $\delta_{KF}$:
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

# ### A gradient in each cell corrects the fluxes on non-orthogonal meshes
#
# The two-point flux is consistent only where the segment between the
# centroids $\mathbf{c}^\pm$ of the two cells of a facet is orthogonal to the
# facet (Definition 9.1 of {footcite}`EYMARD2000713`). Elsewhere, the
# over-relaxed correction of Jasak {footcite}`Jasak1996` splits the normal
# into the direction $\mathbf{d}$ of that segment and a remainder $\mathbf{k}$
# along the facet (Eqs. (3)-(4) of {footcite}`Darwish2017`):
#
# $$
# \begin{aligned}
#   \mathbf{d} &= \mathbf{c}^- - \mathbf{c}^+, \\
#   \mathbf{k} &= \mathbf{n} - \frac{\mathbf{d}}{\mathbf{d} \cdot \mathbf{n}}.
# \end{aligned}
# $$ (volumes-normal-split)
#
# On a boundary facet, the point $\mathbf{x}$ of the facet takes the place of
# the other centroid (Eqs. (24)-(25) of {footcite}`Darwish2017`):
#
# $$
# \begin{aligned}
#   \mathbf{k}_B &= \mathbf{n}
#     - \frac{\mathbf{x} - \mathbf{c}_K}{(\mathbf{x} - \mathbf{c}_K) \cdot \mathbf{n}}.
# \end{aligned}
# $$ (volumes-boundary-split)
#
# The two-point flux takes the part along $\mathbf{d}$. The correction takes
# the part along $\mathbf{k}$ with a gradient $\mathbf{G}$ of $u$ in each
# cell, and with the diffusivity $\kappa_T$ of the two-point flux:
#
# $$
# \begin{aligned}
#   \kappa_T &= T\, (\delta_{K^+F} + \delta_{K^-F}), \\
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

# ### A least-squares fit gives the gradient
#
# The gradient is a second unknown, which we fit in each cell $K$ by least
# squares. The fit takes the values in the cells $\mathcal{N}(K)$ that share
# a facet with $K$, and the boundary value $g$ at the points $\mathbf{x}$ of
# the boundary facets of $K$:
#
# $$
# \begin{aligned}
#   \mathbf{G}_K &= \operatorname*{arg\,min}_{\mathbf{G}} \Biggl(
#     \sum_{K' \in \mathcal{N}(K)}
#     \frac{\left( \mathbf{G} \cdot (\mathbf{c}_{K'} - \mathbf{c}_K)
#     - (u_{K'} - u_K) \right)^2}{|\mathbf{c}_{K'} - \mathbf{c}_K|^2} \\
#     &\quad + \sum_{F \in \mathcal{F}_B,\, F \subset \partial K}
#     \frac{1}{|F|} \int_F
#     \frac{\left( \mathbf{G} \cdot (\mathbf{x} - \mathbf{c}_K)
#     - (g - u_K) \right)^2}{|\mathbf{x} - \mathbf{c}_K|^2} \,\mathrm{d}s
#     \Biggr).
# \end{aligned}
# $$ (volumes-gradient)
#
# The fit is exact for linear functions. The sum it minimizes, over the
# facets of all the cells, is a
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

# ### The scheme solves for the cell values and the gradients
#
# The two-point scheme sums the cells {eq}`volumes-cells`, the two-point
# fluxes {eq}`volumes-two-point`, their correction {eq}`volumes-correction`
# and the flow. We seek $u \in V_h^0$ and $\mathbf{G} \in (V_h^0)^d$ such
# that
#
# $$
# \begin{aligned}
#   a_\mathcal{K}^0(u, w) + a_I^0(u, w) + a_B^0(u, w) + c(\mathbf{G}, w)
#     + b_I(u, w) + b_B(u, w) &= 0 \text{ for all } w \in V_h^0,
# \end{aligned}
# $$ (volumes-two-point-scheme)
#
# and such that $\mathbf{G}$ solves the normal equations of the fit
# {eq}`volumes-gradient`. The residual is the sum of the models of these
# terms and the variation of the misfit in the gradient. We can turn the
# correction off, to see what it does:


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

# ## The test problem with a boundary layer
#
# We take the test problem of {doc}`01_continuous_galerkin`. On the unit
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
# outflow $y = 1$, of the width $\ell = \kappa / b$ on each half, see
# {numref}`jump-solution-figure`. It is continuous with its flux across the
# jump of the diffusivity. We write it in UFL for the models and the error,
# or in NumPy for the figures:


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
# centroids of the two cells of each facet is orthogonal to the facet, by
# symmetry, so the correction {eq}`volumes-correction` vanishes. Warping the
# meshes tilts the facets, while it keeps the boundary and the line between
# the halves in place:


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

# We plot the coarsest of the warped meshes:

# + tags=["hide-input"]
if MPI.COMM_WORLD.rank == 0:
    coarse = create_meshes(sizes[:1], warp, MPI.COMM_SELF)[sizes[0]].mesh
    points = coarse.geometry.x
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.triplot(points[:, 0], points[:, 1], coarse.geometry.dofmaps[0], linewidth=0.5)
    ax.axvline(0.5, color="k", linestyle="--")
    ax.set(xlabel="$x$", ylabel="$y$", aspect="equal")
    plt.show()
# -

# ## Errors over the whole square and upstream of the layer
#
# We solve each scheme on each mesh as in {doc}`01_continuous_galerkin`. We
# set the diffusivity by interpolating a conditional on the coordinates,
# which gives each cell the value of its half. We measure the error of the
# cell values in the $L^2$ norm over the whole square, and over the region
# upstream of the layer, below a horizontal line on facets of every mesh. The
# function prints the errors and their rates, and returns the solution on the
# coarsest mesh for a plot:

# +
kappa_of_halves = ufl.conditional(ufl.lt(x[0], 0.5), kappa_left, kappa_right)
known = {kappa: kappa_of_halves}
upstream_top = 0.75


def compute_errors(label, model, bcs, speed, meshes):
    """Solve on each mesh, print the errors and their rates, and return them.

    Args:
        label: The name of the scheme and the flow in the printout.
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

# ## Two-point fluxes converge at first order on crossed meshes
#
# We solve the two-point scheme at both speeds on the crossed meshes, where
# the correction vanishes, so we turn it off. We print the mesh Péclet
# numbers {eq}`galerkin-peclet` of the right half:

# +
errors, coarsest = {}, {}
for case, speed in speeds.items():
    if MPI.COMM_WORLD.rank == 0:
        peclet = [speed / (2 * n * kappa_right) for n in sizes]
        print(f"{case} flow, mesh Peclet numbers {np.round(peclet, 3)}")
    u = symbolic.Field("u", domain, ("DG", 0))
    model = create_two_point_residual(
        u, kappa, flows[case], mu, sources[case], exacts[case], centroids, False
    )
    key = ("two-point", case)
    errors[key], coarsest[key] = compute_errors(
        f"two-point, {case} flow", model, [], speed, meshes
    )
# -

# At the slow flow, the scheme converges at first order across the jump. At
# the fast flow, no mesh resolves the layer. Yet the scheme still converges
# at first order, over the whole square and upstream of the layer. The layer
# is far thinner than a cell, so its own error weighs little in the $L^2$
# norm. The upwinding lets the cell values follow the solution up to the
# layer, and the error of a constant in each cell dominates:

# +
for case, regions in (("slow", [0]), ("fast", [0, 1])):
    for column in regions:
        error = errors["two-point", case][:, column]
        assert np.log2(error[:-1] / error[1:]).min() > 1 - 0.15
# -

# We plot the solution on the coarsest mesh at the fast flow along a vertical
# line through the layer, in the right half where the diffusivity is smaller,
# together with the exact solution. We draw the solution as points, so that
# its jumps between cells show:

# + tags=["hide-input"]
line_x = 0.7
exact_y = np.linspace(0.0, 1.0, 2001)
exact_u = create_exact_solution(
    (np.full_like(exact_y, line_x), exact_y), kappa_right, speeds["fast"], np
)
points, values = evaluate_over_line(
    coarsest["two-point", "fast"], [line_x, 0.0], [line_x, 1.0], 401
)
gathered = MPI.COMM_WORLD.gather((points[:, 1], values[:, 0]), root=0)
if MPI.COMM_WORLD.rank == 0:
    y_values = np.concatenate([p for p, _ in gathered])
    u_values = np.concatenate([v for _, v in gathered])
    order = np.argsort(y_values)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(exact_y, exact_u, "k-", label="exact")
    ax.plot(
        y_values[order],
        u_values[order],
        ".",
        markersize=2,
        linestyle="none",
        label="two-point",
    )
    ax.set(xlabel="$y$", ylabel=f"$u({line_x}, y)$")
    ax.set_title("Two-point fluxes, fast flow")
    ax.legend()
    plt.show()
# -

# The solution follows the exact solution in steps of one value per cell up
# to the layer, and misses only its drop to the boundary value within the
# last cell.
#
# ## The correction restores first order on warped meshes
#
# We solve the two-point scheme with the correction on the warped meshes at
# both speeds. At the slow flow, where the diffusion matters, we also solve
# it without the correction:

# +
runs = (("corrected", "slow"), ("corrected", "fast"), ("uncorrected", "slow"))
for label, case in runs:
    u = symbolic.Field("u", domain, ("DG", 0))
    model = create_two_point_residual(
        u,
        kappa,
        flows[case],
        mu,
        sources[case],
        exacts[case],
        centroids,
        correct=label == "corrected",
    )
    key = (label, case)
    errors[key], coarsest[key] = compute_errors(
        f"{label}, {case} flow", model, [], speeds[case], warped
    )
# -

# With the correction, the scheme converges at first order at both speeds,
# as on the crossed meshes. Without it, the scheme loses first order at the
# slow flow, since the two-point fluxes alone are not consistent on these
# meshes:

# +
for case, regions in (("slow", [0]), ("fast", [0, 1])):
    for column in regions:
        error = errors["corrected", case][:, column]
        assert np.log2(error[:-1] / error[1:]).min() > 1 - 0.15
uncorrected = errors["uncorrected", "slow"][:, 0]
assert np.log2(uncorrected[:-1] / uncorrected[1:]).min() < 1 - 0.15
# -

# In conclusion, the two-point fluxes make a finite volume scheme of first
# order. Where the flow dominates and no mesh resolves the layer, the
# upwinding lets the cell values follow the solution up to the layer. Where
# the facets are not orthogonal to the segments between the centroids, the
# scheme needs the non-orthogonal correction, with a gradient fitted in each
# cell. {doc}`04_hybrid_finite_volumes` derives a scheme that needs no
# correction, and {doc}`05_comparison` compares the methods.

# ## References
#
# ```{footbibliography}
# ```
