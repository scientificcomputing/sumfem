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

# # Comparison of the methods
#
# We compare the methods of this part on the test problem of
# {doc}`01_continuous_galerkin`: continuous Galerkin, discontinuous Galerkin
# with the weighted averages of {doc}`02_weighted_averages`, and the
# two-point and hybrid finite volumes of {doc}`03_two_point_fluxes` and
# {doc}`04_hybrid_finite_volumes`. Each tutorial runs here as it is, and we
# compare the errors that it computes. The finite volume schemes run on
# warped meshes, so we also solve continuous Galerkin on these meshes.
#
# The modules that are used are imported:

# +
import contextlib
import io
import runpy
from pathlib import Path
from unittest import mock

from mpi4py import MPI

import matplotlib.pyplot as plt
import numpy as np
import sympy.physics.units as syu
import ufl

from sumfem import discrete, solvers, symbolic
from sumfem.post_processing import evaluate_over_line, norm

# -

# ## Each tutorial runs here unchanged
#
# We run each tutorial with {py:func}`runpy.run_path`, which returns its
# global variables, and silence its printouts and figures:


# +
def run_tutorial(name):
    """Run a tutorial of this part, without its printouts and figures.

    Args:
        name: The file name of the tutorial, in the folder of this one.

    Returns:
        The global variables of the tutorial after the run.
    """
    folder = Path(__file__).parent if "__file__" in globals() else Path.cwd()
    with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(plt, "show"):
        variables = runpy.run_path(str(folder / name))
    plt.close("all")
    return variables


galerkin, weighted, two_point, hybrid = (
    run_tutorial(name)
    for name in (
        "01_continuous_galerkin.py",
        "02_weighted_averages.py",
        "03_two_point_fluxes.py",
        "04_hybrid_finite_volumes.py",
    )
)
# -

# Each tutorial keeps its errors and its solutions on the coarsest mesh in
# dictionaries whose keys name the method and the flow. We merge them:

# +
errors, coarsest = {}, {}
for variables in (galerkin, weighted, two_point, hybrid):
    errors.update(variables["errors"])
    coarsest.update(variables["coarsest"])
# -

# ## Continuous Galerkin runs on the warped meshes too
#
# Continuous Galerkin and discontinuous Galerkin run on the crossed meshes,
# and the corrected two-point fluxes and the hybrid scheme on the warped
# meshes. We solve continuous Galerkin of degree one at the fast flow on the
# warped meshes too, with the functions of {doc}`01_continuous_galerkin`:

# +
warped = hybrid["warped"]
u = symbolic.Field("u", galerkin["domain"], ("Lagrange", 1))
model, bcs = galerkin["create_continuous_galerkin_problem"](
    u,
    galerkin["kappa"],
    galerkin["flows"]["fast"],
    galerkin["mu"],
    galerkin["sources"]["fast"],
    galerkin["exacts"]["fast"],
)
key = ("CG", "fast", 1, "warped")
errors[key], coarsest[key] = galerkin["compute_errors"](
    "CG1, fast flow, warped meshes", model, bcs, galerkin["speeds"]["fast"], warped
)
# -

# (comparison-errors)=
# ## Discontinuous Galerkin has the smallest errors at the fast flow
#
# At the fast flow, no mesh resolves the layer. We plot the errors of the
# methods against the cell size $1/n$, over the whole square and upstream of
# the layer. Solid lines mark the crossed meshes, and dashed lines the warped
# meshes:

# + tags=["hide-input"]
cell_sizes = 1 / np.array(galerkin["sizes"])
# The label, key, colour, marker and line style of each method
methods = (
    ("CG1, crossed", ("CG", "fast", 1), "C0", "o", "-"),
    ("CG2, crossed", ("CG", "fast", 2), "C1", "s", "-"),
    ("DG1, crossed", ("DG", "fast", 1), "C2", "^", "-"),
    ("DG2, crossed", ("DG", "fast", 2), "C3", "v", "-"),
    ("CG1, warped", ("CG", "fast", 1, "warped"), "C0", "o", "--"),
    ("corrected two-point, warped", ("corrected", "fast"), "C4", "D", "--"),
    ("hybrid, warped", ("hybrid", "fast"), "C5", "x", "--"),
)
if MPI.COMM_WORLD.rank == 0:
    fig, panels = plt.subplots(
        1, 2, figsize=(12, 4.5), sharey=True, layout="constrained"
    )
    for column, (ax, region) in enumerate(zip(panels, ("Whole square", "Upstream"))):
        for label, key, color, marker, line in methods:
            ax.loglog(
                cell_sizes,
                errors[key][:, column],
                color=color,
                marker=marker,
                linestyle=line,
                markerfacecolor="none" if marker == "D" else color,
                markersize=8 if marker == "D" else 6,
                label=label,
            )
        ax.set(xlabel="cell size $1/n$", title=f"{region}, fast flow")
        ax.set_xticks(cell_sizes, [f"1/{n}" for n in galerkin["sizes"]])
        ax.minorticks_off()
    panels[0].set_ylabel("$L^2$ error")
    fig.legend(*panels[0].get_legend_handles_labels(), loc="outside right center")
    plt.show()
# -

# Over the whole square, the error of discontinuous Galerkin hardly changes
# as the mesh is refined, since no mesh resolves the layer. Upstream of the
# layer, it decreases at the full order. In both regions, discontinuous
# Galerkin has the smallest errors of all the methods, and is far more
# accurate than continuous Galerkin of the same degree:

# +
others = [key for _, key, *_ in methods if key[0] != "DG"]
for degree in (1, 2):
    dg = errors["DG", "fast", degree]
    assert np.all(dg < errors["CG", "fast", degree] / 10)
    assert all(np.all(dg < errors[key]) for key in others)
# -

# On the same warped meshes, both finite volume schemes, of degree zero, are
# more accurate than continuous Galerkin of degree one:

# +
for scheme in ("corrected", "hybrid"):
    assert np.all(errors[scheme, "fast"] < errors["CG", "fast", 1, "warped"])
# -

# ## The hybrid scheme matches the corrected two-point fluxes
#
# On the warped meshes, the hybrid scheme reaches the errors of the corrected
# two-point fluxes to within a few percent at both speeds, over the whole
# square and upstream of the layer, without a correction:

# +
for case in ("slow", "fast"):
    assert np.allclose(errors["hybrid", case], errors["corrected", case], rtol=0.02)
# -

# The corrected two-point fluxes have a gradient of $d$ components in each
# cell, and the hybrid scheme one unknown on each facet. A mesh of triangles
# has about one and a half facets per cell, so the hybrid scheme has fewer
# unknowns. We count the unknowns of the finite volume schemes on the finest
# warped mesh, with those of continuous Galerkin and discontinuous Galerkin of
# degree one on a mesh of the same cells:

# +
finest = warped[galerkin["sizes"][-1]].mesh
tdim = finest.topology.dim
finest.topology.create_entities(tdim - 1)
vertices, facets, cells = (
    finest.topology.index_map(d).size_global for d in (0, tdim - 1, tdim)
)
unknowns = {
    "CG1": vertices,
    "DG1": (tdim + 1) * cells,
    "corrected": (1 + tdim) * cells,
    "hybrid": cells + facets,
}
if MPI.COMM_WORLD.rank == 0:
    print(f"Unknowns on the finest mesh: {unknowns}")
assert unknowns["hybrid"] < unknowns["corrected"]
# -

# ## The solutions through the layer
#
# We plot the solutions on the coarsest meshes at the fast flow along a
# vertical line through the layer, in the right half where the diffusivity
# is smaller, together with the exact solution. We draw the discontinuous
# solutions as points, so that their jumps between cells show:

# + tags=["hide-input"]
line_x = 0.7
speed = galerkin["speeds"]["fast"]
exact_y = np.linspace(0.0, 1.0, 2001)
exact_u = galerkin["create_exact_solution"](
    (np.full_like(exact_y, line_x), exact_y), galerkin["kappa_right"], speed, np
)
keys = [
    ("CG", "fast", 1),
    ("DG", "fast", 1),
    ("DG", "fast", 2),
    ("corrected", "fast"),
    ("hybrid", "fast"),
]
profiles = {}
for key in keys:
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
    fig, panels = plt.subplots(1, 3, figsize=(15, 4))
    continuous, discontinuous, volumes = panels
    for ax in panels:
        ax.plot(exact_y, exact_u, "k-", label="exact")
        ax.set_xlabel("$y$")
    continuous.plot(*profiles["CG", "fast", 1], ".-", label="CG1, crossed")
    # Sparse crosses, so that the dots underneath show between them
    pairs = (
        (discontinuous, ("DG", "fast", 1), "DG1, crossed", "x", 6),
        (discontinuous, ("DG", "fast", 2), "DG2, crossed", ".", 1),
        (volumes, ("corrected", "fast"), "corrected two-point, warped", ".", 1),
        (volumes, ("hybrid", "fast"), "hybrid, warped", "x", 6),
    )
    for ax, key, label, marker, every in pairs:
        ax.plot(
            *profiles[key],
            marker,
            markersize=4 if marker == "x" else 2,
            markevery=every,
            linestyle="none",
            label=label,
        )
    continuous.set_ylabel(f"$u({line_x}, y)$")
    continuous.set_title("Continuous Galerkin")
    discontinuous.set_title("Discontinuous Galerkin")
    volumes.set_title("Finite volumes")
    for ax in panels:
        ax.legend()
    plt.show()
# -

# The continuous solutions alternate from one node to the next along the
# whole line, far above the exact one. The discontinuous
# ones follow the exact solution up to the layer, and miss only its drop to
# the boundary value within the last cell. The finite volume schemes do so
# in steps of one value per cell, and lie on top of each other.
#
# (comparison-depletion)=
# ## Finite volumes keep a depleted concentration non-negative
#
# The $L^2$ error does not show whether a method keeps a concentration
# within its bounds. A concentration must stay positive, as it enters
# logarithms in the Nernst equation and in the Butler-Volmer kinetics of a
# battery. Every method of this part is linear, as its discrete solution
# depends linearly on the data. By Godunov's theorem, a linear scheme that
# creates no new extrema is at most first order accurate
# {footcite}`Godunov1959`. Nonlinear limiters keep discontinuous Galerkin of
# higher order within the bounds {footcite}`ZhangShu2010,Srinivasan2018,Chen2016`,
# and these limiters keep the bounds for explicit time steps, under a
# restriction on their size. We solve with Newton's method instead.
# The two-point fluxes create no new extrema on orthogonal meshes. The
# corrected and the hybrid schemes have no such guarantee on warped meshes,
# so we test them.
#
# The test is a concentration that a reaction consumes as it diffuses into
# an electrode at $x = 0$, while the electrolyte flows along the electrode
# with $\boldsymbol\beta = (0, b)$. With a constant diffusivity, the
# concentration decays over the width $\ell$ of the layer:
#
# $$
# \begin{aligned}
#   \ell &= \sqrt{\kappa / \mu}, \\
#   u &= e^{-x / \ell}.
# \end{aligned}
# $$ (comparison-depletion-solution)
#
# It solves {eq}`galerkin-problem` with $f = 0$, since
# $\boldsymbol\beta \cdot \nabla u = 0$ and $\kappa\, \partial_x^2 u = \mu u$.
# Its values lie between zero and one, and are close to zero everywhere but
# near the electrode. We take a layer that is thinner than a cell on every
# mesh, and print its width in cells:

# +
kappa_value, reaction, speed = 0.01, 100.0, 1.0
m, s = syu.meter, syu.second
domain = symbolic.Domain("square", "triangle")
x = ufl.SpatialCoordinate(domain)
kappa = symbolic.Parameter("kappa", domain, default=kappa_value, unit=m**2 / s)
mu = symbolic.Parameter("mu", domain, default=reaction, unit=1 / s)
b = symbolic.Parameter("b", domain, default=speed, unit=m / s)
flow = b * ufl.as_vector((0.0, 1.0))
width = np.sqrt(kappa_value / reaction)
in_cells = np.round(width * np.array(galerkin["sizes"]), 2)
if MPI.COMM_WORLD.rank == 0:
    print(f"Width of the layer in cells: {in_cells}")
# -

# The solution is a function of the coordinates, the diffusivity and the
# reaction coefficient, in UFL or in NumPy. The source follows from it as in
# {doc}`01_continuous_galerkin`, and vanishes:


# +
def create_depletion(x, kappa, mu, module=ufl):
    """Create the concentration of the depletion layer at x = 0.

    Args:
        x: The spatial coordinates.
        kappa: The diffusivity.
        mu: The reaction coefficient.
        module: The module of the functions, ``ufl`` or ``numpy``.

    Returns:
        The concentration.
    """
    return module.exp(-x[0] * module.sqrt(mu / kappa))


exact = create_depletion(x, kappa, mu)
source = -ufl.div(kappa * ufl.grad(exact)) + ufl.dot(flow, ufl.grad(exact)) + mu * exact
# -

# We solve each method on each warped mesh, and measure the $L^2$ error and
# the lowest value of the unknowns. For degree one, the lowest value of the
# unknowns is the lowest value of the solution:


# +
def compute_depletion(label, model, bcs, meshes):
    """Solve on each mesh, print the errors and lowest values, and return them.

    Args:
        label: The name of the method in the printout.
        model: The model of the method.
        bcs: Its boundary conditions.
        meshes: The meshes, coarsest first.

    Returns:
        The $L^2$ error and the lowest value of the unknowns, a row per mesh,
        and the solution on the coarsest mesh.
    """
    rows, solutions = [], []
    for marked in meshes.values():
        maps = discrete.DomainMaps({domain: marked})
        disc = discrete.discretize([model, *bcs], maps)
        solution = solvers.Solver(disc[model], bcs).solve()[0]
        y = ufl.SpatialCoordinate(marked.mesh)
        error = norm(solution - create_depletion(y, kappa_value, reaction))
        index_map = solution.function_space.dofmap.index_map
        owned = solution.x.array[: index_map.size_local]
        lowest = MPI.COMM_WORLD.allreduce(owned.min(), op=MPI.MIN)
        rows.append((error, lowest))
        solutions.append(solution)
    rows = np.array(rows)
    if MPI.COMM_WORLD.rank == 0:
        print(f"{label}: errors {rows[:, 0]}, lowest values {rows[:, 1]}")
    return rows, solutions[0]


depletion, depleted = {}, {}
for degree in (1, 2):
    u = symbolic.Field("u", domain, ("Lagrange", degree))
    model, bcs = galerkin["create_continuous_galerkin_problem"](
        u, kappa, flow, mu, source, exact
    )
    label = f"CG{degree}"
    depletion[label], depleted[label] = compute_depletion(label, model, bcs, warped)
for degree in (1, 2):
    u = symbolic.Field("u", domain, ("DG", degree))
    model = weighted["create_weighted_average_residual"](
        u, kappa, flow, mu, source, exact, 10.0 * degree**2
    )
    label = f"DG{degree}"
    depletion[label], depleted[label] = compute_depletion(label, model, [], warped)
u = symbolic.Field("u", domain, ("DG", 0))
model = two_point["create_two_point_residual"](
    u, kappa, flow, mu, source, exact, domain.centroids
)
depletion["corrected"], depleted["corrected"] = compute_depletion(
    "corrected two-point", model, [], warped
)
facet_values = symbolic.Field("u_F", domain, ("CR", 1))
model, boundary = hybrid["create_hybrid_residual"](
    u, facet_values, kappa, flow, mu, source, exact
)
depletion["hybrid"], depleted["hybrid"] = compute_depletion(
    "hybrid", model, [boundary], warped
)
# -

# We plot the solutions on the coarsest mesh along a horizontal line through
# the layer, together with the exact solution:

# + tags=["hide-input"]
line_y, line_end = 0.5, 0.3
exact_x = np.linspace(0.0, line_end, 601)
exact_c = create_depletion((exact_x,), kappa_value, reaction, np)
profiles = {}
for label in ("CG1", "DG1", "corrected", "hybrid"):
    points, values = evaluate_over_line(
        depleted[label], [0.0, line_y], [line_end, line_y], 301
    )
    gathered = MPI.COMM_WORLD.gather((points[:, 0], values[:, 0]), root=0)
    if MPI.COMM_WORLD.rank == 0:
        x_values = np.concatenate([p for p, _ in gathered])
        c_values = np.concatenate([v for _, v in gathered])
        order = np.argsort(x_values)
        profiles[label] = (x_values[order], c_values[order])

if MPI.COMM_WORLD.rank == 0:
    fig, panels = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    galerkin_panel, volumes_panel = panels
    for ax in panels:
        ax.axhline(0.0, color="0.6", linewidth=0.8)
        ax.plot(exact_x, exact_c, "k-", label="exact")
        ax.set_xlabel("$x$")
    for ax, label, marker in (
        (galerkin_panel, "CG1", ".-"),
        (galerkin_panel, "DG1", "x"),
        (volumes_panel, "corrected", "."),
        (volumes_panel, "hybrid", "x"),
    ):
        ax.plot(*profiles[label], marker, markersize=4, label=label)
    galerkin_panel.set_ylabel(f"$u(x, {line_y})$")
    galerkin_panel.set_title("Galerkin methods, warped meshes")
    volumes_panel.set_title("Finite volumes, warped meshes")
    for ax in panels:
        ax.legend()
    plt.show()
# -

# On the two coarsest meshes, continuous and discontinuous Galerkin of degree
# one undershoot to clearly negative values next to the layer. Of degree two,
# they undershoot slightly on the coarsest mesh. Both finite volume schemes
# keep every cell value non-negative on every mesh, up to a tiny tolerance:

# +
for label in ("CG1", "DG1"):
    assert np.all(depletion[label][:2, 1] < -0.01)
for label in ("CG2", "DG2"):
    assert depletion[label][0, 1] < 0.0
for label in ("corrected", "hybrid"):
    assert np.all(depletion[label][:, 1] > -1e-8)
# -

# Discontinuous Galerkin still has the smaller $L^2$ error. Its undershoot is
# local, and the finite volume schemes spread the layer over the first cell:

# +
for degree in (1, 2):
    for scheme in ("corrected", "hybrid"):
        dg = depletion[f"DG{degree}"][:, 0]
        assert np.all(dg < depletion[scheme][:, 0])
# -

# ## Conclusion
#
# Every method converges at its full order where the mesh resolves the
# layer, as {doc}`01_continuous_galerkin` to {doc}`04_hybrid_finite_volumes`
# show. At the fast flow, no mesh resolves the layer. Discontinuous Galerkin
# then has the smallest errors, over the whole square and upstream of the
# layer. On the same warped meshes, both finite volume schemes are more
# accurate than continuous Galerkin of degree one. The hybrid scheme reaches
# the errors of the corrected two-point fluxes without a correction, and with
# fewer unknowns.
#
# Where a concentration is depleted in a layer thinner than a cell, the
# Galerkin methods go negative, clearly so at degree one, and the finite
# volume schemes stay non-negative. A battery model, which takes logarithms of the
# concentrations and is solved with Newton's method, therefore trades the
# accuracy of discontinuous Galerkin for the bounds of finite volumes, unless
# it adds a nonlinear limiter.
#
# ## References
#
# ```{footbibliography}
# ```
