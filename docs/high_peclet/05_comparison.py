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
# compare the errors that it computes.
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

from sumfem.post_processing import evaluate_over_line

# -

# ## Running the tutorials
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


tutorials = [
    run_tutorial(name)
    for name in (
        "01_continuous_galerkin.py",
        "02_weighted_averages.py",
        "03_two_point_fluxes.py",
        "04_hybrid_finite_volumes.py",
    )
]
# -

# Each tutorial keeps its errors and its solutions on the coarsest mesh in
# dictionaries whose keys name the method. We merge them:

# +
errors, coarsest = {}, {}
for variables in tutorials:
    errors.update(variables["errors"])
    coarsest.update(variables["coarsest"])
galerkin, hybrid = tutorials[0], tutorials[3]
# -

# (comparison-errors)=
# ## Errors at the fast flow
#
# At the fast flow, no mesh resolves the layer. We plot the errors of every
# method against the cell size $1/n$, over the whole square and upstream of
# the layer:

# + tags=["hide-input"]
cell_sizes = 1 / np.array(galerkin["sizes"])
methods = {
    "CG1": ("CG", "fast", 1),
    "CG2": ("CG", "fast", 2),
    "DG1": ("DG", "fast", 1),
    "DG2": ("DG", "fast", 2),
    "two-point": ("two-point", "fast"),
    "hybrid": ("hybrid", "fast"),
}
if MPI.COMM_WORLD.rank == 0:
    fig, panels = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for column, (ax, region) in enumerate(zip(panels, ("Whole square", "Upstream"))):
        for (label, key), marker in zip(methods.items(), "os^vDx"):
            ax.loglog(cell_sizes, errors[key][:, column], f"{marker}-", label=label)
        ax.set(xlabel="cell size $1/n$", title=f"{region}, fast flow")
        ax.set_xticks(cell_sizes, [f"1/{n}" for n in galerkin["sizes"]])
        ax.minorticks_off()
    panels[0].set_ylabel("$L^2$ error")
    panels[0].legend(loc="lower left", ncols=2)
    plt.show()
# -

# Over the whole square, the error of discontinuous Galerkin hardly changes
# as the mesh is refined, since no mesh resolves the layer. Upstream of the
# layer, it decreases at the full order. Discontinuous Galerkin is far more
# accurate than continuous Galerkin of the same degree in both regions:

# +
for degree in (1, 2):
    assert np.all(errors["DG", "fast", degree] < errors["CG", "fast", degree] / 10)
# -

# Both finite volume schemes, of degree zero, are more accurate than
# continuous Galerkin of degree one:

# +
for scheme in ("two-point", "hybrid"):
    assert np.all(errors[scheme, "fast"] < errors["CG", "fast", 1])
# -

# ## Hybrid finite volumes and corrected two-point fluxes
#
# On the warped meshes at the slow flow, the hybrid scheme reaches the
# errors of the corrected two-point fluxes to within a few percent, without
# a correction, as the piecewise constants dominate the error of both:

# +
assert np.allclose(errors["warped"][:, 0], errors["corrected"][:, 0], rtol=0.05)
# -

# The corrected two-point fluxes have a gradient of $d$ components in each
# cell, and the hybrid scheme one unknown on each facet. A mesh of triangles
# has about one and a half facets per cell, so the hybrid scheme has fewer
# unknowns:

# +
finest = hybrid["warped"][hybrid["sizes"][-1]].mesh
tdim = finest.topology.dim
finest.topology.create_entities(tdim - 1)
cells, facets = (finest.topology.index_map(d).size_global for d in (tdim, tdim - 1))
unknowns = {"corrected": (1 + tdim) * cells, "hybrid": cells + facets}
if MPI.COMM_WORLD.rank == 0:
    print(f"Unknowns on the finest mesh: {unknowns}")
assert unknowns["hybrid"] < unknowns["corrected"]
# -

# On the crossed meshes, the correction of the two-point fluxes vanishes. The
# two schemes then agree to within a few percent at both speeds, over the
# whole square and upstream of the layer:

# +
for case in ("slow", "fast"):
    assert np.allclose(errors["hybrid", case], errors["two-point", case], rtol=0.02)
# -

# ## The solutions through the layer
#
# The solutions on the coarsest mesh at the fast flow, along a vertical line
# through the layer in the right half, where the diffusivity is smaller, with
# the exact solution. The discontinuous solutions are shown as points, which
# show their jumps between the cells:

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
    ("two-point", "fast"),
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
    continuous.plot(*profiles["CG", "fast", 1], ".-", label="CG1")
    # Crosses at every sixth point, so the dots underneath show between them
    pairs = (
        (discontinuous, ("DG", "fast", 1), "DG1", "x", 6),
        (discontinuous, ("DG", "fast", 2), "DG2", ".", 1),
        (volumes, ("two-point", "fast"), "two-point", ".", 1),
        (volumes, ("hybrid", "fast"), "hybrid", "x", 6),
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

# The continuous solution alternates from one node to the next along the
# whole line, far above the exact one. The discontinuous ones follow the
# exact solution up to the layer, and miss only its drop to the boundary
# value within the last cell. The finite volume schemes do so in steps of
# one value per cell, and lie on top of each other.
#
# In conclusion, every method converges at its full order where the mesh
# resolves the layer. Where the flow dominates and no mesh resolves the
# layer, the upwinding of the discontinuous methods keeps the error in the
# layer, while continuous Galerkin without upwinding spreads it over the
# whole domain. Hybrid finite volumes reach the accuracy of the corrected
# two-point fluxes without a correction, and with fewer unknowns.
