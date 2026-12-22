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
# Finite volumes keep one value of the unknown in each cell. Because that value
# has no gradient in the cell, the diffusion needs fluxes between the values of
# neighbouring cells. We derive the two-point fluxes {footcite}`EYMARD2000713`,
# and their correction {footcite}`Jasak1996` on meshes whose facets are not
# orthogonal to the segments between the centroids. We test them on the problem
# of {doc}`01_continuous_galerkin`, on crossed and on warped meshes.
#
# The modules that are used are imported:

# +
import time

from mpi4py import MPI

import dolfinx.mesh
import matplotlib.pyplot as plt
import numpy as np
import sympy.physics.units as syu
import ufl

from sumfem import discrete, models, solvers, symbolic
from sumfem.post_processing import evaluate_over_line, norm

# -

# ## Constant test functions move the fluxes onto the facets
#
# We solve the problem {eq}`galerkin-problem` on a polyhedral domain
# $\Omega \subset \mathbb{R}^d$. A mesh $\mathcal{K}$ of simplices fits the
# parts of $\Omega$ on which the diffusivity $\kappa$ is constant. Each
# interior facet of the set $\mathcal{F}_I$ is shared by two cells $K^\pm$,
# with the normal $\mathbf{n}$ out of $K^+$ and the jump
# $[\![q]\!] := q^+ - q^-$. Each boundary facet of the set $\mathcal{F}_B$ has
# the outward normal $\mathbf{n}$. The unknown and the test functions are
# constant in each cell:
#
# $$
# \begin{aligned}
#   V_h^0 &:= \left\{ w \in L^2(\Omega) :
#     w|_K \in \mathbb{P}_0(K) \text{ for all } K \in \mathcal{K} \right\}.
# \end{aligned}
# $$ (volumes-space)
#
# We test the problem with a $w$ of $V_h^0$. Integrated by parts on each cell,
# the diffusion of the exact solution $u$ leaves only the fluxes through the
# boundaries of the cells, with the outward normals $\mathbf{n}_K$, because
# $\nabla w$ vanishes in each cell:
#
# $$
# \begin{aligned}
#   -\sum_{K \in \mathcal{K}} \int_K \nabla \cdot (\kappa \nabla u)\, w
#     \,\mathrm{d}x
#     &= -\sum_{K \in \mathcal{K}} \int_{\partial K}
#     \kappa \nabla u \cdot \mathbf{n}_K\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-cell-fluxes)
#
# Integrated by parts in the same way, the flow leaves the divergence of
# $\boldsymbol{\beta}$ in the cells and the flux $\boldsymbol{\beta} u$
# through their boundaries:
#
# $$
# \begin{aligned}
#   \sum_{K \in \mathcal{K}} \int_K \boldsymbol{\beta} \cdot \nabla u\, w
#     \,\mathrm{d}x
#     &= -\sum_{K \in \mathcal{K}} \int_K
#     (\nabla \cdot \boldsymbol{\beta})\, u\, w \,\mathrm{d}x
#     + \sum_{K \in \mathcal{K}} \int_{\partial K}
#     \boldsymbol{\beta} \cdot \mathbf{n}_K\, u\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-cell-flow)
#
# The reaction and the source stay in the cells:
#
# $$
# \begin{aligned}
#   a_\mathcal{K}^0(u, w) &:= \sum_{K \in \mathcal{K}} \int_K
#     \left( \mu u - f \right) w \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-cells)
#
# On each interior facet, which lies on the boundaries of its two cells with
# $\mathbf{n}_{K^\pm} = \pm \mathbf{n}$, the two terms of the diffusion sum to a
# jump:
#
# $$
# \begin{aligned}
#   -\sum_{K \in \mathcal{K}} \int_{\partial K}
#     \kappa \nabla u \cdot \mathbf{n}_K\, w \,\mathrm{d}s
#     &= -\sum_{F \in \mathcal{F}_I} \int_F
#     [\![\kappa \nabla u \cdot \mathbf{n}\, w]\!] \,\mathrm{d}s
#     - \sum_{F \in \mathcal{F}_B} \int_F
#     \kappa \nabla u \cdot \mathbf{n}\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-facet-fluxes)
#
# On each interior facet, we split the jump of the product as in
# {eq}`weighted-flux-split` of {doc}`02_weighted_averages`, with equal weights
# and the average $\{q\} := \frac{1}{2} (q^+ + q^-)$. The split gives the
# average flux times the jump of $w$, plus the jump of the flux times the
# average of $w$. The flux of the exact solution is continuous across the
# facets, $[\![\kappa \nabla u \cdot \mathbf{n}]\!] = 0$. An interior facet
# therefore keeps only the average flux times the jump of the test function:
#
# $$
# \begin{aligned}
#   -\sum_{F \in \mathcal{F}_I} \int_F
#     [\![\kappa \nabla u \cdot \mathbf{n}\, w]\!] \,\mathrm{d}s
#     &= -\sum_{F \in \mathcal{F}_I} \int_F
#     \{\kappa \nabla u \cdot \mathbf{n}\}\, [\![w]\!] \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-average-flux)
#
# The flux of the flow sums over the facets in the same way. Its jump vanishes
# for the exact solution, $[\![\boldsymbol{\beta} \cdot \mathbf{n}\, u]\!] = 0$,
# because $\boldsymbol{\beta}$ and $u$ are continuous:
#
# $$
# \begin{aligned}
#   \sum_{K \in \mathcal{K}} \int_{\partial K}
#     \boldsymbol{\beta} \cdot \mathbf{n}_K\, u\, w \,\mathrm{d}s
#     &= \sum_{F \in \mathcal{F}_I} \int_F
#     \boldsymbol{\beta} \cdot \mathbf{n}\, u\, [\![w]\!] \,\mathrm{d}s
#     + \sum_{F \in \mathcal{F}_B} \int_F
#     \boldsymbol{\beta} \cdot \mathbf{n}\, u\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-flow-facets)
#
# Tested with any $w \in V_h^0$, the exact solution thus satisfies a sum of
# four terms: the cell terms, the flow, and the diffusive fluxes through the
# interior and through the boundary facets:
#
# $$
# \begin{aligned}
#   a_\mathcal{K}^0(u, w) &+ b(u, w) + a_I(u, w) + a_B(u, w) = 0
#     \text{ for all } w \in V_h^0, \\
#   b(u, w) &:= -\sum_{K \in \mathcal{K}} \int_K
#     (\nabla \cdot \boldsymbol{\beta})\, u\, w \,\mathrm{d}x
#     + \sum_{F \in \mathcal{F}_I} \int_F
#     \boldsymbol{\beta} \cdot \mathbf{n}\, u\, [\![w]\!] \,\mathrm{d}s
#     + \sum_{F \in \mathcal{F}_B} \int_F
#     \boldsymbol{\beta} \cdot \mathbf{n}\, u\, w \,\mathrm{d}s, \\
#   a_I(u, w) &:= -\sum_{F \in \mathcal{F}_I} \int_F
#     \{\kappa \nabla u \cdot \mathbf{n}\}\, [\![w]\!] \,\mathrm{d}s, \\
#   a_B(u, w) &:= -\sum_{F \in \mathcal{F}_B} \int_F
#     \kappa \nabla u \cdot \mathbf{n}\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-exact-form)
#
# The scheme keeps the cell terms as they are, and approximates the other
# three, each in its own section:
#
# 1. The cell terms $a_\mathcal{K}^0$ of {eq}`volumes-cells` need no
#    approximation.
# 2. The flow $b$ needs the value of $u$ on the facets, which the cell values
#    do not give. {ref}`volumes-section-upwinding` replaces it by the upwind
#    scheme $b^0 = b_I + b_B$.
# 3. The diffusive fluxes $a_I$ and $a_B$ need the gradient of $u$, which the
#    cell values do not have. {ref}`volumes-section-two-point` approximates
#    them by the two-point fluxes $a_I^0$ and $a_B^0$, which suffice on
#    orthogonal meshes. On other meshes, the fluxes also have a part along the
#    facets, which {ref}`volumes-section-correction` approximates by a
#    correction $a_C$, with a gradient in each cell that
#    {ref}`volumes-section-fit` computes.
#
# {ref}`volumes-section-fit` ends with the whole scheme,
# {eq}`volumes-two-point-scheme`, and {ref}`volumes-section-scheme` creates
# its residual from the models of its terms.
#
# (volumes-section-upwinding)=
# ## Upwinding carries the flow across the facets
#
# An interior facet has two cell values, $u^+$ and $u^-$, and no unique value of
# $u$. The upwind scheme of Section 9.2 of {footcite}`EYMARD2000713` takes the
# value $u_\uparrow$ upstream of the facet. On a boundary facet, upstream is the
# cell where the flow leaves the domain, and outside the domain where the flow
# enters. There, the scheme takes the boundary value. On an interior facet,
# $w_\downarrow$ denotes the test function downstream:
#
# $$
# \begin{aligned}
#   u_\uparrow &:= \begin{cases}
#     u^+ & \text{if } \boldsymbol{\beta} \cdot \mathbf{n} \geq 0, \\
#     u^- & \text{if } \boldsymbol{\beta} \cdot \mathbf{n} < 0,
#   \end{cases}
#   \quad F \in \mathcal{F}_I, \\
#   w_\downarrow &:= \begin{cases}
#     w^- & \text{if } \boldsymbol{\beta} \cdot \mathbf{n} \geq 0, \\
#     w^+ & \text{if } \boldsymbol{\beta} \cdot \mathbf{n} < 0,
#   \end{cases}
#   \quad F \in \mathcal{F}_I, \\
#   u_\uparrow &:= \begin{cases}
#     u & \text{if } \boldsymbol{\beta} \cdot \mathbf{n} \geq 0, \\
#     g & \text{if } \boldsymbol{\beta} \cdot \mathbf{n} < 0,
#   \end{cases}
#   \quad F \in \mathcal{F}_B.
# \end{aligned}
# $$ (volumes-upstream-value)
#
# With the upstream values in place of $u$ on the facets, the flow $b$ of
# {eq}`volumes-exact-form` becomes the upwind scheme:
#
# $$
# \begin{aligned}
#   b^0(u, w) &:= -\sum_{K \in \mathcal{K}} \int_K
#     (\nabla \cdot \boldsymbol{\beta})\, u\, w \,\mathrm{d}x
#     + \sum_{F \in \mathcal{F}_I} \int_F
#     \boldsymbol{\beta} \cdot \mathbf{n}\, u_\uparrow\, [\![w]\!]
#     \,\mathrm{d}s
#     + \sum_{F \in \mathcal{F}_B} \int_F
#     \boldsymbol{\beta} \cdot \mathbf{n}\, u_\uparrow\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-upwind)
#
# Because $u w$ is constant in each cell, the divergence theorem turns its
# integral into the flux of $\boldsymbol{\beta}$ through the boundaries of the
# cells, which sum over the facets as in {eq}`volumes-facet-fluxes`:
#
# $$
# \begin{aligned}
#   \sum_{K \in \mathcal{K}} \int_K
#     (\nabla \cdot \boldsymbol{\beta})\, u\, w \,\mathrm{d}x
#     &= \sum_{K \in \mathcal{K}} \int_{\partial K}
#     \boldsymbol{\beta} \cdot \mathbf{n}_K\, u\, w \,\mathrm{d}s \\
#     &= \sum_{F \in \mathcal{F}_I} \int_F
#     \boldsymbol{\beta} \cdot \mathbf{n}\, [\![u\, w]\!] \,\mathrm{d}s
#     + \sum_{F \in \mathcal{F}_B} \int_F
#     \boldsymbol{\beta} \cdot \mathbf{n}\, u\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-upwind-divergence)
#
# On an interior facet, the divergence thus subtracts the jump of $u w$ from
# the upwind flux. For either sign of $\boldsymbol{\beta} \cdot \mathbf{n}$
# in {eq}`volumes-upstream-value`, expanding the jumps leaves the jump of
# $u$ times the downstream test function:
#
# $$
# \begin{aligned}
#   \boldsymbol{\beta} \cdot \mathbf{n}
#     \left( u_\uparrow\, [\![w]\!] - [\![u\, w]\!] \right)
#     &= -\boldsymbol{\beta} \cdot \mathbf{n}\, [\![u]\!]\, w_\downarrow.
# \end{aligned}
# $$ (volumes-upwind-split)
#
# On a boundary facet, the divergence subtracts $u w$ from the upwind flux.
# The difference is zero where the flow leaves, $u_\uparrow = u$, and
# carries the boundary value where the flow enters, $u_\uparrow = g$:
#
# $$
# \begin{aligned}
#   \boldsymbol{\beta} \cdot \mathbf{n}\, (u_\uparrow - u)\, w
#     &= \frac{|\boldsymbol{\beta} \cdot \mathbf{n}|
#     - \boldsymbol{\beta} \cdot \mathbf{n}}{2}\, (u - g)\, w.
# \end{aligned}
# $$ (volumes-upwind-boundary)
#
# For $u$ and $w$ in $V_h^0$, the upwind scheme {eq}`volumes-upwind` is
# therefore the upwinding $b_I$ of {eq}`weighted-flow` plus the inflow $b_B$ of
# {eq}`weighted-inflow`, both from {doc}`02_weighted_averages`. For piecewise
# constants, the two forms read:
#
# $$
# \begin{aligned}
#   b^0(u, w) &= b_I(u, w) + b_B(u, w), \\
#   b_I(u, w) &= -\sum_{F \in \mathcal{F}_I} \int_F
#     \boldsymbol{\beta} \cdot \mathbf{n}\, [\![u]\!]\, w_\downarrow
#     \,\mathrm{d}s, \\
#   b_B(u, w) &= \sum_{F \in \mathcal{F}_B} \int_F
#     \frac{|\boldsymbol{\beta} \cdot \mathbf{n}|
#     - \boldsymbol{\beta} \cdot \mathbf{n}}{2}\, (u - g)\, w
#     \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-upwind-equivalence)
#
# The scheme takes $b_I$ and $b_B$, and it needs no flow term in the cells. The
# models of {doc}`02_weighted_averages` implement both terms.
# {py:class}`InteriorUpwinding <sumfem.models.InteriorUpwinding>` takes the
# downstream test function $w_\downarrow$ as the weighted average of $w$ with
# the weight $1 - \omega_\uparrow$ of {eq}`upwind-average`:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: InteriorUpwinding.residual
# :start-at: u, w, domain
# :prepend: "class InteriorUpwinding(Residual):\n    def residual(self):"
# ```
#
# {py:class}`InflowBoundary <sumfem.models.InflowBoundary>` is a
# {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>`, whose residual is
# $-\int_{\Gamma} q\, w \,\mathrm{d}s$. Its inflow $q$ is the negative of
# the integrand of $b_B$, and vanishes where the flow leaves:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: InflowBoundary
# :start-at: def __init__
# :prepend: class InflowBoundary(BoundaryFlux):
# ```
#
# (volumes-section-two-point)=
# ## Two-point fluxes carry the diffusion across the facets
#
# The values in the cells have no gradient. The scheme therefore approximates
# the normal fluxes from their differences. The two-point fluxes of finite
# volumes take the difference of the values in the two cells of a facet, with
# harmonic weights where the diffusivity jumps (Section 7.1 of
# {footcite}`EYMARD2000713`). On each simplex $K$ of the mesh, the centroid
# $\mathbf{c}_K$ lies at $1 / (d + 1)$ of the height of $K$ over its facet $F$,
# the distance from the opposite vertex to the plane of $F$. This height is $d\,
# |K| / |F|$, which makes the distance from the centroid to the facet depend on
# the facet:
#
# $$
# \begin{aligned}
#   \delta_{KF} &= \frac{d}{d + 1}\, \frac{|K|}{|F|}.
# \end{aligned}
# $$ (volumes-distance)
#
# The figure draws these distances for two pairs of cells that share a
# facet. On the left, the segment between the centroids is normal to the
# facet; on the right, it is not:


# + tags=["hide-input"]
def plot_facet_pair(ax, apex_plus, apex_minus, title, split=False):
    """Plot two triangles that share the facet from (0, 0) to (0, 1).

    Args:
        ax: The axes to plot on.
        apex_plus: The vertex of the cell K+ opposite the facet.
        apex_minus: The vertex of the cell K- opposite the facet.
        title: The title of the axes.
        split: Draw the split of the normal into its parts along the
            segment between the centroids and along the facet.
    """
    facet = np.array([[0.0, 0.0], [0.0, 1.0]])
    centroids = {}
    labels = (
        ("+", apex_plus, (-16, 4), (-10, -14)),
        ("-", apex_minus, (6, 4), (-10, 4)),
    )
    for side, apex, offset, delta_offset in labels:
        cell = np.vstack([facet, apex])
        ax.fill(*cell.T, facecolor="0.93", edgecolor="0.6", linewidth=0.8)
        centroid = centroids[side] = cell.mean(axis=0)
        foot = np.array([0.0, centroid[1]])
        ax.plot(*np.array([centroid, foot]).T, color="C0", linestyle="--")
        ax.plot(*centroid, marker="o", color="k", markersize=4)
        ax.annotate(
            f"$\\mathbf{{c}}^{side}$",
            centroid,
            textcoords="offset points",
            xytext=offset,
        )
        ax.annotate(
            f"$\\delta_{{K^{side}F}}$",
            (centroid + foot) / 2,
            color="C0",
            textcoords="offset points",
            xytext=delta_offset,
        )
    ax.plot(*facet.T, color="k", linewidth=2)
    arrow = {"arrowstyle": "->", "color": "C1"}
    ax.annotate("", centroids["-"], centroids["+"], arrowprops=arrow)
    ax.annotate(
        "$\\mathbf{d}$",
        centroids["-"],
        color="C1",
        textcoords="offset points",
        xytext=(4, -14),
    )
    start, length = np.array([0.0, 0.08]), 0.45 if split else 0.25
    normal = np.array([1.0, 0.0])
    tip = start + length * normal
    ax.annotate("", tip, start, arrowprops={"arrowstyle": "->"})
    ax.annotate("$\\mathbf{n}$", tip, textcoords="offset points", xytext=(2, -4))
    if split:
        d = centroids["-"] - centroids["+"]
        along_d = start + length * d / (d @ normal)
        ax.annotate("", along_d, start, arrowprops=arrow)
        ax.annotate(
            "$\\mathbf{d} / (\\mathbf{d} \\cdot \\mathbf{n})$",
            along_d,
            color="C1",
            textcoords="offset points",
            xytext=(4, 0),
        )
        ax.annotate("", tip, along_d, arrowprops={"arrowstyle": "->", "color": "C2"})
        ax.annotate(
            "$\\mathbf{k}$",
            (along_d + tip) / 2,
            color="C2",
            textcoords="offset points",
            xytext=(4, -4),
        )
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")


if MPI.COMM_WORLD.rank == 0:
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    plot_facet_pair(axes[0], [-0.9, 0.5], [0.9, 0.5], "Orthogonal")
    plot_facet_pair(axes[1], [-0.9, -0.1], [0.9, 1.3], "Non-orthogonal")
    plt.show()
# -

# The diffusivity $\kappa$ is a property of the material: it relates the flux
# density to the gradient. The two-point flux needs instead a property of
# the facet and its two cells, which relates the flux density through the
# facet to the difference of the two cell values. This property is the
# transmissibility $T$. To find it, we assume an orthogonal mesh, as on the
# left of the figure, where the dashed lines from both centroids meet the
# facet at one point. We define $u_F$ as the value of $u$ at that point,
# which the cell values do not give. On each side, the difference to the
# cell value over the distance approximates the flux density
# $-\kappa \nabla u \cdot \mathbf{n}$ through the facet:
#
# $$
# \begin{aligned}
#   q^+ &:= \kappa^+\, \frac{u^+ - u_F}{\delta_{K^+F}}, \\
#   q^- &:= \kappa^-\, \frac{u_F - u^-}{\delta_{K^-F}}.
# \end{aligned}
# $$ (volumes-half-fluxes)
#
# Because the flux of the exact solution is continuous across the facet, as in
# {eq}`volumes-average-flux`, we require $q^+ = q^-$. This condition fixes $u_F$
# as an average of the cell values, weighted by $\kappa / \delta$:
#
# $$
# \begin{aligned}
#   u_F &= \frac{\kappa^+ u^+ / \delta_{K^+F} + \kappa^- u^- / \delta_{K^-F}}
#     {\kappa^+ / \delta_{K^+F} + \kappa^- / \delta_{K^-F}}.
# \end{aligned}
# $$ (volumes-facet-value)
#
# Substituted into either side of {eq}`volumes-half-fluxes`, the facet value
# gives the flux as the transmissibility times the jump, where the resistances
# $\delta / \kappa$ of the two sides add in series:
#
# $$
# \begin{aligned}
#   q^+ = q^- &= T\, [\![u]\!], \\
#   T &:= \frac{1}{\delta_{K^+F} / \kappa^+ + \delta_{K^-F} / \kappa^-}.
# \end{aligned}
# $$ (volumes-transmissibility)
#
# Where both cells have the same diffusivity, $\kappa^+ = \kappa^- = \kappa$,
# {eq}`volumes-transmissibility` reduces to $\kappa / (\delta_{K^+F} +
# \delta_{K^-F})$, the diffusivity over the distance between the centroids
# along the normal. Where the diffusivity jumps, the smaller one dominates.
#
# ```{admonition} Non-orthogonal meshes need a correction
# :class: note
#
# On a non-orthogonal mesh, as on the right of the figure, the dashed lines
# meet the facet at two points, so no single $u_F$ exists. The difference of
# the cell values then also holds the change of $u$ along the facet between
# the two points, which {ref}`volumes-section-correction` treats.
# ```
#
# The two-point fluxes are the transmissibility times the jump on the
# interior facets, and $\kappa / \delta_{KF}$ times the misfit to the
# boundary value on the boundary facet $F$ of a cell $K$:
#
# $$
# \begin{aligned}
#   a_I^0(u, w) &:= \sum_{F \in \mathcal{F}_I} \int_F
#     T\, [\![u]\!]\, [\![w]\!] \,\mathrm{d}s, \\
#   a_B^0(u, w) &:= \sum_{F \in \mathcal{F}_B} \int_F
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

# (volumes-section-correction)=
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
#   \mathbf{d} &:= \mathbf{c}^- - \mathbf{c}^+, \\
#   \mathbf{k} &:= \mathbf{n} - \frac{\mathbf{d}}{\mathbf{d} \cdot \mathbf{n}}.
# \end{aligned}
# $$ (volumes-normal-split)
#
# On a boundary facet, the point $\mathbf{x}$ of the facet takes the place of
# the other centroid (Eqs. (24)-(25) of {footcite}`Darwish2017`):
#
# $$
# \begin{aligned}
#   \mathbf{k}_B &:= \mathbf{n}
#     - \frac{\mathbf{x} - \mathbf{c}_K}{(\mathbf{x} - \mathbf{c}_K) \cdot \mathbf{n}}.
# \end{aligned}
# $$ (volumes-boundary-split)
#
# The figure repeats the non-orthogonal pair of cells with the split of the
# normal. The part along $\mathbf{d}$ has the normal component one. The
# remainder $\mathbf{k}$ therefore lies along the facet, and it vanishes on the
# orthogonal pair:

# + tags=["hide-input"]
if MPI.COMM_WORLD.rank == 0:
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    plot_facet_pair(ax, [-0.9, -0.1], [0.9, 1.3], "Non-orthogonal", split=True)
    plt.show()
# -

# With the split, the normal flux on an interior facet has a part along the
# segment and a part along the facet:
#
# $$
# \begin{aligned}
#   \kappa \nabla u \cdot \mathbf{n}
#     &= \kappa\, \frac{\nabla u \cdot \mathbf{d}}{\mathbf{d} \cdot \mathbf{n}}
#     + \kappa \nabla u \cdot \mathbf{k}.
# \end{aligned}
# $$ (volumes-flux-split)
#
# The values in the cells give the part along the segment, $\nabla u \cdot
# \mathbf{d} = u^- - u^+ + O(|\mathbf{d}|^2) = -[\![u]\!] + O(|\mathbf{d}|^2)$.
# In {eq}`volumes-average-flux`, this part is the two-point flux $a_I^0$ of
# {eq}`volumes-two-point`. On a boundary facet, the boundary value gives $\nabla
# u \cdot (\mathbf{x} - \mathbf{c}_K) = g - u_K + O(|\mathbf{x} -
# \mathbf{c}_K|^2)$, and the part along $\mathbf{x} - \mathbf{c}_K$ is $a_B^0$.
# The part along $\mathbf{k}$, or $\mathbf{k}_B$ on the boundary, needs the
# gradient along the facet. The piecewise constant $u$ has no gradient in a
# cell, and its differences across the facets give the gradient along
# $\mathbf{d}$ alone. The cell values therefore cannot represent the part along
# the facet. Instead, we introduce a piecewise constant vector field
# $\mathbf{G}$, whose value in each cell $K$ approximates the gradient of the
# solution, $\mathbf{G}_K \approx \nabla u$. We determine it from the cell
# values by an additional system of equations, derived in
# {ref}`volumes-section-fit`. A constant in each cell suffices, because the cell
# values make the scheme of first order anyway. The scheme thus approximates the
# diffusive fluxes of {eq}`volumes-exact-form` by the two-point fluxes plus a
# correction $a_C$ of the parts along $\mathbf{k}$ and $\mathbf{k}_B$, which
# depends on $\mathbf{G}$:
#
# $$
# \begin{aligned}
#   a_I(u, w) + a_B(u, w) &\approx a_I^0(u, w) + a_B^0(u, w)
#     + a_C(\mathbf{G}, w).
# \end{aligned}
# $$ (volumes-diffusion-approximation)
#
# The correction takes $\{\mathbf{G}\}$ in place of
# $\nabla u$ on the interior facets, with the diffusivity $\kappa_T$, the
# series average that goes with the transmissibility $T$ rather than
# $\{\kappa\}$:
#
# $$
# \begin{aligned}
#   \kappa_T &:= T\, (\delta_{K^+F} + \delta_{K^-F}), \\
#   a_C(\mathbf{G}, w) &:= -\sum_{F \in \mathcal{F}_I} \int_F
#     \kappa_T\, \mathbf{k} \cdot \{\mathbf{G}\}\, [\![w]\!] \,\mathrm{d}s
#     - \sum_{F \in \mathcal{F}_B} \int_F
#     \kappa\, \mathbf{k}_B \cdot \mathbf{G}\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-correction)
#
# The centroids are those of the domain,
# {py:attr}`Domain.centroids <sumfem.symbolic.Domain.centroids>`, the mean of
# the vertices of each cell. The forms evaluate them from the mesh.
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

# (volumes-section-fit)=
# #### A least-squares fit gives the gradient
#
# The correction needs $\mathbf{G}$ from the cell values. On an interior
# facet $F$ of a cell $K$, let $K'$ be the cell on the other side of $F$. The
# segment between the two centroids and the difference of the two values are
#
# $$
# \begin{aligned}
#   \mathbf{d}_{KF} &:= \mathbf{c}_{K'} - \mathbf{c}_K = \pm \mathbf{d}, \\
#   \Delta_{KF} u &:= u_{K'} - u_K = \mp [\![u]\!],
# \end{aligned}
# $$ (volumes-facet-difference)
#
# with the upper sign where $K$ is $K^+$, and $\mathbf{d}$ of
# {eq}`volumes-normal-split`. Up to its sign, $\Delta_{KF} u$ is the jump that
# the two-point flux {eq}`volumes-two-point` takes. A Taylor expansion of
# the solution about $\mathbf{c}_K$ relates the change along the segment to
# the gradient at $\mathbf{c}_K$:
#
# $$
# \begin{aligned}
#   u(\mathbf{c}_{K'}) &= u(\mathbf{c}_K)
#     + \nabla u(\mathbf{c}_K) \cdot \mathbf{d}_{KF}
#     + O(|\mathbf{d}_{KF}|^2).
# \end{aligned}
# $$ (volumes-taylor)
#
# The remainder vanishes for a linear function. Without the remainder, and
# with the cell values in place of the values at the centroids and
# $\mathbf{G}_K$ in place of $\nabla u(\mathbf{c}_K)$, the gradient should,
# on every facet of $K$, meet
#
# $$
# \begin{aligned}
#   \mathbf{G}_K \cdot \mathbf{d}_{KF} &= \Delta_{KF} u.
# \end{aligned}
# $$ (volumes-gradient-condition)
#
# Each cell expands from its own centroid with its own gradient. Each condition
# thus holds the gradient of one cell alone. On each cell,
# {eq}`volumes-gradient-condition` gives one equation per facet, $d + 1$ on a
# simplex, for the $d$ components of $\mathbf{G}_K$. With more equations than
# unknowns, the system is overdetermined: no gradient meets all of them for a
# general $u$. We fit it by least squares instead: the gradient minimizes the
# squared misfits of {eq}`volumes-gradient-condition`, each divided by the
# squared length of its segment. As for the forms of the scheme, we write their
# sum as integrals over the facets, each divided by the area $|F|$ so that it
# counts its facet once. With $\mathbf{d}$ of {eq}`volumes-normal-split`, the
# misfit of $K^\pm$ on an interior facet is $\pm (\mathbf{G}^\pm \cdot
# \mathbf{d} + [\![u]\!])$ by {eq}`volumes-facet-difference`. On a boundary
# facet, the boundary value $g$ at the points $\mathbf{x}$ of the facet takes
# the place of the other cell:
#
# $$
# \begin{aligned}
#   J(\mathbf{G}, u) &:= \sum_{F \in \mathcal{F}_I} \int_F
#     \frac{\left( \mathbf{G}^+ \cdot \mathbf{d} + [\![u]\!] \right)^2
#     + \left( \mathbf{G}^- \cdot \mathbf{d} + [\![u]\!] \right)^2}
#     {2\, |F|\, |\mathbf{d}|^2} \,\mathrm{d}s \\
#     &\quad + \sum_{F \in \mathcal{F}_B} \int_F
#     \frac{\left( \mathbf{G} \cdot (\mathbf{x} - \mathbf{c}_K)
#     - (g - u) \right)^2}{2\, |F|\, |\mathbf{x} - \mathbf{c}_K|^2}
#     \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-gradient)
#
# $J$ is a {py:class}`Functional <sumfem.symbolic.Functional>` of the
# gradient and the unknown, as in
# {doc}`../getting_started/04_energy_functionals`.
# {py:class}`LeastSquaresMisfit <sumfem.models.LeastSquaresMisfit>` holds its
# sum over the interior facets:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: LeastSquaresMisfit.functional
# :start-at: G, u, domain
# :prepend: "class LeastSquaresMisfit(Functional):\n    def functional(self):"
# ```
#
# On a boundary facet, the boundary value takes the place of the neighbour. Its
# term is a {py:class}`BoundaryMisfit <sumfem.models.BoundaryMisfit>`, the
# weighted square $\frac{1}{2} \int_\Gamma \theta\, e^2 \,\mathrm{d}s$ of a
# misfit $e$. {py:class}`~sumfem.models.LeastSquaresDirichletMisfit` gives the
# misfit and weight of a boundary facet, and summed with
# {py:class}`LeastSquaresMisfit <sumfem.models.LeastSquaresMisfit>` it completes
# $J$:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: LeastSquaresDirichletMisfit
# :start-at: def __init__
# :prepend: class LeastSquaresDirichletMisfit(BoundaryMisfit):
# ```
#
# For given cell values $u$, the gradient that minimizes $J$ is the
# reconstruction $R(u)$ of the gradient from the cell values:
#
# $$
# \begin{aligned}
#   R(u) &:= \operatorname*{arg\,min}_{\mathbf{H} \in (V_h^0)^d}
#     ~J(\mathbf{H}, u).
# \end{aligned}
# $$ (volumes-reconstruction)
#
# With each term of $J$ holding the gradient of one cell alone, the minimum
# decouples into one linear system per cell, of $d$ equations in the $d$
# components of its gradient. {ref}`volumes-section-condensation` writes these
# systems out. $R$ is thus linear in the cell values and the boundary value, and
# exact for linear functions, because the conditions
# {eq}`volumes-gradient-condition` are.
#
# The scheme replaces the flow and the diffusive fluxes of
# {eq}`volumes-exact-form` by the upwinding {eq}`volumes-upwind-equivalence`,
# the two-point fluxes {eq}`volumes-two-point` and their correction
# {eq}`volumes-correction` with the reconstructed gradient. We seek
# $u \in V_h^0$ such that
#
# $$
# \begin{aligned}
#   a_\mathcal{K}^0(u, w) + a_I^0(u, w) + a_B^0(u, w) + a_C(R(u), w)
#     + b_I(u, w) + b_B(u, w) &= 0 \text{ for all } w \in V_h^0.
# \end{aligned}
# $$ (volumes-reconstructed-scheme)
#
# A form, however, cannot hold $R(u)$. It integrates over one cell or one facet
# at a time and sees only the values of that cell or of the two cells of that
# facet. The reconstruction in a cell $K$ needs the values of all neighbours of
# $K$ at once. The scheme therefore keeps $\mathbf{G}$ as a second unknown, with
# the minimum {eq}`volumes-reconstruction` in residual form as its equation: the
# variation of $J$ in the gradient, with $u$ held, vanishes. We seek $u \in
# V_h^0$ and $\mathbf{G} \in (V_h^0)^d$ such that
#
# $$
# \begin{aligned}
#   a_\mathcal{K}^0(u, w) + a_I^0(u, w) + a_B^0(u, w) + a_C(\mathbf{G}, w)
#     + b_I(u, w) + b_B(u, w) &= 0 \text{ for all } w \in V_h^0, \\
#   \frac{\mathrm{d}}{\mathrm{d}\epsilon}
#     J(\mathbf{G} + \epsilon \mathbf{H}, u) \Big|_{\epsilon = 0} &= 0
#     \text{ for all } \mathbf{H} \in (V_h^0)^d.
# \end{aligned}
# $$ (volumes-two-point-scheme)
#
# Because $J$ is quadratic in the gradient with a unique minimum for given cell
# values, the second equation holds exactly where $\mathbf{G} = R(u)$. The two
# forms {eq}`volumes-reconstructed-scheme` and {eq}`volumes-two-point-scheme`
# thus have the same solution $u$. Forms can hold the second equation, because
# each of its terms lies on one facet.
#
# The second equation is the variation of the sum of the two misfits above in
# the gradient alone.
# {py:meth}`Functional.to_residual <sumfem.symbolic.Functional.to_residual>`
# takes the variation of a functional in the fields it is given, with their
# test functions, and leaves the other fields held. The scheme below sums the
# misfits and varies them in $\mathbf{G}$:
#
# ```python
# misfit = models.LeastSquaresMisfit(
#     "gradient", G, u, centroids
# ) + models.LeastSquaresDirichletMisfit("gradient_boundary", G, u, centroids, g)
# gradient_equations = misfit.to_residual([G])
# ```
#
# The gradients' equations involve no other cell's gradient.
# {ref}`volumes-section-condensation` therefore eliminates the gradients exactly
# before the linear solve. The elimination applies $R$ within the solve.

# (volumes-section-fit-boundary)=
# #### Boundary conditions of the fit
#
# A classical inhomogeneous Neumann condition for these problems prescribes
# the diffusive flux $q$:
#
# $$
# \begin{aligned}
#   -\kappa \nabla u \cdot \mathbf{n} &= q.
# \end{aligned}
# $$ (volumes-neumann-condition)
#
# The fit then takes the normal derivative $h = -q / \kappa$ there, with the
# misfit of the normal component of the gradient:
#
# $$
# \begin{aligned}
#   e &= \mathbf{n} \cdot \mathbf{G} - h.
# \end{aligned}
# $$ (volumes-neumann-misfit)
#
# {py:class}`~sumfem.models.LeastSquaresNeumannMisfit` gives this misfit, with
# the weight $1 / |F|$:
#
# ```{literalinclude} ../../src/sumfem/models/finite_volume.py
# :language: python
# :pyobject: LeastSquaresNeumannMisfit
# :start-at: def __init__
# :prepend: class LeastSquaresNeumannMisfit(BoundaryMisfit):
# ```
#
# With a drift $\boldsymbol{\beta}$, a condition often prescribes the total
# flux $\hat{q}$ instead, the diffusive and the advective flux together:
#
# $$
# \begin{aligned}
#   -\kappa \nabla u \cdot \mathbf{n} + (\boldsymbol{\beta} \cdot \mathbf{n})\, u
#     &= \hat{q}.
# \end{aligned}
# $$ (volumes-robin-condition)
#
# The fit then takes the normal derivative
#
# $$
# \begin{aligned}
#   h &= \frac{(\boldsymbol{\beta} \cdot \mathbf{n})\, u - \hat{q}}{\kappa}.
# \end{aligned}
# $$ (volumes-robin-derivative)
#
# Advective problems have three such boundaries: an outlet, which the flow
# leaves without diffusion, an inlet after Danckwerts
# {footcite}`Danckwerts1953`, where the diffusion makes up the difference to
# the inflow of the inlet value $u_\text{in}$, and a closed boundary, which
# nothing crosses, e.g. a wall:
#
# $$
# \begin{aligned}
#   -\kappa \nabla u \cdot \mathbf{n} &= 0
#     && \text{on an outlet}, \\
#   -\kappa \nabla u \cdot \mathbf{n} + (\boldsymbol{\beta} \cdot \mathbf{n})\, u
#     &= (\boldsymbol{\beta} \cdot \mathbf{n})\, u_\text{in}
#     && \text{on an inlet}, \\
#   -\kappa \nabla u \cdot \mathbf{n} + (\boldsymbol{\beta} \cdot \mathbf{n})\, u &= 0
#     && \text{on a closed boundary}.
# \end{aligned}
# $$ (volumes-advective-boundaries)
#
# On a wall, $\boldsymbol{\beta} \cdot \mathbf{n} = 0$, and the third
# condition reduces to the first. The two differ only where the drift crosses
# the boundary.
# {py:class}`~sumfem.electrochemistry.FiniteVolumeNernstPlanck` takes the first
# on its outlets and the third on its closed boundaries. Its inlets take the value $u_\text{in}$ instead,
# with the Dirichlet misfit above. The test problem below has values on its
# whole boundary, so it needs none of them.

# (volumes-section-scheme)=
# ## The models of the scheme give its residual
#
# The residual of the scheme {eq}`volumes-two-point-scheme` sums the models
# of the terms of its first equation and the variation of $J$ in the
# gradient, its second equation. Without a gradient, the residual is that of
# the scheme without the correction, which shows what the correction does:


# +
def create_two_point_residual(u, kappa, beta, mu, f, g, centroids, G=None):
    """Create the residual of the two-point scheme.

    Args:
        u: The unknown, piecewise constant.
        kappa: The diffusivity, constant in each cell.
        beta: The velocity of the flow.
        mu: The reaction coefficient.
        f: The source.
        g: The boundary value.
        centroids: The centroids of the cells.
        G: The gradient of the correction, a piecewise constant vector field,
            or ``None`` for the scheme without the correction.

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
    if G is None:
        return model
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

# The meshes are unit squares of crossed triangles, each refined from the last,
# with an even number of cells along each side so that the line between the
# halves lies on facets. On the crossed meshes, symmetry makes the segment
# between the centroids of the two cells of each facet orthogonal to the facet,
# and the correction {eq}`volumes-correction` vanishes. Warping the meshes tilts
# the facets, while it keeps the boundary and the line between the halves in
# place:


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
# On the crossed meshes, where the correction vanishes, we solve the two-point
# scheme at both speeds without it. We print the mesh Péclet numbers
# {eq}`galerkin-peclet` of the right half:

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

# At the slow flow, the scheme converges at first order across the jump. At the
# fast flow, no mesh resolves the layer. Yet the scheme still converges at first
# order, over the whole square and upstream of the layer. Because the layer is
# far thinner than a cell, its own error weighs little in the $L^2$ norm. The
# upwinding lets the cell values follow the solution up to the layer, and the
# error of a constant in each cell dominates:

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
    G = symbolic.Field("G", domain, ("DG", 0, (2,))) if label == "corrected" else None
    model = create_two_point_residual(
        u, kappa, flows[case], mu, sources[case], exacts[case], centroids, G
    )
    key = (label, case)
    errors[key], coarsest[key] = compute_errors(
        f"{label}, {case} flow", model, [], speeds[case], warped
    )
# -

# With the correction, the scheme converges at first order at both speeds, as on
# the crossed meshes. Without it, the scheme loses first order at the slow flow,
# because the two-point fluxes alone are not consistent on these meshes:

# +
for case, regions in (("slow", [0]), ("fast", [0, 1])):
    for column in regions:
        error = errors["corrected", case][:, column]
        assert np.log2(error[:-1] / error[1:]).min() > 1 - 0.15
uncorrected = errors["uncorrected", "slow"][:, 0]
assert np.log2(uncorrected[:-1] / uncorrected[1:]).min() < 1 - 0.15
# -

# (volumes-section-condensation)=
# ## Condensing the gradients makes the solve cheaper
#
# Besides its value $u_K$, each cell $K$ has $d$ gradient unknowns, the
# components of $\mathbf{G}_K$, one per dimension of $\Omega \subset
# \mathbb{R}^d$. Because the cell values' equations may be nonlinear, Newton's
# method solves the scheme. We write the two sets of equations cell by cell as
# residuals $\mathbf{r}_G$ and $r_u$, the scheme being $\mathbf{r}_G = 0$ and
# $r_u = 0$. Each Newton step evaluates them at the current iterate, where they
# do not vanish in general, and linearizes them there.
#
# The gradients' residual is the variation of $J$ of {eq}`volumes-gradient`
# in a direction $\mathbf{H} \in (V_h^0)^d$, the second equation of
# {eq}`volumes-two-point-scheme`. Like the forms of the first equation, it
# is linear in its test function $\mathbf{H}$, which the variation of each
# square puts inside the integrand:
#
# $$
# \begin{aligned}
#   r_G(\mathbf{G}, u; \mathbf{H}) &:= \frac{\mathrm{d}}{\mathrm{d}\epsilon}
#     J(\mathbf{G} + \epsilon \mathbf{H}, u) \Big|_{\epsilon = 0} \\
#   &= \sum_{F \in \mathcal{F}_I} \int_F
#     \frac{\left( \mathbf{G}^+ \cdot \mathbf{d} + [\![u]\!] \right)
#     \mathbf{H}^+ \cdot \mathbf{d}
#     + \left( \mathbf{G}^- \cdot \mathbf{d} + [\![u]\!] \right)
#     \mathbf{H}^- \cdot \mathbf{d}}{|F|\, |\mathbf{d}|^2} \,\mathrm{d}s \\
#   &\quad + \sum_{F \in \mathcal{F}_B} \int_F
#     \frac{\left( \mathbf{G} \cdot (\mathbf{x} - \mathbf{c}_K)
#     - (g - u) \right) \mathbf{H} \cdot (\mathbf{x} - \mathbf{c}_K)}
#     {|F|\, |\mathbf{x} - \mathbf{c}_K|^2} \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-gradient-residual)
#
# The basis functions $\mathbf{H} = \mathbf{e}_i \chi_K$ of a cell $K$, with the
# unit vectors $\mathbf{e}_i$ and the indicator function $\chi_K$ of $K$, vanish
# outside $K$. Only the facets of $K$ then remain. Their $d$ values make the
# block $\mathbf{r}_{G,K} \in \mathbb{R}^d$ of $K$, and the blocks of all cells
# the vector $\mathbf{r}_G$:
#
# $$
# \begin{aligned}
#   \mathbf{r}_G &:= \left( \mathbf{r}_{G,K} \right)_{K \in \mathcal{K}},
#   \qquad
#   \mathbf{r}_{G,K} := \left( r_G(\mathbf{G}, u; \mathbf{e}_i \chi_K)
#     \right)_{i = 1}^d, \\
#   \mathbf{r}_{G,K}
#   &= \sum_{F \subset \partial K,\, F \in \mathcal{F}_I}
#     \frac{1}{|F|} \int_F
#     \frac{\left( \mathbf{G}_K \cdot \mathbf{d}_{KF} - \Delta_{KF} u \right)
#     \mathbf{d}_{KF}}{|\mathbf{d}_{KF}|^2} \,\mathrm{d}s \\
#     &\quad + \sum_{F \subset \partial K,\, F \in \mathcal{F}_B}
#     \frac{1}{|F|} \int_F
#     \frac{\left( \mathbf{G}_K \cdot (\mathbf{x} - \mathbf{c}_K)
#     - (g - u_K) \right) (\mathbf{x} - \mathbf{c}_K)}
#     {|\mathbf{x} - \mathbf{c}_K|^2} \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-gradient-derivative)
#
# The block is linear in the gradient of $K$, in the cell values and in the
# boundary value, for any problem, because $J$ is quadratic. On a boundary
# facet, with the unit vector $\mathbf{e} = (\mathbf{x} - \mathbf{c}_K) /
# |\mathbf{x} - \mathbf{c}_K|$, its integrand splits into a term in the
# gradient, a term in the cell value and a term in the boundary value:
#
# $$
# \begin{aligned}
#   \frac{\left( \mathbf{G}_K \cdot (\mathbf{x} - \mathbf{c}_K)
#     - (g - u_K) \right) (\mathbf{x} - \mathbf{c}_K)}
#     {|\mathbf{x} - \mathbf{c}_K|^2}
#   &= \mathbf{e} \mathbf{e}^\top \mathbf{G}_K
#     + \frac{\mathbf{e}}{|\mathbf{x} - \mathbf{c}_K|}\, u_K
#     - \frac{\mathbf{e}}{|\mathbf{x} - \mathbf{c}_K|}\, g.
# \end{aligned}
# $$ (volumes-boundary-integrand)
#
# On an interior facet, the integrand splits likewise, with
# $-\Delta_{KF} u = u_K - u_{K'}$. Collecting the terms in $\mathbf{G}_K$
# gives the $d \times d$ matrix $M_K$, the terms in the value $u_L$ of each
# cell $L$ of the stencil $\mathcal{N}(K)$ the vector $\mathbf{B}_{KL}$, and
# the terms in $g$ the vector $\mathbf{p}_K$. The stencil holds $K$ and the
# cells across its interior facets. Here $K'$ is the cell across the facet
# $F$, and $\delta_{KL}$ is one for $L = K$ and zero otherwise:
#
# $$
# \begin{aligned}
#   \mathcal{N}(K) &:= \{K\} \cup \{K' : K' \text{ shares an interior
#     facet with } K\}, \\
#   \mathbf{r}_{G,K} &= M_K \mathbf{G}_K
#     + \sum_{L \in \mathcal{N}(K)} \mathbf{B}_{KL}\, u_L
#     - \mathbf{p}_K, \\
#   M_K &= \sum_{F \subset \partial K,\, F \in \mathcal{F}_I}
#     \frac{1}{|F|} \int_F
#     \frac{\mathbf{d}_{KF} \mathbf{d}_{KF}^\top}{|\mathbf{d}_{KF}|^2}
#     \,\mathrm{d}s
#     + \sum_{F \subset \partial K,\, F \in \mathcal{F}_B}
#     \frac{1}{|F|} \int_F \mathbf{e} \mathbf{e}^\top \,\mathrm{d}s, \\
#   \mathbf{B}_{KL} &= \sum_{F \subset \partial K,\, F \in \mathcal{F}_I}
#     \frac{1}{|F|} \int_F \left( \delta_{KL} - \delta_{K'L} \right)
#     \frac{\mathbf{d}_{KF}}{|\mathbf{d}_{KF}|^2} \,\mathrm{d}s
#     + \sum_{F \subset \partial K,\, F \in \mathcal{F}_B}
#     \frac{1}{|F|} \int_F
#     \frac{\delta_{KL}\, \mathbf{e}}{|\mathbf{x} - \mathbf{c}_K|}
#     \,\mathrm{d}s, \\
#   \mathbf{p}_K &= \sum_{F \subset \partial K,\, F \in \mathcal{F}_B}
#     \frac{1}{|F|} \int_F
#     \frac{g\, \mathbf{e}}{|\mathbf{x} - \mathbf{c}_K|} \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-gradient-rows)
#
# The cell values' residual has one entry per cell: the first equation of
# {eq}`volumes-two-point-scheme` tested with the indicator function $\chi_K$ of
# $K$. It holds the gradients of $K$ and its neighbours through the correction,
# and may be nonlinear in the cell values, for example through a nonlinear
# reaction:
#
# $$
# \begin{aligned}
#   r_u &:= \left( r_{u,K} \right)_{K \in \mathcal{K}}, \qquad
#   r_{u,K}(\mathbf{G}, u) := \left( a_\mathcal{K}^0 + a_I^0 + a_B^0
#     + b_I + b_B \right)(u, \chi_K) + a_C(\mathbf{G}, \chi_K).
# \end{aligned}
# $$ (volumes-value-rows)
#
# Linearized at the current iterate, the gradients' rows keep $M_K$ and
# $\mathbf{B}_{KL}$, because they are linear. The cell values' rows take the
# derivatives in the gradients, the coefficients of the correction, and in the
# cell values, the Jacobian of the scheme without the correction:
#
# $$
# \begin{aligned}
#   C_{KL} &:= \frac{\partial r_{u,K}}{\partial \mathbf{G}_L}, \qquad
#   A_{KL} := \frac{\partial r_{u,K}}{\partial u_L}.
# \end{aligned}
# $$ (volumes-value-derivatives)
#
# With the gradients ordered before the cell values, the step solves a system in
# blocks for the updates. Its gradient block $M$ holds one $d \times d$ matrix
# $M_K$ for each cell, because no gradient's equations hold another cell's
# gradient:
#
# $$
# \begin{aligned}
#   \begin{pmatrix} M & B \\ C & A \end{pmatrix}
#   \begin{pmatrix} \delta \mathbf{G} \\ \delta u \end{pmatrix}
#     &= -\begin{pmatrix} \mathbf{r}_G \\ r_u \end{pmatrix}, \qquad
#   M = \operatorname{diag}(M_K).
# \end{aligned}
# $$ (volumes-newton-blocks)
#
# Solving the first row for $\delta \mathbf{G}$ gives the updates of the
# gradients from the updates of the cell values:
#
# $$
# \begin{aligned}
#   \delta \mathbf{G} &= -M^{-1} \left( \mathbf{r}_G + B\, \delta u \right).
# \end{aligned}
# $$ (volumes-gradient-recovery)
#
# Substituted into the second row, it leaves one equation for the updates
# of the cell values, with the Schur complement $S$, as in
# {eq}`solver-condensation-stages`:
#
# $$
# \begin{aligned}
#   S\, \delta u &= -r_u + C M^{-1} \mathbf{r}_G, \\
#   S &:= A - C M^{-1} B.
# \end{aligned}
# $$ (volumes-schur)
#
# A Newton step solves the two equations in three operations:
#
# 1. Because $M$ is block diagonal, its inverse inverts each $d \times d$
#    matrix $M_K$ on its own, cell by cell.
# 2. The step forms $S$ and the right-hand side of {eq}`volumes-schur` with
#    $M^{-1}$, and solves {eq}`volumes-schur` for the updates of all cell
#    values at once by LU. Because $S$ has one unknown per cell, LU
#    factorizes a smaller system than the whole one, which has $d + 1$
#    unknowns per cell. $S$ couples each cell only to the neighbours of its
#    neighbours and stays sparse. With the exact inverse $M^{-1}$,
#    $\delta u$ is the same as from LU on the whole system.
# 3. The step substitutes $\delta u$ back into
#    {eq}`volumes-gradient-recovery`. With $M^{-1}$ block diagonal, the
#    update $\delta \mathbf{G}_K$ of each cell follows from its own block
#    $M_K$ and the updates of the cell values of its stencil
#    $\mathcal{N}(K)$.
#
# {py:class}`CondensingSolver <sumfem.solvers.CondensingSolver>` eliminates
# the unknowns it is given this way.
#
# ```{admonition} The solver inverts the diagonal blocks alone
# :class: note
#
# {py:class}`CondensingSolver <sumfem.solvers.CondensingSolver>` inverts only
# the diagonal blocks of the condensed unknowns' part of the Jacobian, and
# uses that inverse in place of the inverse of the whole part. For the
# gradients, the two agree, because $M$ is block diagonal. For unknowns whose
# equations couple their blocks, they would not, and the solver raises an
# error.
# ```
#
# We solve the corrected scheme at the slow flow on the finest warped mesh,
# once by LU on the whole system and once condensed:

# +
u = symbolic.Field("u", domain, ("DG", 0))
G = symbolic.Field("G", domain, ("DG", 0, (2,)))
model = create_two_point_residual(
    u, kappa, flows["slow"], mu, sources["slow"], exacts["slow"], centroids, G
)
finest = discrete.DomainMaps({domain: warped[sizes[-1]]})
solutions, seconds = {}, {}
for method in ("LU", "condensed"):
    disc = discrete.discretize([model], finest)
    disc.set({c: value for c, value in known.items() if c in disc})
    system = disc[model]
    if method == "condensed":
        solver = solvers.CondensingSolver(system, condensed=[G])
    else:
        solver = solvers.Solver(system)
    start = time.perf_counter()
    solver.solve()
    seconds[method] = time.perf_counter() - start
    solutions[method] = disc.function(u).x.array.copy()
# -

# The two solutions agree to round-off. The condensed solve factorizes only
# the Schur complement, of one unknown per cell, and takes less time:

# +
difference = np.abs(solutions["condensed"] - solutions["LU"]).max()
assert difference <= 1e-10 * np.abs(solutions["LU"]).max()
if MPI.COMM_WORLD.rank == 0:
    for method, time_taken in seconds.items():
        print(f"{method}: {time_taken:.3f} s")
# -

# In conclusion, the two-point fluxes make a finite volume scheme of first
# order. Where the flow dominates and no mesh resolves the layer, the upwinding
# lets the cell values follow the solution up to the layer. Where the facets are
# not orthogonal to the segments between the centroids, the scheme needs the
# non-orthogonal correction, with a gradient fitted in each cell. Condensing the
# gradients removes them from the LU solve without changing the solution.
# {doc}`04_hybrid_finite_volumes` derives a scheme that needs no correction, and
# {doc}`05_comparison` compares the methods.

# ## References
#
# ```{footbibliography}
# ```
