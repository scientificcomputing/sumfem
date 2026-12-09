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

# # Hybrid finite volumes
#
# On meshes whose facets are not orthogonal to the segments between the
# centroids, the two-point fluxes of {doc}`03_two_point_fluxes` need a
# correction, with a gradient fitted to the values in the neighbouring cells.
# Hybrid finite volumes, such as the SUSHI scheme of {footcite}`Eymard2010`,
# instead add an unknown on each facet. They take the mean gradient over a
# cell from the unknowns on its own facets.
#
# We derive the scheme for the diffusion problem on a polyhedral domain
# $\Omega \subset \mathbb{R}^d$, with a source $f$, a diffusivity $\kappa$
# constant in each cell, and the boundary value $g$:
#
# $$
# \begin{aligned}
#   -\nabla \cdot (\kappa \nabla u) &= f && \text{in } \Omega, \\
#   u &= g && \text{on } \partial\Omega.
# \end{aligned}
# $$ (volumes-hybrid-diffusion)
#
# We derive the scheme from the conservation over the cells and across the
# facets, and sumfem assembles it as the stationary point of an energy.
# {doc}`../tutorials/13_hybridized_finite_volumes` derives the same scheme as
# a hybridized discontinuous Galerkin method, with the flux as an unknown,
# and shows that eliminating its cell unknowns gives the Crouzeix-Raviart
# method.
#
# The test problem of {doc}`01_continuous_galerkin` adds a flow and a
# reaction to this problem. We test the scheme on it at a slow and a fast
# flow, on warped meshes whose facets are not orthogonal to the segments
# between the centroids.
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

# ## Hybrid finite volumes from conservation over cells and across facets
#
# The mean gradient over a cell gives fluxes that keep the facet balances
# but not the cell balances. The remainders of a Taylor expansion then tie
# the cell unknowns to the facets.
#
# ### The fluxes balance over each cell and across each facet
#
# A finite volume scheme starts from the balance of each cell. We integrate
# {eq}`volumes-hybrid-diffusion` over a cell $K$ of the mesh $\mathcal{K}$
# and apply the divergence theorem. Each facet $F$ of $K$ has a constant
# outward normal $\mathbf{n}_{KF}$, so the integral over $\partial K$ splits
# into the fluxes $F_{KF}$ out of $K$ through its facets. These fluxes carry
# away what the source produces in the cell:
#
# $$
# \begin{aligned}
#   \sum_{F \subset \partial K} F_{KF} &= \int_K f \,\mathrm{d}x, \\
#   F_{KF} &:= -\int_F \kappa \nabla u \cdot \mathbf{n}_{KF} \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-hybrid-cell-balance)
#
# An interior facet $F \in \mathcal{F}_I$ between the cells $K^+$ and $K^-$
# has the opposite normals $\mathbf{n}_{K^-F} = -\mathbf{n}_{K^+F}$. The flux
# $\kappa \nabla u \cdot \mathbf{n}$ of the solution is continuous across
# $F$, so what leaves $K^+$ through $F$ enters $K^-$:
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
# $\lambda_F$ on an interior facet. On a boundary facet $F \in \mathcal{F}_B$,
# $\lambda_F$ takes the boundary value $g$ of
# {eq}`volumes-hybrid-diffusion`. The two cells of an interior facet share
# $\lambda_F$, so the facet values of the scheme are single-valued. Below, we
# show how the scheme approximates the fluxes in terms of $u_K$ and
# $\lambda_F$.
#
# ### The facet unknowns give the mean gradient and the fluxes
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
#   of degree one {footcite}`CrouzeixRaviart1973`, whose functions are scalar
#   and linear in each cell.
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
# The gradient of the linear $\lambda_K$ is constant, so the mean gradient
# over the cell is the gradient of $\lambda_K$:
#
# $$
# \begin{aligned}
#   \nabla_K u &= \nabla \lambda_K.
# \end{aligned}
# $$ (volumes-hybrid-cell-gradient)
#
# Unlike the gradient of the two-point scheme, the mean gradient needs no
# fit to the neighbouring cells and no correction, as it comes from the
# facets of $K$ alone. If $u$ is linear, the Crouzeix-Raviart function with
# its facet means is $u$ itself, $\lambda_K = u$. In the scheme, the
# $\lambda_F$ are unknowns, and $\nabla_K u$ stands for $\nabla \lambda_K$.
#
# We replace $\nabla u$ in the flux of {eq}`volumes-hybrid-cell-balance` by
# the mean gradient {eq}`volumes-hybrid-cell-gradient`, and write $\kappa_K$
# for the constant $\kappa$ in $K$. The mean gradient is constant in $K$ and
# the normal is constant on $F$, so the integral over $F$ is a product:
#
# $$
# \begin{aligned}
#   F_{KF} &\approx -\kappa_K\, |F|\, \nabla \lambda_K \cdot \mathbf{n}_{KF}.
# \end{aligned}
# $$ (volumes-hybrid-gradient-flux)
#
# ### The fluxes of the mean gradient cannot balance a source
#
# We insert the fluxes {eq}`volumes-hybrid-gradient-flux` into the two
# balances {eq}`volumes-hybrid-cell-balance` and
# {eq}`volumes-hybrid-facet-balance`. We write $\kappa^\pm$ for $\kappa$ in $K^\pm$, and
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
# The sum of the fluxes vanishes, and the cell balance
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
# ### The remainders carry the source out of each cell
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
# The replacements are accurate to second order in the diameter $h_K$ of
# $K$, which bounds $|\mathbf{x} - \mathbf{c}_K|$ for every $\mathbf{x}$ in $K$.
# The Taylor expansion of a smooth $u$ about the centroid is:
#
# $$
# \begin{aligned}
#   u(\mathbf{x}) &= u(\mathbf{c}_K)
#     + \nabla u(\mathbf{c}_K) \cdot (\mathbf{x} - \mathbf{c}_K) + O(h_K^2).
# \end{aligned}
# $$ (volumes-hybrid-taylor-centroid)
#
# The centroid is the mean of the coordinates over $K$, so the linear term
# has zero mean over $K$. The cell mean is the value at the centroid up to
# second-order terms:
#
# $$
# \begin{aligned}
#   u_K &= u(\mathbf{c}_K) + O(h_K^2).
# \end{aligned}
# $$ (volumes-hybrid-cell-mean-order)
#
# The expansion of $\nabla u$ about the centroid has a linear term with zero
# mean over $K$ too, so the same holds for the mean gradient:
#
# $$
# \begin{aligned}
#   \nabla_K u &= \nabla u(\mathbf{c}_K) + O(h_K^2).
# \end{aligned}
# $$ (volumes-hybrid-mean-gradient-order)
#
# In $p_K$, the two replacements cost $O(h_K^2)$ and
# $O(h_K^2)\, |\mathbf{x} - \mathbf{c}_K| = O(h_K^3)$. The expansion $p_K$ matches
# {eq}`volumes-hybrid-taylor-centroid` up to second-order terms:
#
# $$
# \begin{aligned}
#   u(\mathbf{x}) &= p_K(\mathbf{x}) + O(h_K^2).
# \end{aligned}
# $$ (volumes-hybrid-linear-order)
#
# For a linear $u$, both replacements are exact, and $p_K = u$.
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
# For the means of a smooth $u$, the remainder is of second order. The
# centre $\mathbf{x}_F$ is the mean of the coordinates over $F$, so the
# linear term of the Taylor expansion of $u$ about $\mathbf{x}_F$ has zero
# mean over $F$, and the facet mean is the value at the centre up to
# second-order terms:
#
# $$
# \begin{aligned}
#   \lambda_F &= u(\mathbf{x}_F) + O(h_K^2).
# \end{aligned}
# $$ (volumes-hybrid-facet-mean-order)
#
# The expansion {eq}`volumes-hybrid-linear-order` at $\mathbf{x} =
# \mathbf{x}_F$ gives the same for $p_K$:
#
# $$
# \begin{aligned}
#   p_K(\mathbf{x}_F) &= u(\mathbf{x}_F) + O(h_K^2).
# \end{aligned}
# $$ (volumes-hybrid-expansion-order)
#
# In the remainder {eq}`volumes-hybrid-misfit`, the value $u(\mathbf{x}_F)$
# cancels:
#
# $$
# \begin{aligned}
#   R_{KF} &= \left( u(\mathbf{x}_F) + O(h_K^2) \right)
#     - \left( u(\mathbf{x}_F) + O(h_K^2) \right) = O(h_K^2).
# \end{aligned}
# $$ (volumes-hybrid-remainder-order)
#
# The remainder measures the part of $u$ that the linear $p_K$ leaves out.
#
# The linear $\lambda_K$ equals its Taylor expansion about $\mathbf{c}_K$.
# At the centre $\mathbf{x}_F$, where it takes the value $\lambda_F$, the
# expansion reads:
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
# On an affine simplex, each vertex lies on $d$ of the $d + 1$ facets, so the
# centroid is the mean of the centres of the facets:
#
# $$
# \begin{aligned}
#   \mathbf{c}_K &= \frac{1}{d + 1} \sum_{F \subset \partial K} \mathbf{x}_F.
# \end{aligned}
# $$ (volumes-hybrid-centroid-facets)
#
# At $\mathbf{c}_K$, a linear function takes the mean of its values at the
# centres of the facets. The linear $\lambda_K$ takes the value $\lambda_F$
# at the centre of each facet, by {eq}`volumes-hybrid-crouzeix-raviart`, so
# $\lambda_K(\mathbf{c}_K)$ is the mean of the facet unknowns of $K$. The
# remainder is the mean of the facet unknowns of $K$ minus $u_K$, and every
# facet of $K$ enters it alike:
#
# $$
# \begin{aligned}
#   R_{KF} &= \frac{1}{d + 1} \sum_{F' \subset \partial K} \lambda_{F'} - u_K.
# \end{aligned}
# $$ (volumes-hybrid-remainder-mean)
#
# The remainder is a difference of two values of $u$, not a flux. On a
# boundary facet $F$ of $K$, the two-point flux {eq}`volumes-two-point` turns
# such a difference into a flux with the weight $\kappa_K |F| / \delta_{KF}$,
# where $\delta_{KF}$ {eq}`volumes-distance` is the distance from
# $\mathbf{c}_K$ to $F$. SUSHI weights the remainder likewise, with a
# positive constant $\alpha$. It adds the weighted remainder to the fluxes in
# equal shares over the $d + 1$ facets, as every facet enters it alike. The
# energy below gives the same shares, through {eq}`volumes-hybrid-basis`:
#
# $$
# \begin{aligned}
#   F_{KF} &\approx -\kappa_K\, |F|\, \nabla \lambda_K \cdot \mathbf{n}_{KF}
#     - \frac{W_K}{d + 1} R_{KF}, \\
#   W_K &:= \sum_{F \subset \partial K}
#     \frac{\alpha\, \kappa_K |F|}{\delta_{KF}}.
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
# The cell balance {eq}`volumes-hybrid-remainder-balance` fixes the
# remainder term of each facet at the share
# $\frac{1}{d + 1} \int_K f \,\mathrm{d}x$ of the source, whatever $\alpha$.
# We insert the full fluxes {eq}`volumes-hybrid-full-flux` into the facet
# balance {eq}`volumes-hybrid-facet-balance`, with the remainder term of
# each cell replaced by its share of the source. The result replaces the
# facet equation {eq}`volumes-hybrid-gradient-facet` of the fluxes of the
# mean gradient alone: the normal flux of $\lambda$ jumps across $F$ by the
# shares of the two cells:
#
# $$
# \begin{aligned}
#   \kappa^+ \nabla \lambda^+ \cdot \mathbf{n}
#     - \kappa^- \nabla \lambda^- \cdot \mathbf{n}
#     &= \frac{1}{(d + 1)\, |F|} \left( \int_{K^+} f \,\mathrm{d}x
#     + \int_{K^-} f \,\mathrm{d}x \right).
# \end{aligned}
# $$ (volumes-hybrid-full-facet)
#
# For pure diffusion, the facet unknowns, and with them the fluxes, do not
# depend on $\alpha$. The constant $\alpha$ sets only how far $u_K$ lies
# from $\lambda_K(\mathbf{c}_K)$, through the cell balance
# {eq}`volumes-hybrid-remainder-balance`. Reaction and flow act on $u_K$, so
# with them $\alpha$ changes the whole solution. The sumfem models take by
# default the $\alpha$ of SUSHI, and the code below keeps it.
#
# The weight keeps the remainder of second order, as for the means of a
# smooth $u$ in {eq}`volumes-hybrid-remainder-order`. The area $|F|$ scales
# as $h_K^{d - 1}$ and the distance $\delta_{KF}$ as $h_K$, so $W_K$ scales as
# $\alpha \kappa_K h_K^{d - 2}$, while the source of the cell scales as
# $h_K^d$. By {eq}`volumes-hybrid-remainder-balance`, the remainder then
# scales as $h_K^2 / (\alpha \kappa_K)$:
#
# $$
# \begin{aligned}
#   R_{KF} &= -\frac{1}{W_K} \int_K f \,\mathrm{d}x
#     = O\!\left( \frac{h_K^2}{\alpha\, \kappa_K} \right).
# \end{aligned}
# $$ (volumes-hybrid-remainder-scaling)
#
# For any fixed $\alpha$, the remainder of the scheme is of the same order
# as that of the means of a smooth $u$.
#
# The scheme reads in full:
#
# ```{admonition} The hybrid scheme
# :class: note
#
# Find the cell unknowns $u_K$ and the Crouzeix-Raviart function $\lambda$
# such that
#
# $$
# \begin{aligned}
#   \sum_{F \subset \partial K} F_{KF} &= \int_K f \,\mathrm{d}x
#     && \text{for each cell } K \in \mathcal{K}, \\
#   F_{K^+F} + F_{K^-F} &= 0
#     && \text{for each interior facet } F \in \mathcal{F}_I, \\
#   \lambda_F &= g(\mathbf{x}_F)
#     && \text{for each boundary facet } F \in \mathcal{F}_B,
# \end{aligned}
# $$ (volumes-hybrid-scheme)
#
# with the flux through each facet $F$ of each cell $K$:
#
# $$
# \begin{aligned}
#   F_{KF} &= -\kappa_K\, |F|\, \nabla \lambda_K \cdot \mathbf{n}_{KF}
#     + \frac{W_K}{d + 1} \left( u_K - \lambda_K(\mathbf{c}_K) \right).
# \end{aligned}
# $$ (volumes-hybrid-scheme-flux)
# ```
#
# ### The scheme is the stationary point of an energy
#
# Instead of assembling the fluxes of {eq}`volumes-hybrid-scheme`, we view
# the scheme as the stationary point of an energy, as Poisson's equation in
# {doc}`../getting_started/04_energy_functionals`. The models below hold this
# energy, and sumfem derives the equations from it. The energy is that of
# the diffusion of $\lambda$, plus the weighted squares of the remainders.
# The remainder is the same on all facets of $K$, so the integrals of the
# weights $\alpha \kappa_K / \delta_{KF}$ over the facets of $K$ sum to
# $W_K$ of {eq}`volumes-hybrid-full-flux`:
#
# $$
# \begin{aligned}
#   E(u, \lambda) &= \frac{1}{2} \int_\Omega \kappa\, |\nabla \lambda|^2
#     \,\mathrm{d}x
#     + \frac{1}{2} \sum_K \sum_{F \subset \partial K} \int_F
#     \frac{\alpha\, \kappa_K}{\delta_{KF}}
#     \left( \lambda_K(\mathbf{c}_K) - u_K \right)^2 \mathrm{d}s \\
#   &= \frac{1}{2} \int_\Omega \kappa\, |\nabla \lambda|^2 \,\mathrm{d}x
#     + \frac{1}{2} \sum_K W_K \left( \lambda_K(\mathbf{c}_K) - u_K
#     \right)^2.
# \end{aligned}
# $$ (volumes-hybrid-energy)
#
# We subtract the work of the source from the energy:
#
# $$
# \begin{aligned}
#   \Pi(u, \lambda) &= E(u, \lambda) - \sum_K u_K \int_K f \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-potential)
#
# We differentiate $\Pi$ in the direction of a function $w$, constant in
# each cell, and a Crouzeix-Raviart function $v$. With $v_K$ the restriction
# of $v$ to $K$, the derivative is the residual that sumfem assembles:
#
# $$
# \begin{aligned}
#   \Pi'(u, \lambda)[w, v] &= \int_\Omega \kappa\, \nabla \lambda \cdot
#     \nabla v \,\mathrm{d}x
#     + \sum_K W_K \left( \lambda_K(\mathbf{c}_K) - u_K \right)
#     \left( v_K(\mathbf{c}_K) - w_K \right)
#     - \sum_K w_K \int_K f \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-energy-variation)
#
# At a stationary point, the derivative vanishes in every direction. It
# suffices to test with the basis functions, which gives one equation per
# unknown. The basis function $1_K$ of a cell unknown $u_K$ is one in $K$ and
# zero elsewhere. With $w = 1_K$ and $v = 0$, the derivative is the cell balance
# of {eq}`volumes-hybrid-scheme`, by {eq}`volumes-hybrid-scheme-flux` and
# {eq}`volumes-hybrid-normals`:
#
# $$
# \begin{aligned}
#   \Pi'(u, \lambda)[1_K, 0]
#     &= W_K \left( u_K - \lambda_K(\mathbf{c}_K) \right)
#     - \int_K f \,\mathrm{d}x
#     = \sum_{F \subset \partial K} F_{KF} - \int_K f \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-energy-cell)
#
# The basis function $\varphi_F$ of a facet unknown is dual to the degrees
# of freedom: it is one at the centre of $F$ and zero at the centres of the
# other facets. It is linear in each cell, so these are its means over the
# facets. For each cell $K$ of $F$, the divergence theorem gives the integral
# of its gradient over $K$, as in {eq}`volumes-hybrid-mean-gradient`. Its
# value at the centroid is the mean of its facet values, as in
# {eq}`volumes-hybrid-centroid-facets`. Both vanish in the other cells:
#
# $$
# \begin{aligned}
#   \int_K \nabla \varphi_F \,\mathrm{d}x &= |F|\, \mathbf{n}_{KF}, \\
#   \varphi_F(\mathbf{c}_K) &= \frac{1}{d + 1}.
# \end{aligned}
# $$ (volumes-hybrid-basis)
#
# With $w = 0$ and $v = \varphi_F$ on an interior facet, the derivative is
# minus the facet balance of {eq}`volumes-hybrid-scheme`:
#
# $$
# \begin{aligned}
#   \Pi'(u, \lambda)[0, \varphi_F]
#     &= \sum_{K \supset F} \left( \kappa_K\, |F|\, \nabla \lambda_K \cdot
#     \mathbf{n}_{KF} + \frac{W_K}{d + 1} \left( \lambda_K(\mathbf{c}_K)
#     - u_K \right) \right)
#     = -\left( F_{K^+F} + F_{K^-F} \right).
# \end{aligned}
# $$ (volumes-hybrid-energy-facet)
#
# The derivative vanishes in every direction exactly where the
# equations {eq}`volumes-hybrid-scheme` hold, with the boundary facet
# unknowns fixed by a Dirichlet condition. The stationary point of the
# energy is the solution of the scheme.
#
# ### Two sumfem models hold the energy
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
# It evaluates $\lambda_K(\mathbf{c}_K)$ as
# $\lambda(\mathbf{x}) + \nabla \lambda \cdot (\mathbf{c}_K - \mathbf{x})$ at
# the quadrature points $\mathbf{x}$ of the facets. As $\lambda_K$ is linear,
# this is the same value at every point of $K$.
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
# Neumann and Robin conditions enter the equations of the facet unknowns,
# as the note {ref}`Neumann and Robin conditions
# <volumes-hybrid-boundary-note>` of
# {doc}`../tutorials/13_hybridized_finite_volumes` shows.
#
# The residual of the hybrid scheme keeps the reaction and the source of the
# cell terms {eq}`volumes-cells`, and the upwinding of
# {doc}`02_weighted_averages`. The hybrid diffusion replaces the two-point
# fluxes, their correction and the fit. A Dirichlet condition on the facet
# unknowns replaces the two-point boundary flux $a_B^0$ of
# {eq}`volumes-two-point`:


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

# The data carry units, as in {doc}`01_continuous_galerkin`. The diffusivity
# is a {py:class}`KnownCoefficient <sumfem.symbolic.KnownCoefficient>` of
# degree zero:

m, s = syu.meter, syu.second
domain = symbolic.Domain("square", "triangle")
kappa = symbolic.KnownCoefficient(
    "kappa", domain, ("DG", 0), unit=m**2 / s, scale=kappa_right
)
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

# The meshes are the warped meshes of {doc}`03_two_point_fluxes`, whose
# facets are not orthogonal to the segments between the centroids. Each is a
# unit square of crossed triangles, refined from the last, with an even
# number of cells along each side so that the line between the halves lies
# on facets. The warp tilts the facets, while it keeps the boundary and the
# line between the halves in place:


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
# We solve the scheme on each mesh as in {doc}`01_continuous_galerkin`. We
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

# ## The hybrid scheme converges at first order on warped meshes
#
# We solve the hybrid scheme at both speeds on the warped meshes:

# +
errors, coarsest = {}, {}
for case, speed in speeds.items():
    u = symbolic.Field("u", domain, ("DG", 0))
    facet_values = symbolic.Field("u_F", domain, ("CR", 1))
    model, boundary = create_hybrid_residual(
        u, facet_values, kappa, flows[case], mu, sources[case], exacts[case]
    )
    key = ("hybrid", case)
    errors[key], coarsest[key] = compute_errors(
        f"hybrid, {case} flow", model, [boundary], speed, warped
    )
# -

# At the slow flow, the scheme converges at first order across the jump,
# without a correction. At the fast flow, no mesh resolves the layer. As for
# the two-point fluxes in {doc}`03_two_point_fluxes`, the scheme still
# converges at first order, over the whole square and upstream of the layer.
# The layer is far thinner than a cell, and the error of a constant in each
# cell dominates:

# +
for case, regions in (("slow", [0]), ("fast", [0, 1])):
    for column in regions:
        error = errors["hybrid", case][:, column]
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
    coarsest["hybrid", "fast"], [line_x, 0.0], [line_x, 1.0], 401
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
        label="hybrid",
    )
    ax.set(xlabel="$y$", ylabel=f"$u({line_x}, y)$")
    ax.set_title("Hybrid finite volumes, fast flow, warped mesh")
    ax.legend()
    plt.show()
# -

# The solution follows the exact solution in steps of one value per cell up
# to the layer, and misses only its drop to the boundary value within the
# last cell.
#
# In conclusion, hybrid finite volumes take the mean gradient over each cell
# from the unknowns on its own facets. The scheme converges at first order
# on meshes whose facets are not orthogonal to the segments between the
# centroids, without a correction and without a fitted gradient. Where the
# flow dominates and no mesh resolves the layer, the upwinding lets the cell
# values follow the solution up to the layer. {doc}`05_comparison` compares
# the scheme with the corrected two-point fluxes of
# {doc}`03_two_point_fluxes` and with continuous Galerkin, on the same warped
# meshes.

# ## References
#
# ```{footbibliography}
# ```
