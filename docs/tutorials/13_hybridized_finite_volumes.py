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

# # Hybrid finite volumes as a hybridized discontinuous Galerkin method
#
# This tutorial illustrates how to:
#
# - Write the hybrid finite volumes of
#   {doc}`../high_peclet/04_hybrid_finite_volumes` as a hybridized
#   discontinuous Galerkin method, with the flux as an unknown
# - Eliminate the flux, which gives back the hybrid finite volumes, and the
#   cell unknowns, which gives the Crouzeix-Raviart method
# - Solve the hybridized and the non-hybridized forms in sumfem and compare
#   them
#
# We take the diffusion problem {eq}`volumes-hybrid-diffusion` of
# {doc}`../high_peclet/04_hybrid_finite_volumes`, with its notation: the cell
# unknowns $u_K$, the facet unknowns $\lambda_F$ of a Crouzeix-Raviart
# function $\lambda$, and the scheme {eq}`volumes-hybrid-scheme`.
#
# The modules that are used are imported:

# +
from mpi4py import MPI

import dolfinx.mesh
import numpy as np
import ufl

from sumfem import discrete, models, solvers, symbolic
from sumfem.post_processing import norm

# -

# ## The trace becomes an unknown with its own equation
#
# Arnold, Brezzi, Cockburn and Marini {footcite}`Arnold2002` write the
# diffusion {eq}`volumes-hybrid-diffusion` as a first-order system for the
# flux $\boldsymbol\sigma$ and the concentration $u$:
#
# $$
# \begin{aligned}
#   \kappa^{-1} \boldsymbol\sigma + \nabla u &= 0, \\
#   \nabla \cdot \boldsymbol\sigma &= f.
# \end{aligned}
# $$ (volumes-hybrid-first-order)
#
# They test each equation on a single cell $K$, with the functions
# $\boldsymbol\tau$ and $w$, integrate by parts, and replace $u$ and
# $\boldsymbol\sigma$ on $\partial K$ by the numerical fluxes $\hat{u}$ and
# $\hat{\boldsymbol\sigma}$:
#
# $$
# \begin{aligned}
#   \int_K \kappa^{-1} \boldsymbol\sigma_h \cdot \boldsymbol\tau \,\mathrm{d}x
#     - \int_K u_h\, \nabla \cdot \boldsymbol\tau \,\mathrm{d}x
#     + \int_{\partial K} \hat{u}\, \boldsymbol\tau \cdot \mathbf{n}_K
#     \,\mathrm{d}s &= 0, \\
#   -\int_K \boldsymbol\sigma_h \cdot \nabla w \,\mathrm{d}x
#     + \int_{\partial K} \hat{\boldsymbol\sigma} \cdot \mathbf{n}_K\, w
#     \,\mathrm{d}s &= \int_K f w \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-flux-formulation)
#
# The numerical fluxes are closed-form expressions of the unknowns $u_h$ and
# $\boldsymbol\sigma_h$, so the two equations determine the two unknowns.
# Each choice of the spaces and the expressions gives one discontinuous
# Galerkin method.
#
# Cockburn, Gopalakrishnan and Lazarov {footcite}`Cockburn2009` hybridize the
# formulation: the trace $\hat{u}$ becomes an unknown $\lambda$ of its own,
# with one value on each facet, and $\hat{\boldsymbol\sigma}$ a closed-form
# expression of $u_h$, $\boldsymbol\sigma_h$ and $\lambda$. The new unknown
# needs an equation. The normal flux $\hat{\boldsymbol\sigma} \cdot
# \mathbf{n}$ must balance across each facet, which they test with the
# functions $v$ of the space of $\lambda$. On the boundary, $\lambda$ takes
# the Dirichlet value $g$ of {eq}`volumes-hybrid-diffusion` and $v$ vanishes, so the
# balance holds on the interior facets only:
#
# $$
# \begin{aligned}
#   \sum_K \int_{\partial K} \hat{\boldsymbol\sigma} \cdot \mathbf{n}_K\, v
#     \,\mathrm{d}s &= 0.
# \end{aligned}
# $$ (volumes-hybrid-conservation)
#
# The hybrid scheme takes fields that are constant in each cell, and the
# Crouzeix-Raviart space for $\lambda$:
#
# $$
# \begin{aligned}
#   Q &:= \{ q \in L^2(\Omega) : q|_K \text{ is constant in each cell } K \},
#   \\
#   \Sigma &:= \{ \boldsymbol\tau \in L^2(\Omega)^d : \boldsymbol\tau|_K
#     \text{ is constant in each cell } K \}, \\
#   V &:= \{ v : v|_K \text{ is linear in each cell } K \text{ and }
#     v \text{ is continuous at the centre of each interior facet} \}, \\
#   V_0 &:= \{ v \in V : v(\mathbf{x}_F) = 0
#     \text{ for each boundary facet } F \}.
# \end{aligned}
# $$ (volumes-hybrid-spaces)
#
# We seek $u_h \in Q$, $\boldsymbol\sigma_h \in \Sigma$ and $\lambda \in V$,
# with $\lambda_F = g(\mathbf{x}_F)$ on the boundary facets. We test with
# each $\boldsymbol\tau \in \Sigma$, $w \in Q$ and $v \in V_0$, and write
# $u_K$ and $\boldsymbol\sigma_K$ for the values of $u_h$ and
# $\boldsymbol\sigma_h$ in $K$. The numerical fluxes of the scheme are the
# facet unknowns and the scheme flux {eq}`volumes-hybrid-scheme-flux` per
# unit area:
#
# $$
# \begin{aligned}
#   \hat{u}|_F &:= \lambda_F, \\
#   \hat{\boldsymbol\sigma} \cdot \mathbf{n}_{KF} &:= \boldsymbol\sigma_K
#     \cdot \mathbf{n}_{KF} + \frac{W_K}{(d + 1)\, |F|}
#     \left( u_K - \lambda_K(\mathbf{c}_K) \right).
# \end{aligned}
# $$ (volumes-hybrid-numerical-flux)
#
# A test field $\boldsymbol\tau \in \Sigma$ has no divergence in $K$, so the
# first equation of {eq}`volumes-hybrid-flux-formulation` gives the mean
# gradient {eq}`volumes-hybrid-mean-gradient`:
#
# $$
# \begin{aligned}
#   \boldsymbol\sigma_K &= -\frac{\kappa_K}{|K|}
#     \sum_{F \subset \partial K} |F|\, \lambda_F\, \mathbf{n}_{KF}
#     = -\kappa_K \nabla \lambda_K.
# \end{aligned}
# $$ (volumes-hybrid-flux-gradient)
#
# The normal flux $\hat{\boldsymbol\sigma} \cdot \mathbf{n}_{KF}$ is constant
# on $F$, so the flux through $F$ is
# $F_{KF} = |F|\, \hat{\boldsymbol\sigma} \cdot \mathbf{n}_{KF}$, the scheme
# flux {eq}`volumes-hybrid-scheme-flux`. The test function $w = 1_K$ has no
# gradient, so the second equation of {eq}`volumes-hybrid-flux-formulation`
# is the cell balance {eq}`volumes-hybrid-cell-balance` of the scheme:
#
# $$
# \begin{aligned}
#   \sum_{F \subset \partial K} F_{KF} &= \int_K f \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-flux-cell)
#
# The basis function $\varphi_F$ of an interior facet has the mean one over
# $F$ and zero over the other facets. With $v = \varphi_F$, the conservation
# {eq}`volumes-hybrid-conservation` is the facet balance
# {eq}`volumes-hybrid-facet-balance` of the scheme:
#
# $$
# \begin{aligned}
#   F_{K^+F} + F_{K^-F} &= 0.
# \end{aligned}
# $$ (volumes-hybrid-flux-facet)
#
# Concluding, with the extra unknown $\lambda$, we have transformed
# {eq}`volumes-hybrid-flux-formulation` into three equations. Find
# $u_h \in Q$, $\boldsymbol\sigma_h \in \Sigma$ and $\lambda \in V$, with
# $\lambda_F = g(\mathbf{x}_F)$ on the boundary facets, such that for each
# $\boldsymbol\tau \in \Sigma$, $w \in Q$ and $v \in V_0$, with the numerical
# fluxes {eq}`volumes-hybrid-numerical-flux`:
#
# $$
# \begin{aligned}
#   \sum_K \left( \int_K \kappa^{-1} \boldsymbol\sigma_h \cdot
#     \boldsymbol\tau \,\mathrm{d}x
#     - \int_K u_h\, \nabla \cdot \boldsymbol\tau \,\mathrm{d}x
#     + \int_{\partial K} \hat{u}\, \boldsymbol\tau \cdot \mathbf{n}_K
#     \,\mathrm{d}s \right) &= 0, \\
#   \sum_K \left( -\int_K \boldsymbol\sigma_h \cdot \nabla w \,\mathrm{d}x
#     + \int_{\partial K} \hat{\boldsymbol\sigma} \cdot \mathbf{n}_K\, w
#     \,\mathrm{d}s \right) &= \int_\Omega f w \,\mathrm{d}x, \\
#   \sum_K \int_{\partial K} \hat{\boldsymbol\sigma} \cdot \mathbf{n}_K\, v
#     \,\mathrm{d}s &= 0.
# \end{aligned}
# $$ (volumes-hybrid-hybridized)
#
# (volumes-hybrid-boundary-note)=
# ````{admonition} Neumann and Robin conditions
# :class: note dropdown
#
# The problem {eq}`volumes-hybrid-diffusion` has a Dirichlet condition on
# the whole boundary. Let the
# boundary instead have a Dirichlet part $\Gamma_D$, a Neumann part
# $\Gamma_N$ with the outward flux $g_N$, and a Robin part $\Gamma_R$:
#
# $$
# \begin{aligned}
#   u &= g && \text{on } \Gamma_D, \\
#   \boldsymbol\sigma \cdot \mathbf{n} &= g_N && \text{on } \Gamma_N, \\
#   \boldsymbol\sigma \cdot \mathbf{n} &= r\, (u - u_\infty)
#     && \text{on } \Gamma_R.
# \end{aligned}
# $$ (volumes-hybrid-boundary-conditions)
#
# In {eq}`volumes-hybrid-hybridized`, $\lambda_F = g(\mathbf{x}_F)$ then holds
# on the facets of $\Gamma_D$ only, and the test functions $v$ vanish only at
# their centres. The outward fluxes on $\Gamma_N$ and $\Gamma_R$ enter the
# right-hand side of its third equation:
#
# $$
# \begin{aligned}
#   \sum_K \int_{\partial K} \hat{\boldsymbol\sigma} \cdot \mathbf{n}_K\, v
#     \,\mathrm{d}s &= \int_{\Gamma_N} g_N\, v \,\mathrm{d}s
#     + \int_{\Gamma_R} r\, (\lambda - u_\infty)\, v \,\mathrm{d}s.
# \end{aligned}
# $$ (volumes-hybrid-natural-conditions)
#
# In sumfem, {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>` adds these
# terms to the equation of the facet unknowns. It takes the inflow, which is
# minus the outward flux. With the parts marked `"Dirichlet"`, `"Neumann"`
# and `"Robin"` on the mesh, the terms extend the model of either form
# below, and the Dirichlet condition moves to its part:
#
# ```python
# model += models.BoundaryFlux("neumann", facet_values, -g_N, ("Neumann",))
# model += models.BoundaryFlux(
#     "robin", facet_values, r * (u_inf - facet_values), ("Robin",)
# )
# bc = symbolic.DirichletBC(facet_values, "Dirichlet", g)
# ```
# ````
#
# (volumes-hybrid-flux-sumfem)=
# ## The hybridized flux formulation in sumfem
#
# sumfem solves the three equations {eq}`volumes-hybrid-hybridized` as they
# stand, with $\boldsymbol\sigma_h$ as a third unknown. We first write them
# with integrals over $\Omega$. A test field
# $\boldsymbol\tau \in \Sigma$ has no divergence, and its integral against
# $\lambda$ over $\partial K$ is that against $\nabla \lambda$ over $K$, by
# {eq}`volumes-hybrid-mean-gradient`. Minus the first equation of
# {eq}`volumes-hybrid-hybridized` is thus:
#
# $$
# \begin{aligned}
#   -\int_\Omega \kappa^{-1} \boldsymbol\sigma_h \cdot \boldsymbol\tau
#     \,\mathrm{d}x
#     - \int_\Omega \boldsymbol\tau \cdot \nabla \lambda \,\mathrm{d}x &= 0.
# \end{aligned}
# $$ (volumes-hybrid-flux-law)
#
# We subtract the third equation of {eq}`volumes-hybrid-hybridized` from the
# second. A test function $w \in Q$ has no gradient in a cell, and the normal
# flux $\hat{\boldsymbol\sigma} \cdot \mathbf{n}_{KF}$ is constant on each
# facet, so the integrals over $\partial K$ become sums over the facets:
#
# $$
# \begin{aligned}
#   \sum_K \sum_{F \subset \partial K} |F|\, \hat{\boldsymbol\sigma} \cdot
#     \mathbf{n}_{KF} \left( w_K - v_F \right)
#     &= \int_\Omega f w \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-flux-difference)
#
# The two terms of the numerical flux {eq}`volumes-hybrid-numerical-flux`
# give two terms. The constant $\boldsymbol\sigma_K$ has no net flux out of
# $K$, by {eq}`volumes-hybrid-normals`, and its flux against the $v_F$ is
# that against $\nabla v$ over $K$. The stabilization gives the derivative
# of the second term $J$ of the energy {eq}`volumes-hybrid-energy`, by
# {eq}`volumes-hybrid-centroid-facets`:
#
# $$
# \begin{aligned}
#   J(u, \lambda) &:= \frac{1}{2} \sum_K W_K \left( \lambda_K(\mathbf{c}_K)
#     - u_K \right)^2, \\
#   J'(u, \lambda)[w, v] - \int_\Omega \boldsymbol\sigma_h \cdot \nabla v
#     \,\mathrm{d}x &= \int_\Omega f w \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-flux-balances)
#
# {py:class}`HybridStabilization <sumfem.models.HybridStabilization>` gives
# the derivative of $J$. A model of this tutorial gives the terms of
# $\boldsymbol\sigma_h$ in {eq}`volumes-hybrid-flux-law` and
# {eq}`volumes-hybrid-flux-balances`:


# +
class FluxLaw(symbolic.Residual):
    """The flux law of the hybridized flux formulation and its coupling.

    The terms of the flux in the flux law and in the balances of the
    hybridized flux formulation.

    Args:
        name: Name of the model.
        flux: The flux, a vector constant in each cell.
        facet_field: The facet unknowns, of the Crouzeix-Raviart element.
        diffusivity: The diffusivity, constant in each cell.
    """

    def __init__(self, name, flux, facet_field, diffusivity):
        super().__init__(name)
        self._flux = flux
        self._facet_field = facet_field
        self._diffusivity = diffusivity

    def residual(self):
        sigma, lam = self._flux, self._facet_field
        return (
            -ufl.inner(sigma / self._diffusivity, sigma.v)
            - ufl.inner(sigma.v, ufl.grad(lam))
            - ufl.inner(sigma, ufl.grad(lam.v))
        ) * sigma.domain.dx()


# -

# The residual of the hybridized form sums the source, the stabilization and
# the flux law. The hybrid finite volumes of
# {doc}`../high_peclet/04_hybrid_finite_volumes` replace the flux law by the
# diffusion of the facet unknowns, in
# {py:class}`HybridDiffusion <sumfem.models.HybridDiffusion>`. Both take the
# stabilization $\alpha$ and the boundary value $g$:


# +
def create_flux_residual(u, facet_values, flux, kappa, f, g, alpha):
    """Create the residual of the hybridized form and its boundary condition.

    Args:
        u: The cell unknowns, piecewise constant.
        facet_values: The facet unknowns, of the Crouzeix-Raviart element.
        flux: The flux, a vector constant in each cell.
        kappa: The diffusivity, constant in each cell.
        f: The source.
        g: The boundary value.
        alpha: The stabilization.

    Returns:
        The residual, and the boundary condition of the facet unknowns.
    """
    stabilization = models.HybridStabilization(
        "stabilization", u, facet_values, kappa, alpha
    )
    model = (
        models.Source("source", u, f)
        + stabilization.to_residual([u, facet_values])
        + FluxLaw("flux_law", flux, facet_values, kappa)
    )
    return model, symbolic.DirichletBC(facet_values, "Boundary", g)


def create_hybrid_residual(u, facet_values, kappa, f, g, alpha):
    """Create the residual of the hybrid finite volumes and its condition.

    Args:
        u: The cell unknowns, piecewise constant.
        facet_values: The facet unknowns, of the Crouzeix-Raviart element.
        kappa: The diffusivity, constant in each cell.
        f: The source.
        g: The boundary value.
        alpha: The stabilization.

    Returns:
        The residual, and the boundary condition of the facet unknowns.
    """
    model = models.Source("source", u, f) + models.HybridDiffusion(
        "diffusion", u, facet_values, kappa, alpha
    )
    return model, symbolic.DirichletBC(facet_values, "Boundary", g)


# -

# ## Eliminating the flux gives back the hybrid finite volumes
#
# Equations {eq}`volumes-hybrid-flux-law` and
# {eq}`volumes-hybrid-flux-balances` are the derivatives of a Lagrangian in
# $\boldsymbol\sigma_h$ and in $(u_h, \lambda)$:
#
# $$
# \begin{aligned}
#   L(\boldsymbol\sigma_h, u_h, \lambda) &= -\frac{1}{2} \int_\Omega
#     \kappa^{-1} |\boldsymbol\sigma_h|^2 \,\mathrm{d}x
#     - \int_\Omega \boldsymbol\sigma_h \cdot \nabla \lambda \,\mathrm{d}x
#     + J(u_h, \lambda) - \int_\Omega f u_h \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-lagrangian)
#
# Its derivative in $\boldsymbol\sigma_h$ vanishes for
# $\boldsymbol\sigma_h = -\kappa \nabla \lambda$, as in
# {eq}`volumes-hybrid-flux-gradient`. Inserted into $L$, this flux gives the
# energy minus the work of the source, $\Pi$ of
# {eq}`volumes-hybrid-energy-variation`:
#
# $$
# \begin{aligned}
#   L(-\kappa \nabla \lambda, u_h, \lambda) &= \Pi(u_h, \lambda).
# \end{aligned}
# $$ (volumes-hybrid-lagrangian-eliminated)
#
# The stationary points of $L$ and $\Pi$ thus have the same cell and facet
# unknowns: the hybridized flux formulation has the solution of the hybrid
# finite volumes. Section {ref}`volumes-hybrid-same-solution` confirms this
# on a test problem.
#
# ## Eliminating the cell unknowns gives the Crouzeix-Raviart method
#
# For the diffusion problem {eq}`volumes-hybrid-diffusion`, without a flow or
# a reaction, we can reduce the system {eq}`volumes-hybrid-hybridized` to the
# facet unknowns alone.
# The reduction gives the Crouzeix-Raviart method, and one value of $\alpha$
# gives the cell values of the Raviart-Thomas mixed method.
#
# ### The facet unknowns do not depend on $\alpha$
#
# With the numerical flux {eq}`volumes-hybrid-numerical-flux`, the cell
# balance {eq}`volumes-hybrid-flux-cell` is
# {eq}`volumes-hybrid-remainder-balance`, as in the hybrid finite volumes. It
# is linear in $u_K$, with the coefficient $W_K$, and holds no other cell
# unknown. It thus
# expresses $u_K$ in terms of the facet unknowns $\lambda_F$ of the facets
# $F \subset \partial K$:
#
# $$
# \begin{aligned}
#   u_K &= \lambda_K(\mathbf{c}_K) + \frac{1}{W_K} \int_K f \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-cell-value)
#
# We insert {eq}`volumes-hybrid-cell-value` into the fluxes
# $F_{KF} = |F|\, \hat{\boldsymbol\sigma} \cdot \mathbf{n}_{KF}$ of the
# third equation of {eq}`volumes-hybrid-hybridized`, with the numerical flux
# {eq}`volumes-hybrid-numerical-flux`. The weight $W_K$, and with it
# $\alpha$, cancels:
#
# $$
# \begin{aligned}
#   F_{KF} &= -\kappa_K\, |F|\, \nabla \lambda_K \cdot \mathbf{n}_{KF}
#     + \frac{1}{d + 1} \int_K f \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-condensed-flux)
#
# A test function $v \in V_0$ has the mean $v_F$ over each facet $F$. As
# $\hat{\boldsymbol\sigma} \cdot \mathbf{n}_{KF}$ is constant on $F$, the
# third equation of {eq}`volumes-hybrid-hybridized` is a sum over the
# cells:
#
# $$
# \begin{aligned}
#   \sum_K \sum_{F \subset \partial K} v_F\, F_{KF} &= 0.
# \end{aligned}
# $$ (volumes-hybrid-tested-facets)
#
# The mean gradient {eq}`volumes-hybrid-mean-gradient` of $v$ and its centroid
# value {eq}`volumes-hybrid-centroid-facets` turn the two terms of
# {eq}`volumes-hybrid-condensed-flux` into integrals over $K$:
#
# $$
# \begin{aligned}
#   \sum_{F \subset \partial K} v_F\, F_{KF}
#     &= -\kappa_K \nabla \lambda_K \cdot \sum_{F \subset \partial K}
#     |F|\, v_F\, \mathbf{n}_{KF}
#     + \frac{1}{d + 1} \sum_{F \subset \partial K} v_F \int_K f \,\mathrm{d}x
#     \\
#   &= -\int_K \kappa\, \nabla \lambda \cdot \nabla v \,\mathrm{d}x
#     + v_K(\mathbf{c}_K) \int_K f \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-hybrid-tested-cell)
#
# Take a source with the constant value $f_K$ in each cell $K$. As $v_K$ is
# linear, $v_K(\mathbf{c}_K) \int_K f \,\mathrm{d}x = \int_K f v
# \,\mathrm{d}x$. This static condensation thus leaves a system for the
# facet unknowns alone, the same for any $\alpha$. It is the nonconforming
# method of Crouzeix and Raviart {footcite}`CrouzeixRaviart1973`:
#
# $$
# \begin{aligned}
#   \int_\Omega \kappa\, \nabla \lambda \cdot \nabla v \,\mathrm{d}x
#     &= \int_\Omega f v \,\mathrm{d}x
#     \text{ for each } v \in V_0.
# \end{aligned}
# $$ (volumes-hybrid-crouzeix-raviart-method)
#
# Once $\lambda$ is solved, {eq}`volumes-hybrid-cell-value` gives the cell
# unknowns, cell by cell. The derivative
# {eq}`volumes-hybrid-energy-variation` with $w = 0$ gives the same equation
# for $\lambda$, as its derivative in the direction $\varphi_F$ is minus the
# facet balance, by {eq}`volumes-hybrid-energy-facet`.
#
# ### The Crouzeix-Raviart method in sumfem
#
# The Crouzeix-Raviart method {eq}`volumes-hybrid-crouzeix-raviart-method` is
# the diffusion of a field of the Crouzeix-Raviart element, with the source:


# +
def create_crouzeix_raviart_residual(facet_values, kappa, f, g):
    """Create the residual of the Crouzeix-Raviart method and its condition.

    Args:
        facet_values: The unknowns, of the Crouzeix-Raviart element.
        kappa: The diffusivity, constant in each cell.
        f: The source, constant in each cell.
        g: The boundary value.

    Returns:
        The residual, and the boundary condition of the unknowns.
    """
    model = models.Diffusion("diffusion", facet_values, kappa) + models.Source(
        "source", facet_values, f
    )
    return model, symbolic.DirichletBC(facet_values, "Boundary", g)


# -

# The cell unknowns follow from the cell balance
# {eq}`volumes-hybrid-remainder-balance` with $\lambda$ given. Its terms are
# the derivative of $J$ in $u_h$, and the source. A model of this tutorial
# holds them, with $\lambda$ a known coefficient instead of a field:


# +
class CellBalance(symbolic.Residual):
    """The cell balance of the hybrid finite volumes for given facet values.

    Args:
        name: Name of the model.
        field: The cell unknowns, piecewise constant.
        facet_values: The facet values, of the Crouzeix-Raviart element.
        diffusivity: The diffusivity, constant in each cell.
        source: The source.
        stabilization: The stabilization.
    """

    def __init__(self, name, field, facet_values, diffusivity, source, stabilization):
        super().__init__(name)
        self._field = field
        self._facet_values = facet_values
        self._diffusivity = diffusivity
        self._source = source
        self._stabilization = stabilization

    def residual(self):
        u, lam, domain = self._field, self._facet_values, self._field.domain
        x = ufl.SpatialCoordinate(domain)
        delta = models.centroid_to_facet_distance(domain)
        weight = self._stabilization * self._diffusivity / delta
        at_centroid = lam + ufl.dot(ufl.grad(lam), domain.centroids - x)
        term = weight * (u - at_centroid) * u.v
        facets = (term("+") + term("-")) * domain.dS() + term * domain.ds()
        return facets - self._source * u.v * domain.dx()


# -

# ### With $\alpha_K^*$, the cell unknowns are those of the Raviart-Thomas method
#
# The mixed method of the lowest-order Raviart-Thomas element has a flux
# $\boldsymbol\sigma$, a constant cell value $\bar{u}_K$ in each cell, and
# the facet unknowns as multipliers. Its flux is, in each cell:
#
# $$
# \begin{aligned}
#   \boldsymbol\sigma &= -\kappa_K \nabla \lambda_K
#     + \frac{f_K}{d} (\mathbf{x} - \mathbf{c}_K).
# \end{aligned}
# $$ (volumes-hybrid-mixed-flux)
#
# On a facet $F$ of $K$, $(\mathbf{x} - \mathbf{c}_K) \cdot \mathbf{n}_{KF}
# = \delta_K$ and $|F|\, \delta_K = d\, |K| / (d + 1)$. The flux of
# $\boldsymbol\sigma$ through $F$ is thus
# $-\kappa_K |F| \nabla \lambda_K \cdot \mathbf{n}_{KF} + |K|\, f_K / (d + 1)$,
# the flux {eq}`volumes-hybrid-scheme-flux` of the hybrid scheme, for any
# $\alpha$. The cell values of the mixed method are, with the second moment
# $M_K$ of $K$ about its centroid:
#
# $$
# \begin{aligned}
#   \bar{u}_K &= \lambda_K(\mathbf{c}_K) + \frac{f_K M_K}{d^2 \kappa_K |K|}, \\
#   M_K &:= \int_K |\mathbf{x} - \mathbf{c}_K|^2 \,\mathrm{d}x.
# \end{aligned}
# $$ (volumes-mixed-cell)
#
# They equal the cell unknowns {eq}`volumes-hybrid-cell-value` where
# $W_K = d^2 \kappa_K |K|^2 / M_K$. By the definition of $W_K$ in
# {eq}`volumes-hybrid-full-flux`, that is for the stabilization:
#
# $$
# \begin{aligned}
#   \alpha_K^* &= \frac{d^2 |K|^2}{M_K}
#     \left( \sum_{F \subset \partial K} \frac{|F|}{\delta_K} \right)^{-1}.
# \end{aligned}
# $$ (volumes-hybrid-mixed)
#
# Other values of $\alpha$ move only the cell unknowns away from those of
# the mixed method. A reaction or a storage of the cell unknowns only
# replaces $f_K$ by $f_K$ minus their terms, so the identities hold with them
# too. Arnold and Brezzi {footcite}`ArnoldBrezzi1985` and Marini
# {footcite}`Marini1985` relate the mixed method to the Crouzeix-Raviart
# element in this way, and Droniou {footcite}`Droniou2014` reviews the
# family of hybrid schemes, in Section 4.
#
# ````{admonition} Derivation: the flux and the cell values of the mixed method
# :class: dropdown
#
# A Raviart-Thomas field of lowest order on $K$ is
# $\boldsymbol\sigma = \mathbf{a} + b\, (\mathbf{x} - \mathbf{c}_K)$. The
# hybrid form of the mixed method has a cell value $\bar{u}_K$, a multiplier
# $\lambda_F$ on each facet, and three equations: the flux law tested with
# each $\boldsymbol\tau$ of $K$, the balance of $K$, and the continuity of
# the normal flux across each facet:
#
# $$
# \begin{aligned}
#   \int_K \kappa^{-1} \boldsymbol\sigma \cdot \boldsymbol\tau \,\mathrm{d}x
#     - \bar{u}_K \int_K \nabla \cdot \boldsymbol\tau \,\mathrm{d}x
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
# $\boldsymbol\tau = \mathbf{x} - \mathbf{c}_K$, the normal component on each
# facet is $\delta_K$, and $\int_K \nabla \cdot \boldsymbol\tau = d\, |K|$.
# The mean of the $\lambda_F$ is $\lambda_K(\mathbf{c}_K)$, by
# {eq}`volumes-hybrid-centroid-facets`, so this test gives $\bar{u}_K$ of
# {eq}`volumes-mixed-cell`. The continuity of the normal flux, summed with the
# weights $v_F$, is {eq}`volumes-hybrid-crouzeix-raviart-method` again, so
# the multipliers are the facet unknowns of the hybrid scheme.
# ````
#
# ## The test problem
#
# On the unit square, the diffusivity takes one value on the left half and a
# smaller one on the right half, as in
# {doc}`../high_peclet/04_hybrid_finite_volumes`. The source is constant in
# each cell, so that the Crouzeix-Raviart method holds exactly, and the
# boundary value is zero. The mesh has crossed diagonals:

# +
domain = symbolic.Domain("square", "triangle")
x = ufl.SpatialCoordinate(domain)
kappa = symbolic.KnownCoefficient("kappa", domain, ("DG", 0))
f = symbolic.KnownCoefficient("f", domain, ("DG", 0))
g = 0.0
known = {
    kappa: ufl.conditional(ufl.lt(x[0], 0.5), 0.1, 0.01),
    f: 1 + ufl.sin(np.pi * x[0]) * ufl.cos(np.pi * x[1]),
}
mesh = dolfinx.mesh.create_unit_square(
    MPI.COMM_WORLD, 16, 16, diagonal=dolfinx.mesh.DiagonalType.crossed
)
marked = discrete.MeshData.from_locators(
    mesh, {1: {"Boundary": lambda y: np.full(y.shape[1], True)}}, boundary=True
)


def solve(model, bcs, given=None):
    """Solve a model on the mesh and return its unknowns by name.

    Args:
        model: The model.
        bcs: Its boundary conditions.
        given: Values of further known coefficients, by coefficient.

    Returns:
        The solution, a function per unknown, by the name of the unknown.
    """
    maps = discrete.DomainMaps({domain: marked})
    disc = discrete.discretize([model, *bcs], maps)
    disc.set({c: value for c, value in known.items() if c in disc})
    disc.set(given or {})
    solution = solvers.Solver(disc[model], bcs).solve()
    return {function.name: function for function in solution}


# -

# (volumes-hybrid-same-solution)=
# ## The three forms give the same solution
#
# We solve the hybrid finite volumes, the hybridized form and the
# Crouzeix-Raviart method, the last with the cell values recovered from
# $\lambda$ by the cell balance. The Crouzeix-Raviart method has no
# stabilization, so we solve it once. The other two take two values of
# $\alpha$. For each value, we print the relative $L^2$ difference of the
# cell unknowns $u_K$ and of the facet unknowns $\lambda$ of each form to
# those of the hybrid finite volumes:


# +
def relative(a, b):
    """Return the norm of the difference of two functions relative to b.

    Args:
        a: The first function.
        b: The second function.

    Returns:
        The relative norm of the difference.
    """
    return norm(a - b) / norm(b)


u = symbolic.Field("u", domain, ("DG", 0))
facet_values = symbolic.Field("u_F", domain, ("CR", 1))
flux = symbolic.Field("sigma", domain, ("DG", 0, (2,)))
lam_given = symbolic.KnownCoefficient("lam", domain, ("CR", 1))

# The Crouzeix-Raviart method, without a stabilization
model, bc = create_crouzeix_raviart_residual(facet_values, kappa, f, g)
crouzeix_raviart = solve(model, [bc])

cells = {}
for alpha in (1.0, 10.0):
    # The hybrid finite volumes, without the flux
    model, bc = create_hybrid_residual(u, facet_values, kappa, f, g, alpha)
    hybrid = solve(model, [bc])

    # The hybridized form, with the flux as a third unknown
    model, bc = create_flux_residual(u, facet_values, flux, kappa, f, g, alpha)
    hybridized = solve(model, [bc])

    # The cell values from the cell balance, with the Crouzeix-Raviart lambda
    balance = CellBalance("cell_balance", u, lam_given, kappa, f, alpha)
    recovered = solve(balance, [], {lam_given: crouzeix_raviart["u_F"]})

    # The relative differences to the hybrid finite volumes
    differences = {
        ("hybridized", "u_K"): relative(hybridized["u"], hybrid["u"]),
        ("hybridized", "lambda"): relative(hybridized["u_F"], hybrid["u_F"]),
        ("Crouzeix-Raviart", "u_K"): relative(recovered["u"], hybrid["u"]),
        ("Crouzeix-Raviart", "lambda"): relative(
            crouzeix_raviart["u_F"], hybrid["u_F"]
        ),
    }
    assert max(differences.values()) < 1e-10
    cells[alpha] = hybrid["u"]

    if MPI.COMM_WORLD.rank == 0:
        print(f"alpha = {alpha}, relative L2 difference to the hybrid finite volumes:")
        for (form, unknown), value in differences.items():
            print(f"  {form}, {unknown}: {value:.1e}")
# -

# The three forms agree for each $\alpha$. The value of $\alpha$ moves the
# cell unknowns, but not the facet unknowns:

# +
assert relative(cells[1.0], cells[10.0]) > 1e-6
# -

# In conclusion, the hybrid finite volumes are a hybridized discontinuous
# Galerkin method with fields constant in each cell, whose numerical flux
# compares the cell unknown with the facet unknowns at the centroid.
# Eliminating the flux gives back the scheme as the stationary point of an
# energy, which sumfem assembles with fewer unknowns. In pure diffusion,
# eliminating the cell unknowns gives the Crouzeix-Raviart method for any
# $\alpha$, and one value of $\alpha$ gives the cell values of the
# Raviart-Thomas mixed method.

# ## References
#
# ```{footbibliography}
# ```
