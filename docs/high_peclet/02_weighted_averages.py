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

# # Discontinuous Galerkin with weighted averages
#
# We solve the advection-diffusion-reaction problem {eq}`galerkin-problem` of
# {doc}`01_continuous_galerkin`, under the assumptions
# {eq}`galerkin-assumptions`, with a discontinuous Galerkin method. Its
# weighted averages take the diffusivity of each side across a jump, and its
# upwinding carries the flow across the facets.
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

# ## Integrating cell by cell gives terms on the facets
#
# A mesh $\mathcal{K}$ subdivides $\Omega$ into cells $K$, and fits the
# partition, so that $\kappa$ is constant in each cell. Its facets are the
# interior facets $\mathcal{F}_I$, each shared by two cells,
# $F = \partial K^+ \cap \partial K^-$, and the boundary facets
# $\mathcal{F}_B$. The unknown and the test functions are polynomials of
# degree $k$ in each cell, discontinuous across the facets:
#
# $$
# \begin{aligned}
#   V_h &= \left\{ w \in L^2(\Omega) :
#     w|_K \in \mathbb{P}_k(K) \text{ for all } K \in \mathcal{K} \right\}.
# \end{aligned}
# $$ (weighted-space)
#
# We take $k \geq 1$. Of degree zero, the method is a finite volume scheme,
# which {doc}`03_two_point_fluxes` derives.
#
# The diffusion term of {eq}`galerkin-problem`,
# $-\nabla \cdot (\kappa \nabla u)$, is minus the divergence of a flux that
# is a function of the field and its gradient, the viscous flux of Houston
# and Sime {footcite}`HoustonSime2018`:
#
# $$
# \begin{aligned}
#   \mathbf{F}(u, \nabla u) &= \kappa \nabla u.
# \end{aligned}
# $$ (weighted-viscous-flux)
#
# We multiply a solution $u$ of {eq}`galerkin-problem` that is smooth in
# each part $\Omega_i$ by a test function $w \in V_h$, and integrate over
# each cell. Integrating the diffusion by parts, with the normal
# $\mathbf{n}_K$ out of $K$, leaves the normal flux
# $\mathbf{F} \cdot \mathbf{n}_K\, w$ on the boundary of each cell, where we
# write $\mathbf{F}$ for $\mathbf{F}(u, \nabla u)$. The flow stays in strong
# form:
#
# $$
# \begin{aligned}
#   a_\mathcal{K}(u, w) - \sum_{K \in \mathcal{K}} \int_{\partial K}
#     \mathbf{F} \cdot \mathbf{n}_K\, w \,\mathrm{d}s &= 0
#     \text{ for all } w \in V_h, \\
#   a_\mathcal{K}(u, w) &= \sum_{K \in \mathcal{K}} \int_K
#     \mathbf{F} \cdot \nabla w
#     + \left( \boldsymbol{\beta} \cdot \nabla u + \mu u - f \right) w
#     \,\mathrm{d}x.
# \end{aligned}
# $$ (weighted-by-parts)
#
# As in {doc}`01_continuous_galerkin`, the sum of the
# {py:class}`Diffusion <sumfem.models.Diffusion>`,
# {py:class}`ConvectiveAdvection <sumfem.models.ConvectiveAdvection>`,
# {py:class}`Reaction <sumfem.models.Reaction>` and
# {py:class}`Source <sumfem.models.Source>` models gives $a_\mathcal{K}$:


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

# On an interior facet $F$, a function $q$ takes the values $q^\pm$ of the two
# cells $K^\pm$, such as the diffusivities $\kappa^\pm$, `kappa("+")` and
# `kappa("-")` in UFL. We take the normal $\mathbf{n}$ out of $K^+$, so that
# $\mathbf{n}_{K^\pm} = \pm \mathbf{n}$ on $F$, and the jump
# $[\![q]\!] = q^+ - q^-$. Each interior facet lies on the boundary of both
# its cells, and each boundary facet, with the outward normal $\mathbf{n}$,
# on that of one. The integrals over the boundaries of the cells are thus
# integrals over the facets:
#
# $$
# \begin{aligned}
#   \sum_{K \in \mathcal{K}} \int_{\partial K}
#     \mathbf{F} \cdot \mathbf{n}_K\, w \,\mathrm{d}s
#   &= \sum_{F \in \mathcal{F}_I} \int_F
#     [\![\mathbf{F}\, w]\!] \cdot \mathbf{n} \,\mathrm{d}s
#     + \sum_{F \in \mathcal{F}_B} \int_F
#     \mathbf{F} \cdot \mathbf{n}\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (weighted-facets)
#
# ### Weighted averages impose continuity and flux conservation weakly
#
# The space {eq}`weighted-space` is broken: its functions may jump across the
# interior facets. A continuous space would need no terms there. For
# continuous test functions, the interior terms of {eq}`weighted-facets`
# reduce to $[\![\mathbf{F}]\!] \cdot \mathbf{n}\, w$, which vanishes
# for the solution. We choose the broken space because it lets us upwind the
# flow across the facets, see {ref}`weighted-section-upwinding`.
#
# Unlike the functions of the broken space, the exact solution is continuous
# and its flux is conserved on the interior facets, $[\![u]\!] = 0$ and
# $[\![\mathbf{F}]\!] \cdot \mathbf{n} = 0$.
# We enforce both conditions weakly, with the symmetric weighted interior
# penalty (SWIP) method {footcite}`burman2006dd,Ern2009,DiPietro2012`
# (Section 4.5.2.3 of the book).
#
# The method averages quantities over the two sides of a facet, as in Section
# 4.5.2.2 of the book. With weights $\omega^\pm$ of the two sides that
# sum to one, the weighted average of a quantity on a facet is
#
# $$
# \begin{aligned}
#   \omega^+ + \omega^- &= 1, \\
#   \{\mathbf{q}\}_\omega &= \omega^+ \mathbf{q}^+ + \omega^- \mathbf{q}^-.
# \end{aligned}
# $$ (weighted-average)
#
# In particular, the method weights each side with the diffusivity of the
# other side, so that the average leans to the side of the smaller
# diffusivity:
#
# $$
# \begin{aligned}
#   \omega^\pm &= \frac{\kappa^\mp}{\kappa^+ + \kappa^-}.
# \end{aligned}
# $$ (weighted-weights)
#
# The method also adds a symmetric term, the averaged flux with the roles of
# $u$ and $w$ swapped. For $\kappa \nabla u$, the swap gives the flux of the
# test function, $\kappa \nabla w$. For a general flux, which may depend on
# $u$ or be nonlinear in $\nabla u$, the swap alone does not define the term.
# The term instead takes the homogeneity tensor of Houston and Sime
# {footcite}`HoustonSime2018`, the derivative of the flux by the gradient:
#
# $$
# \begin{aligned}
#   \mathbb{G}(v, \nabla u) &:= \frac{\partial \mathbf{F}(v, \mathbf{X})}
#     {\partial \mathbf{X}} \bigg|_{\mathbf{X} = \nabla u}.
# \end{aligned}
# $$ (weighted-homogeneity-tensor)
#
# Here $v$ is the first argument of the flux. The symmetric term tests the
# jumps of $u$ with the transposed tensor applied to the gradient of $w$:
#
# $$
# \begin{aligned}
#   \mathcal{G}(v) &:= \mathbb{G}(v, \nabla u)^\top \nabla w.
# \end{aligned}
# $$ (weighted-test-flux)
#
# For a flux linear in the gradient, $\mathbf{F}(v, \mathbf{X}) =
# \mathbb{G}(v) \mathbf{X}$, with a symmetric tensor, $\mathbb{G}^\top =
# \mathbb{G}$, $\mathcal{G}$ is the flux at the gradient of the test function:
#
# $$
# \begin{aligned}
#   \mathcal{G}(v) &= \mathbb{G}(v) \nabla w = \mathbf{F}(v, \nabla w).
# \end{aligned}
# $$ (weighted-test-flux-symmetric)
#
# The flux {eq}`weighted-viscous-flux` is such a flux, with
# $\mathbb{G} = \kappa \mathbf{I}$, so $\mathcal{G}(v) = \kappa \nabla w$.
#
# The method replaces the interior terms of {eq}`weighted-facets` by three
# terms, with the penalty constant $\alpha$, half the harmonic mean $\gamma$
# of the diffusivities and the size $h_F$ of the cells normal to the facet:
#
# $$
# \begin{aligned}
#   \gamma &= \frac{\kappa^+ \kappa^-}{\kappa^+ + \kappa^-}, \\
#   h_F &= \frac{|K^+| + |K^-|}{2 |F|}, \\
#   a_I(u, w) &= \sum_{F \in \mathcal{F}_I} \int_F
#     \frac{\alpha \gamma}{h_F}\, [\![u]\!]\, [\![w]\!]
#     - \{\mathbf{F}(u, \nabla u)\}_\omega \cdot \mathbf{n}\, [\![w]\!]
#     - \{\mathcal{G}(u)\}_\omega \cdot \mathbf{n}\, [\![u]\!] \,\mathrm{d}s.
# \end{aligned}
# $$ (weighted-diffusion)
#
# ````{admonition} Derivation: only the weighted average of the flux remains
# :class: dropdown
#
# Because the weights sum to one, the term of {eq}`weighted-facets` on each
# interior facet $F$ splits into a weighted average and a jump of the flux:
#
# $$
# \begin{aligned}
#   \int_F [\![\mathbf{F}\, w]\!] \cdot \mathbf{n} \,\mathrm{d}s
#   &= \int_F \{\mathbf{F}\}_\omega \cdot \mathbf{n}\, [\![w]\!]
#     \,\mathrm{d}s \\
#   &\quad + \int_F [\![\mathbf{F}]\!] \cdot \mathbf{n}\,
#     \{w\}_{1 - \omega} \,\mathrm{d}s.
# \end{aligned}
# $$ (weighted-flux-split)
#
# The second average has the weights swapped,
# $\{w\}_{1 - \omega} = \omega^- w^+ + \omega^+ w^-$. With equal weights, the
# split is the familiar $[\![a b]\!] = \{a\} [\![b]\!] + [\![a]\!] \{b\}$.
# Flux conservation removes the second integral. With the minus sign of
# {eq}`weighted-by-parts`, the first integral is the consistency term of
# {eq}`weighted-diffusion`.
# ````
#
# The penalty and the symmetric term are zero for the solution, since
# $[\![u]\!] = 0$. Any multiple of the symmetric term therefore keeps the
# method consistent. With the sign of the term flipped, the method is the
# nonsymmetric interior penalty method, and without the term, the incomplete
# one. Arnold, Brezzi, Cockburn and Marini {footcite}`Arnold2002` analyse
# these choices in one framework.
#
# The symmetric choice makes the diffusion terms symmetric in $u$ and $w$,
# as the diffusion of $a_\mathcal{K}$ in {eq}`weighted-by-parts` is. The
# advection keeps the whole system nonsymmetric. The gain of the symmetric
# term is adjoint consistency, which gives the optimal order of convergence
# in the $L^2$ norm. The term does not help stability. The penalty must
# outweigh it, so the method is stable only for a large enough $\alpha$.
#
# sumfem implements {eq}`weighted-diffusion` as one model,
# {py:class}`WeightedInteriorPenalty <sumfem.models.WeightedInteriorPenalty>`,
# which the problem below creates from the diffusivity and the penalty
# constant. It sums three models, one per term of {eq}`weighted-diffusion`,
# so that other methods can reuse each term on its own:
# {py:class}`InteriorPenalty <sumfem.models.InteriorPenalty>`,
# {py:class}`InteriorConsistency <sumfem.models.InteriorConsistency>` and
# {py:class}`InteriorSymmetry <sumfem.models.InteriorSymmetry>`. The models
# build on three helpers.
#
# {py:func}`restricted <sumfem.models.restricted>` gives the value $q^\pm$ of
# an expression on one side of a facet. A constant stays as it is, since UFL
# restricts only expressions of the mesh:
#
# ```{literalinclude} ../../src/sumfem/models/operators.py
# :language: python
# :pyobject: restricted
# :start-at: if ufl.domain
# :prepend: "def restricted(expr, side):"
# ```
#
# {py:func}`weighted_average <sumfem.models.weighted_average>` computes the
# average {eq}`weighted-average` from the weight $\omega = \omega^+$ of the
# `"+"` side, so that the weight of the `"-"` side is $1 - \omega$:
#
# ```{literalinclude} ../../src/sumfem/models/operators.py
# :language: python
# :pyobject: weighted_average
# :start-at: omega = as_expr
# :prepend: "def weighted_average(quantity, weight=0.5):"
# ```
#
# {py:func}`diffusivity_weight <sumfem.models.diffusivity_weight>` computes
# the weight $\omega^+$ of {eq}`weighted-weights`:
#
# ```{literalinclude} ../../src/sumfem/models/operators.py
# :language: python
# :pyobject: diffusivity_weight
# :start-at: kappa = as_expr
# :prepend: "def diffusivity_weight(diffusivity):"
# ```
#
# {py:class}`WeightedInteriorPenalty <sumfem.models.WeightedInteriorPenalty>`
# computes the weight $\omega^+$ and the coefficient
# $\gamma = \kappa^+ \omega^+$, and passes them to the three models. Each of
# them is a {py:class}`Residual <sumfem.symbolic.Residual>` as in
# {doc}`../getting_started/02_components`. The penalty takes the coefficient,
# and the other two terms take the viscous flux {eq}`weighted-viscous-flux`
# and the weight:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: WeightedInteriorPenalty
# :start-at: def __init__
# :prepend: class WeightedInteriorPenalty(ResidualSum):
# ```
#
# Expand a model to see its code.
#
# ````{admonition} InteriorPenalty: the penalty of the jumps
# :class: dropdown
#
# {py:class}`InteriorPenalty <sumfem.models.InteriorPenalty>` builds the
# penalty of {eq}`weighted-diffusion`, with the coefficient $\gamma$:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: InteriorPenalty.residual
# :start-at: u, w, domain
# :prepend: "class InteriorPenalty(Residual):\n    def residual(self):"
# ```
# ````
#
# ````{admonition} InteriorConsistency: the averaged flux against the jumps
# :class: dropdown
#
# The consistency term of {eq}`weighted-diffusion` is the averaged flux of
# the field against the jumps of its test function:
#
# $$
# \begin{aligned}
#   c_I(u, w) &= -\sum_{F \in \mathcal{F}_I} \int_F
#     \{\mathbf{F}(u, \nabla u)\}_\omega \cdot \mathbf{n}\, [\![w]\!]
#     \,\mathrm{d}s.
# \end{aligned}
# $$ (weighted-consistency)
#
# {py:class}`InteriorConsistency <sumfem.models.InteriorConsistency>` builds
# it with the average {eq}`weighted-average` of
# {py:func}`weighted_average <sumfem.models.weighted_average>`. The jump
# times the normal, $[\![w]\!]\, \mathbf{n}$, makes the product the same
# for a scalar field and a vector field:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: InteriorConsistency.residual
# :start-at: u, w, domain
# :prepend: "class InteriorConsistency(Residual):\n    def residual(self):"
# ```
# ````
#
# ````{admonition} InteriorSymmetry: the jumps of the field against $\mathcal{G}(u)$
# :class: dropdown
#
# The symmetric term of {eq}`weighted-diffusion` tests the jumps of the field
# with the average of {eq}`weighted-test-flux`:
#
# $$
# \begin{aligned}
#   s_I(u, w) &= -\sum_{F \in \mathcal{F}_I} \int_F
#     \{\mathcal{G}(u)\}_\omega \cdot \mathbf{n}\, [\![u]\!] \,\mathrm{d}s.
# \end{aligned}
# $$ (weighted-symmetry)
#
# For a symmetric flux {eq}`weighted-test-flux-symmetric` whose tensor does
# not depend on $u$, e.g. $\kappa \nabla u$ or the viscous stress of a flow,
# $\mathcal{G}(u) = \mathbf{F}(w, \nabla w)$. The symmetric term is then the
# consistency term {eq}`weighted-consistency` with $u$ and $w$ swapped,
# $s_I(u, w) = c_I(w, u)$.
#
# {py:class}`InteriorSymmetry <sumfem.models.InteriorSymmetry>` computes
# $\mathcal{G}$ {eq}`weighted-test-flux` with
# {py:func}`adjoint_flux <sumfem.models.adjoint_flux>`, named after the
# adjoint $-\nabla \cdot (\mathbb{G}^\top \nabla w)$ of the linearized
# diffusion, at the gradient of a quantity $q$, here $u$. The function never
# forms the tensor: it differentiates the flux tested with $\nabla w$ by the
# gradient.
#
# ```{literalinclude} ../../src/sumfem/models/operators.py
# :language: python
# :pyobject: adjoint_flux
# :start-at: first = quantity
# :prepend: "def adjoint_flux(flux, quantity, test, value=None):"
# ```
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: InteriorSymmetry.residual
# :start-at: q, w, domain
# :prepend: "class InteriorSymmetry(InteriorConsistency):\n    def residual(self):"
# ```
# ````

# Where $\kappa^+ = \kappa^-$, $a_I$ is the symmetric interior penalty
# method. Where $\kappa$ jumps, $a_I$ takes the diffusivity of each side. As
# is common for DG methods, the terms do not depend on the orientation of the
# facet normal.
#
# ### Nitsche's method imposes the boundary value on the diffusion
#
# On the boundary, the solution takes the boundary value, $u = g$, so terms
# with a factor $u - g$ leave it a solution. Nitsche's method
# {footcite}`Nitsche1971` keeps the boundary terms of {eq}`weighted-facets`,
# and adds the symmetric term and a penalty. As in Houston and Sime
# {footcite}`HoustonSime2018`, the symmetric term takes the flux
# {eq}`weighted-test-flux` at the boundary value, $\mathcal{G}(g)$. For the
# flux {eq}`weighted-viscous-flux`, this changes nothing. On a boundary
# facet, the size $h_F$ is that of its cell $K$:
#
# $$
# \begin{aligned}
#   h_F &= \frac{|K|}{|F|}, \\
#   a_B(u, w) &= \sum_{F \in \mathcal{F}_B} \int_F
#     \frac{\alpha \kappa}{h_F}\, (u - g)\, w
#     - \mathbf{F}(u, \nabla u) \cdot \mathbf{n}\, w
#     - (u - g)\, \mathcal{G}(g) \cdot \mathbf{n} \,\mathrm{d}s.
# \end{aligned}
# $$ (weighted-nitsche)
#
# sumfem provides the condition as one model,
# {py:class}`NitscheDirichlet <sumfem.models.NitscheDirichlet>`, which the
# problem below creates. As in the interior, it sums three models, one per
# term of {eq}`weighted-nitsche`. All three take the markers of the
# boundary. The penalty takes the diffusivity, and the other two take the
# viscous flux {eq}`weighted-viscous-flux`. The penalty and the symmetric term
# also take the boundary value:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: NitscheDirichlet
# :start-at: def __init__
# :prepend: class NitscheDirichlet(ResidualSum):
# ```
#
# Expand a model to see its code.
#
# ````{admonition} NitschePenalty: the penalty of the difference from the boundary value
# :class: dropdown
#
# {py:class}`NitschePenalty <sumfem.models.NitschePenalty>` builds the
# penalty of {eq}`weighted-nitsche`, with the size $h_F$ of the cell:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: NitschePenalty.residual
# :start-at: u, w, domain
# :prepend: "class NitschePenalty(Residual):\n    def residual(self):"
# ```
# ````
#
# ````{admonition} NitscheConsistency: the normal flux against the test function
# :class: dropdown
#
# The consistency term of {eq}`weighted-nitsche` is the normal flux of the
# field against its test function:
#
# $$
# \begin{aligned}
#   c_B(u, w) &= -\sum_{F \in \mathcal{F}_B} \int_F
#     \mathbf{F}(u, \nabla u) \cdot \mathbf{n}\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (weighted-nitsche-consistency)
#
# {py:class}`NitscheConsistency <sumfem.models.NitscheConsistency>` builds
# it:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: NitscheConsistency.residual
# :start-at: u, w, domain
# :prepend: "class NitscheConsistency(Residual):\n    def residual(self):"
# ```
# ````
#
# ````{admonition} NitscheSymmetry: the difference from $g$ against $\mathcal{G}(g)$
# :class: dropdown
#
# As in the interior, the symmetric term of {eq}`weighted-nitsche` tests the
# difference $u - g$ with {eq}`weighted-test-flux`, here at the boundary
# value:
#
# $$
# \begin{aligned}
#   s_B(u, w) &= -\sum_{F \in \mathcal{F}_B} \int_F
#     (u - g)\, \mathcal{G}(g) \cdot \mathbf{n} \,\mathrm{d}s.
# \end{aligned}
# $$ (weighted-nitsche-symmetry)
#
# For a symmetric flux {eq}`weighted-test-flux-symmetric` whose tensor does
# not depend on $u$, the symmetric term is the consistency term
# {eq}`weighted-nitsche-consistency` with $u - g$ and $w$ swapped,
# $s_B(u, w) = c_B(w, u - g)$.
# {py:class}`NitscheSymmetry <sumfem.models.NitscheSymmetry>` passes the
# boundary value to {py:func}`adjoint_flux <sumfem.models.adjoint_flux>`:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: NitscheSymmetry.residual
# :start-at: q, g = self._quantity
# :prepend: "class NitscheSymmetry(NitscheConsistency):\n    def residual(self):"
# ```
# ````

# (weighted-section-upwinding)=
# ### Upwinding carries the flow across the facets
#
# The cell terms of the flow couple no cells, so the flow needs terms on the
# facets that carry $u$ across them. A centered term alone is not stable when
# the flow dominates the diffusion, as it controls no jumps. As in Section 2.3
# of Di Pietro and Ern {footcite}`DiPietro2012`, the method therefore adds a
# centered term and a least-squares penalty of the jumps, weighted by the
# flow through the facet. Both terms are zero for the continuous solution.
# They use the averages $\{w\} = \frac{1}{2} (w^+ + w^-)$ and
# $\{\boldsymbol{\beta}\}$, which is the flow itself where it is continuous:
#
# $$
# \begin{aligned}
#   b_I(u, w) &= \sum_{F \in \mathcal{F}_I} \int_F
#     \frac{|\{\boldsymbol{\beta}\} \cdot \mathbf{n}|}{2}\,
#     [\![u]\!]\, [\![w]\!]
#     - \{\boldsymbol{\beta}\} \cdot \mathbf{n}\, [\![u]\!]\, \{w\}
#     \,\mathrm{d}s.
# \end{aligned}
# $$ (weighted-flow)
#
# In terms of fluxes, the two terms are upwinding. For degree zero, they make
# the method for the flow the upwind finite volume scheme of Section 9.2 of
# {footcite}`EYMARD2000713`, which also takes the boundary value where the
# flow enters, as the inflow term below does. The upwinding is a weighted
# average {eq}`weighted-average` whose weight follows the flow. With the
# normal velocity $\beta_n = \{\boldsymbol{\beta}\} \cdot \mathbf{n}$, the
# weight of the `"+"` side is one where the flow leaves that side, which is
# then upstream, and zero where the flow enters it:
#
# $$
# \begin{aligned}
#   \omega_\uparrow &= \frac{1 + \operatorname{sign} \beta_n}{2}, \\
#   b_I(u, w) &= -\sum_{F \in \mathcal{F}_I} \int_F \beta_n\, [\![u]\!]\,
#     \{w\}_{1 - \omega_\uparrow} \,\mathrm{d}s.
# \end{aligned}
# $$ (upwind-average)
#
# The two terms of {eq}`weighted-flow` are thus the jumps of $u$ against the
# downstream value of $w$.
# {py:func}`upwind_weight <sumfem.models.upwind_weight>` computes the weight:
#
# ```{literalinclude} ../../src/sumfem/models/operators.py
# :language: python
# :pyobject: upwind_weight
# :start-at: return (1 + ufl.sign
# :prepend: "def upwind_weight(normal_velocity):"
# ```
#
# sumfem provides the upwinding as one model,
# {py:class}`InteriorUpwinding <sumfem.models.InteriorUpwinding>`, which the
# problem below creates from the velocity. Its residual holds the terms:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: InteriorUpwinding.residual
# :start-at: u, w, domain
# :prepend: "class InteriorUpwinding(Residual):\n    def residual(self):"
# ```

# Like $a_I$, $b_I$ does not depend on the orientation of the facet normal.
#
# ### The inflow imposes the boundary value on the flow
#
# The flow takes the boundary value where it enters, where
# $\boldsymbol{\beta} \cdot \mathbf{n} < 0$, by the upwinding of
# {eq}`weighted-flow` with the boundary value as the value outside the domain
# (Section 2.3 of Di Pietro and Ern {footcite}`DiPietro2012`):
#
# $$
# \begin{aligned}
#   b_B(u, w) &= \sum_{F \in \mathcal{F}_B} \int_F
#     \frac{|\boldsymbol{\beta} \cdot \mathbf{n}|
#     - \boldsymbol{\beta} \cdot \mathbf{n}}{2}\, (u - g)\, w
#     \,\mathrm{d}s.
# \end{aligned}
# $$ (weighted-inflow)
#
# With the outward normal, the upwind weight $\omega_\uparrow$ of the inside
# is zero where the flow enters, so the factor of $u - g$ in
# {eq}`weighted-inflow` is
# $-\boldsymbol{\beta} \cdot \mathbf{n}\, (1 - \omega_\uparrow)$.
# sumfem provides the term as one model,
# {py:class}`InflowBoundary <sumfem.models.InflowBoundary>`, which the problem
# below creates. The model is a
# {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>`, whose residual is
# $-\int_{\Gamma} q\, w \,\mathrm{d}s$, with the inflow
# $q = \boldsymbol{\beta} \cdot \mathbf{n}\, (1 - \omega_\uparrow)\,
# (u - g)$:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: InflowBoundary
# :start-at: def __init__
# :prepend: class InflowBoundary(BoundaryFlux):
# ```

# With the upwinding and the inflow term, and $\mu_0 > 0$ in
# {eq}`galerkin-assumptions`, the flow and the reaction control $u$ and its
# jumps, by the discrete coercivity of Section 2.3.2 of Di Pietro and Ern
# {footcite}`DiPietro2012`.
#
# ### The weighted-average method sums the cell and facet terms
#
# The variational formulation sums $a_\mathcal{K}$ of
# {eq}`weighted-by-parts` and the terms of the facets: find $u \in V_h$ such
# that
#
# $$
# \begin{aligned}
#   a_\mathcal{K}(u, w) + a_I(u, w) + a_B(u, w) + b_I(u, w) + b_B(u, w) &= 0
#     \text{ for all } w \in V_h.
# \end{aligned}
# $$ (weighted-formulation)
#
# Its residual is the sum of the model of the equation and the four models of
# the facets:


# +
def create_weighted_average_residual(u, kappa, beta, mu, f, g, penalty):
    """Create the residual of the weighted-average method.

    Args:
        u: The unknown, of a discontinuous element of degree one or higher.
        kappa: The diffusivity, constant in each cell.
        beta: The velocity of the flow.
        mu: The reaction coefficient.
        f: The source.
        g: The boundary value.
        penalty: The penalty constant.

    Returns:
        The sum of the model of the equation and the models of the facets.
    """
    return (
        create_advection_diffusion_reaction(u, kappa, beta, mu, f)
        + models.WeightedInteriorPenalty("interior_diffusion", u, kappa, penalty)
        + models.NitscheDirichlet("boundary_diffusion", u, kappa, g, penalty)
        + models.InteriorUpwinding("interior_flow", u, beta)
        + models.InflowBoundary("inflow", u, beta, g)
    )


# -

# ## The test problem with a boundary layer
#
# We take the test problem of {doc}`01_continuous_galerkin`. On the unit
# square, the flow $\boldsymbol{\beta} = (0, b)$ is constant and slow or
# fast, and the reaction coefficient $\mu$ is positive. The diffusivity is
# $\kappa_L$ on the left half and $\kappa_R$ on the right half. We set the
# data in SI units:

kappa_left, reaction = 0.1, 0.1
kappa_right = 0.1 * kappa_left
speeds = {"slow": 0.1, "fast": 1000.0}

# We make the diffusivity a
# {py:class}`KnownCoefficient <sumfem.symbolic.KnownCoefficient>` of degree
# zero:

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

# We create the meshes of {doc}`01_continuous_galerkin`: unit squares of
# crossed triangles, each refined from the last, with the line between the
# halves on facets:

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
# We solve the method on each mesh as in {doc}`01_continuous_galerkin`. We
# set the diffusivity by interpolating a conditional on the coordinates,
# which gives each cell the value of its half. We measure the error of $u$
# in the $L^2$ norm over the whole square, and over the region upstream of
# the layer, below a horizontal line that lies on facets of every mesh. The
# function prints the errors and their rates, and returns the solution on the
# coarsest mesh for a plot:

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

# ## The weighted averages converge at full order away from an unresolved layer
#
# To see how the mesh Péclet number affects the method, we solve it for
# degrees one and two at both speeds, with a penalty that grows with the
# square of the degree. We print the mesh Péclet numbers
# {eq}`galerkin-peclet`:

# +
errors, coarsest = {}, {}
for case, speed in speeds.items():
    if MPI.COMM_WORLD.rank == 0:
        peclet = [speed / (2 * n * kappa_right) for n in sizes]
        print(f"{case} flow, mesh Peclet numbers {np.round(peclet, 3)}")
    for degree in (1, 2):
        u = symbolic.Field("u", domain, ("DG", degree))
        penalty = 10.0 * degree**2
        model = create_weighted_average_residual(
            u, kappa, flows[case], mu, sources[case], exacts[case], penalty
        )
        key = ("DG", case, degree)
        errors[key], coarsest[key] = compute_errors(
            f"DG{degree}, {case} flow", model, [], speed, meshes
        )
# -

# At the slow flow, both degrees converge at the rate of degree plus one
# across the jump. At the fast flow, no mesh resolves the layer, and the
# error over the whole square hardly changes as the mesh is refined. Upstream
# of the layer, the error decreases at the rate of degree plus one, as the
# flow carries the error of the layer downstream:

# +
for degree in (1, 2):
    slow = errors["DG", "slow", degree][:, 0]
    assert np.log2(slow[:-1] / slow[1:]).min() > degree + 1 - 0.15
    whole, upstream = errors["DG", "fast", degree].T
    assert whole[-1] > whole[0] / 2
    assert np.log2(upstream[:-1] / upstream[1:]).min() > degree + 1 - 0.15
# -

# We plot the solutions on the coarsest mesh at the fast flow along a
# vertical line through the layer, in the right half where the diffusivity is
# smaller, together with the exact solution. We draw the solutions as
# points, so that their jumps between cells show:

# + tags=["hide-input"]
line_x = 0.7
exact_y = np.linspace(0.0, 1.0, 2001)
exact_u = create_exact_solution(
    (np.full_like(exact_y, line_x), exact_y), kappa_right, speeds["fast"], np
)
profiles = {}
for degree in (1, 2):
    points, values = evaluate_over_line(
        coarsest["DG", "fast", degree], [line_x, 0.0], [line_x, 1.0], 401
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
    # Crosses at every sixth point, so the dots underneath show between them
    for degree, marker, every in ((1, "x", 6), (2, ".", 1)):
        ax.plot(
            *profiles[degree],
            marker,
            markersize=4 if marker == "x" else 2,
            markevery=every,
            linestyle="none",
            label=f"DG{degree}",
        )
    ax.set(xlabel="$y$", ylabel=f"$u({line_x}, y)$")
    ax.set_title("Discontinuous Galerkin, fast flow")
    ax.legend()
    plt.show()
# -

# The solutions follow the exact solution up to the layer, and miss only its
# drop to the boundary value within the last cell.
#
# In conclusion, the weighted averages take the diffusivity of each side
# across the jump, and keep the full order of the method there. Where the
# flow dominates and no mesh resolves the layer, the upwinding keeps the
# error in the layer, and upstream of it the method converges at the full
# order. {doc}`05_comparison` compares the method with the others of this
# part.

# ## References
#
# ```{footbibliography}
# ```
