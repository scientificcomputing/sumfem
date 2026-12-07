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

# # Discretizing advection-dominated problems with discontinuous coefficients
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
# $$ (weighted-problem)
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
# $$ (weighted-assumptions)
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

# ## The variational formulation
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
# A solution $u$ of {eq}`weighted-problem` that is smooth in each part
# $\Omega_i$ is multiplied by a test function $w \in V_h$ and integrated over
# each cell, where the diffusion is integrated by parts, with the normal
# $\mathbf{n}_K$ out of $K$, and the flow stays in strong form:
#
# $$
# \begin{aligned}
#   a_\mathcal{K}(u, w) - \sum_{K \in \mathcal{K}} \int_{\partial K}
#     \kappa \nabla u \cdot \mathbf{n}_K\, w \,\mathrm{d}s &= 0
#     \text{ for all } w \in V_h, \\
#   a_\mathcal{K}(u, w) &= \sum_{K \in \mathcal{K}} \int_K
#     \kappa \nabla u \cdot \nabla w
#     + \left( \boldsymbol{\beta} \cdot \nabla u + \mu u - f \right) w
#     \,\mathrm{d}x.
# \end{aligned}
# $$ (weighted-by-parts)
#
# The terms of $a_\mathcal{K}$ are models of sumfem:
# {py:class}`Diffusion <sumfem.models.Diffusion>`, the flow in
# {py:class}`ConvectiveAdvection <sumfem.models.ConvectiveAdvection>`, the
# reaction as the decay of $u$ in a
# {py:class}`Reaction <sumfem.models.Reaction>`, and a
# {py:class}`Source <sumfem.models.Source>`. They integrate over the whole
# domain, cell by cell, and know nothing of the discretization: their sum is
# the model of the equation of {eq}`weighted-problem`, of the unknown and the
# data, so that every problem below creates it alike:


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
# `kappa("-")` in UFL. With the normal $\mathbf{n}$ out of $K^+$, so that
# $\mathbf{n}_{K^\pm} = \pm \mathbf{n}$ on $F$, and the jump
# $[\![q]\!] = q^+ - q^-$, the integrals over the boundaries of the cells are
# integrals over the facets: each interior facet lies on the boundary of both
# its cells, and each boundary facet, with the outward normal $\mathbf{n}$, on
# that of one:
#
# $$
# \begin{aligned}
#   \sum_{K \in \mathcal{K}} \int_{\partial K}
#     \kappa \nabla u \cdot \mathbf{n}_K\, w \,\mathrm{d}s
#   &= \sum_{F \in \mathcal{F}_I} \int_F
#     [\![\kappa \nabla u\, w]\!] \cdot \mathbf{n} \,\mathrm{d}s
#     + \sum_{F \in \mathcal{F}_B} \int_F
#     \kappa \nabla u \cdot \mathbf{n}\, w \,\mathrm{d}s.
# \end{aligned}
# $$ (weighted-facets)
#
# ### Continuity and flux conservation
#
# The space {eq}`weighted-space` is broken: its functions may jump across the
# interior facets. A continuous space would need no terms there. Its test
# functions have no jumps, so the interior terms of {eq}`weighted-facets`
# reduce to the jump of the flux, which vanishes for the solution, see
# {ref}`weighted-continuous-galerkin`. We choose the broken space because it
# lets us upwind the flow across the facets. At fast flow, the upwinding
# makes the method far more accurate than continuous Galerkin, see
# {ref}`weighted-comparison`.
#
# Unlike the functions of the broken space, the exact solution is continuous
# and its flux is conserved on the interior facets, $[\![u]\!] = 0$ and
# $[\![\kappa \nabla u]\!] \cdot \mathbf{n} = 0$.
# We enforce both conditions weakly, with the symmetric weighted interior
# penalty (SWIP) method of Burman and Zunino {footcite}`burman2006dd`, of Ern,
# Stephansen and Zunino {footcite}`Ern2009`, and of Section 4.5.2.3 of Di
# Pietro and Ern {footcite}`DiPietro2012`.
#
# The method averages quantities over the two sides of a facet, as in Section
# 4.5.2.2 of Di Pietro and Ern. With weights $\omega^\pm$ of the two sides that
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
#     - \{\kappa \nabla u\}_\omega \cdot \mathbf{n}\, [\![w]\!]
#     - \{\kappa \nabla w\}_\omega \cdot \mathbf{n}\, [\![u]\!]
#     \,\mathrm{d}s.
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
#   \int_F [\![\kappa \nabla u\, w]\!] \cdot \mathbf{n} \,\mathrm{d}s
#   &= \int_F \{\kappa \nabla u\}_\omega \cdot \mathbf{n}\, [\![w]\!]
#     \,\mathrm{d}s \\
#   &\quad + \int_F [\![\kappa \nabla u]\!] \cdot \mathbf{n}\,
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
# The second term, the consistency term, is all that flux conservation leaves
# of the interior terms of {eq}`weighted-facets`, see the derivation above.
# The penalty and the symmetric term are zero for the solution, since
# $[\![u]\!] = 0$. The symmetric term keeps the diffusion symmetric in $u$ and
# $w$, as it is in $a_\mathcal{K}$ of {eq}`weighted-by-parts`. The penalty
# makes the method stable for a large enough $\alpha$.
#
# sumfem implements {eq}`weighted-diffusion` as one model,
# {py:class}`WeightedInteriorPenalty <sumfem.models.WeightedInteriorPenalty>`,
# which the problem below creates from the diffusivity and the penalty
# constant. The model sums three models, one per term of
# {eq}`weighted-diffusion`, so that other methods can reuse each term on its
# own: {py:class}`InteriorPenalty <sumfem.models.InteriorPenalty>`,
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
# and the other two terms take the diffusivity and the weight:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: WeightedInteriorPenalty
# :start-at: def __init__
# :prepend: class WeightedInteriorPenalty(ResidualSum):
# ```
#
# Each of the three models builds one term of {eq}`weighted-diffusion`.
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
# {py:class}`InteriorConsistency <sumfem.models.InteriorConsistency>` builds
# the averaged flux of one argument against the jumps of another, with the
# average {eq}`weighted-average` of
# {py:func}`weighted_average <sumfem.models.weighted_average>`. Its residual
# passes the field and its test function:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: InteriorConsistency.flux_form
# :start-at: domain = self._field.domain
# :prepend: "class InteriorConsistency(Residual):\n    def flux_form(self, u, w):"
# ```
# ````
#
# ````{admonition} InteriorSymmetry: the consistency form with its arguments swapped
# :class: dropdown
#
# The symmetric term is the same form with the arguments swapped, so
# {py:class}`InteriorSymmetry <sumfem.models.InteriorSymmetry>` passes the
# test function to the flux and a quantity $q$, here $u$, to the jumps:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: InteriorSymmetry.residual
# :start-at: return self.flux_form
# :prepend: "class InteriorSymmetry(InteriorConsistency):\n    def residual(self):"
# ```
# ````

# Where $\kappa^+ = \kappa^-$, $a_I$ is the symmetric interior penalty
# method; where $\kappa$ jumps, it takes the diffusivity of each side. As is
# common for DG methods, the terms do not depend on the orientation of the
# facet normal.
#
# ### The upwinding
#
# The cell terms of the flow couple no cells, so the flow needs terms on the
# facets that carry $u$ across them. A centered term alone is not stable when
# the flow dominates the diffusion, as it controls no jumps. As in Section 2.3
# of Di Pietro and Ern {footcite}`DiPietro2012`, the method therefore adds a
# centered term and penalizes the jumps in a least-squares sense with the flow
# through the facet, both zero for the continuous solution, with the averages
# $\{w\} = \frac{1}{2} (w^+ + w^-)$ and $\{\boldsymbol{\beta}\}$, the flow
# itself where it is continuous:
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
# In terms of fluxes, the two terms are upwinding, and for degree zero they
# make the method for the flow the upwind finite volume scheme of Section 9.2
# of {footcite}`EYMARD2000713`, which also takes the boundary value where the
# flow enters, as the inflow term below does. The upwinding is a weighted
# average {eq}`weighted-average` whose weight follows the flow. With the
# normal velocity $b = \{\boldsymbol{\beta}\} \cdot \mathbf{n}$, the weight
# of the `"+"` side is one where the flow leaves it, which is then upstream,
# and zero where the flow enters it:
#
# $$
# \begin{aligned}
#   \omega_\uparrow &= \frac{1 + \operatorname{sign} b}{2}, \\
#   b_I(u, w) &= -\sum_{F \in \mathcal{F}_I} \int_F b\, [\![u]\!]\,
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

# Neither does $b_I$ depend on the orientation of the facet normal.
#
# ### The boundary
#
# On the boundary, the solution takes the boundary value, $u = g$, so terms
# with a factor $u - g$ leave it a solution. Nitsche's method
# {footcite}`Nitsche1971` keeps the boundary facets of {eq}`weighted-facets`,
# and adds the symmetric term and a penalty, with the size $h_F$ of the cell
# $K$ of the facet:
#
# $$
# \begin{aligned}
#   h_F &= \frac{|K|}{|F|}, \\
#   a_B(u, w) &= \sum_{F \in \mathcal{F}_B} \int_F
#     \frac{\alpha \kappa}{h_F}\, (u - g)\, w
#     - \kappa \nabla u \cdot \mathbf{n}\, w
#     - (u - g)\, \kappa \nabla w \cdot \mathbf{n} \,\mathrm{d}s.
# \end{aligned}
# $$ (weighted-nitsche)
#
# sumfem provides the condition as one model,
# {py:class}`NitscheDirichlet <sumfem.models.NitscheDirichlet>`, which the
# problem below creates. As in the interior, the model sums three models,
# one per term of {eq}`weighted-nitsche`. All three take the diffusivity and
# the markers of the boundary, and the penalty and the symmetric term also
# take the boundary value:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: NitscheDirichlet
# :start-at: def __init__
# :prepend: class NitscheDirichlet(ResidualSum):
# ```
#
# Each of the three models builds one term of {eq}`weighted-nitsche`.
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
# {py:class}`NitscheConsistency <sumfem.models.NitscheConsistency>` builds
# the normal flux of one argument against another. Its residual passes the
# field and its test function:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: NitscheConsistency.flux_form
# :start-at: domain = self._field.domain
# :prepend: "class NitscheConsistency(Residual):\n    def flux_form(self, u, w):"
# ```
# ````
#
# ````{admonition} NitscheSymmetry: the consistency form with its arguments swapped
# :class: dropdown
#
# As in the interior, {py:class}`NitscheSymmetry <sumfem.models.NitscheSymmetry>`
# swaps the arguments, with $u - g$ in place of the field:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: NitscheSymmetry.residual
# :start-at: return self.flux_form
# :prepend: "class NitscheSymmetry(NitscheConsistency):\n    def residual(self):"
# ```
# ````

# Nitsche's method imposes the boundary value on the diffusion. The flow takes
# it where it enters, where $\boldsymbol{\beta} \cdot \mathbf{n} < 0$, by the
# upwinding of {eq}`weighted-flow` with the boundary value as the value
# outside the domain (Section 2.3 of Di Pietro and Ern
# {footcite}`DiPietro2012`):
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
# is zero where the flow enters, so the factor of $u - g$ is
# $\boldsymbol{\beta} \cdot \mathbf{n}\, (1 - \omega_\uparrow)$.
# sumfem provides the term as one model,
# {py:class}`InflowBoundary <sumfem.models.InflowBoundary>`, which the problem
# below creates. The model is a
# {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>`, whose residual is
# $-\int_{\Gamma} q\, w \,\mathrm{d}s$, with the term as its inflow $q$:
#
# ```{literalinclude} ../../src/sumfem/models/dg.py
# :language: python
# :pyobject: InflowBoundary
# :start-at: def __init__
# :prepend: class InflowBoundary(BoundaryFlux):
# ```

# With the upwinding and the inflow term, and $\mu_0 > 0$ in
# {eq}`weighted-assumptions`, the flow and the reaction control $u$ and its
# jumps, by the discrete coercivity of Section 2.3.2 of Di Pietro and Ern
# {footcite}`DiPietro2012`.
#
# ### Piecewise constant approximation
#
# For degree zero, the gradients vanish, both in $a_\mathcal{K}$ of
# {eq}`weighted-by-parts`, which keeps only the reaction and the source, and
# on the facets, so the diffusion would act only through the penalties of
# $a_I$ and $a_B$, and the flow only through $b_I$ and $b_B$. The method takes
# the two-point fluxes of finite volumes instead, with harmonic weights where
# the diffusivity jumps (Section 7.1 of {footcite}`EYMARD2000713`). On a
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
# $$ (weighted-two-point)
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
# $$ (weighted-correction)
#
# The centroids are those of the domain,
# {py:attr}`Domain.centroids <sumfem.symbolic.Domain.centroids>`, the mean of
# the vertices of each cell, which the forms evaluate from the mesh.
# {py:class}`NonOrthogonalCorrection <sumfem.models.NonOrthogonalCorrection>`
# holds the correction on the interior facets, the first sum of
# {eq}`weighted-correction`, as the flux of an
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
# $$ (weighted-gradient)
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

# ### The weighted-average method
#
# The variational formulation sums $a_\mathcal{K}$ of
# {eq}`weighted-by-parts` and the terms of the facets: find $u \in V_h$ such
# that
#
# $$
# \begin{aligned}
#   a_\mathcal{K}(u, w) + a_I(u, w) + b_I(u, w) + a_B(u, w) + b_B(u, w) &= 0
#     \text{ for all } w \in V_h.
# \end{aligned}
# $$ (weighted-formulation)
#
# Its residual is the sum of the model of the equation and the four models of
# the facets. For degree zero, of $a_\mathcal{K}$ only the reaction and the
# source remain, and the two-point fluxes {eq}`weighted-two-point`, with
# their correction {eq}`weighted-correction` and its gradient, take the place
# of $a_I$ and $a_B$. The correction can be turned off, to see what it does:


# +
def create_weighted_average_residual(
    u, kappa, beta, mu, f, g, penalty, centroids, correct=True
):
    """Create the residual of the weighted-average method.

    Args:
        u: The unknown, of a discontinuous element.
        kappa: The diffusivity, constant in each cell.
        beta: The velocity of the flow.
        mu: The reaction coefficient.
        f: The source.
        g: The boundary value.
        penalty: The penalty constant, for degree one and higher.
        centroids: The centroids of the cells, for degree zero.
        correct: Correct the two-point fluxes of degree zero on
            non-orthogonal meshes.

    Returns:
        The sum of the model of the equation and the models of the facets.
    """
    flow = models.InteriorUpwinding("interior_flow", u, beta) + models.InflowBoundary(
        "inflow", u, beta, g
    )
    if u.ufl_element().degree > 0:
        return (
            create_advection_diffusion_reaction(u, kappa, beta, mu, f)
            + models.WeightedInteriorPenalty("interior_diffusion", u, kappa, penalty)
            + models.NitscheDirichlet("boundary_diffusion", u, kappa, g, penalty)
            + flow
        )
    model = (
        models.Reaction("reaction", {u: 1}, {}, forward_rate=mu)
        + models.Source("source", u, f)
        + models.TwoPointFlux("two_point", u, kappa)
        + models.TwoPointDirichlet("two_point_boundary", u, kappa, g)
        + flow
    )
    if correct:
        shape = (u.domain.geometric_dimension,)
        G = symbolic.Field("G", u.domain, ("DG", 0, shape))
        misfit = models.LeastSquaresMisfit(
            "gradient", G, u, centroids
        ) + models.LeastSquaresDirichletMisfit("gradient_boundary", G, u, centroids, g)
        model = (
            model
            + models.NonOrthogonalCorrection("correction", u, G, kappa, centroids)
            + models.NonOrthogonalDirichletCorrection(
                "correction_boundary", u, G, kappa, centroids
            )
            + misfit.to_residual([G])
        )
    return model


# -

# ## The test problem
#
# On the unit square, the flow $\boldsymbol{\beta} = (0, b)$ is constant, so
# a reaction coefficient $\mu > 0$ satisfies {eq}`weighted-assumptions` with
# $\mu_0 = \mu$, and the diffusivity is $\kappa_L$ on the left half and
# $\kappa_R$ on the right half. In SI units:

kappa_left, reaction = 0.1, 0.1
kappa_right = 0.1 * kappa_left
speeds = {"slow": 0.1, "fast": 1000.0}

# The data carry units for the dimensional analysis below, as in
# {doc}`03_units`. The diffusivity is constant in each cell, so it is a
# {py:class}`KnownCoefficient <sumfem.symbolic.KnownCoefficient>` of degree
# zero, whose values are set after discretization. The centroids of the
# cells, for the piecewise constant approximation, are those of the domain:

m, s = syu.meter, syu.second
domain = symbolic.Domain("square", "triangle")
kappa = symbolic.KnownCoefficient(
    "kappa", domain, ("DG", 0), unit=m**2 / s, scale=kappa_right
)
centroids = domain.centroids
mu = symbolic.Parameter("mu", domain, default=reaction, unit=1 / s)
x = ufl.SpatialCoordinate(domain)

# The meshes are unit squares of crossed triangles, each refined from the
# last, with an even number of cells along each side so that the line between
# the halves lies on facets, and with the whole boundary marked for the
# boundary condition of the continuous method:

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

# ### The manufactured solution
#
# The manufactured solution has a boundary layer at the outflow $y = 1$, of
# the width $\delta$ that the flow and the diffusion give it on each half:
#
# $$
# \begin{aligned}
#   \delta &= \frac{\kappa}{b}, \\
#   u &= \cos^2(\pi x) \left( 1 - e^{(y - 1)/\delta} \right)
#     + \frac{\kappa_L}{2 \kappa} \cos(\pi x) \sin(\pi y).
# \end{aligned}
# $$ (jump-solution)
#
# It is a function of the coordinates, the diffusivity and the speed, in UFL
# for the models and the error, or in NumPy for the figures:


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

# Its layer on each half, and its values along a horizontal line through the
# jump, at the slow flow:

# + tags=["hide-input"]
if MPI.COMM_WORLD.rank == 0:
    grid = np.linspace(0.0, 1.0, 401)
    fig, (layers, line) = plt.subplots(1, 2, figsize=(10, 4))
    for half, diffusivity in (("left", kappa_left), ("right", kappa_right)):
        width = diffusivity / speeds["slow"]
        layers.plot(grid, 1 - np.exp((grid - 1) / width), label=f"{half} half")
    layers.set(xlabel="$y$", ylabel=r"$1 - e^{(y - 1)/\delta}$")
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
# $-\kappa\, \partial_y^2 v + b\, \partial_y v = 0$, so its width
# $\delta = \kappa / b$ is smaller on the right half, where the diffusivity
# is smaller, and shrinks as the flow speeds up. Right: $u$ is continuous across the
# jump, dashed, where its slope changes by the ratio of the diffusivities, so
# that the flux $\kappa\, \partial_x u$ is continuous too, as for the
# solution of {eq}`weighted-problem`: $\cos^2(\pi x)$ vanishes with its
# derivative at $x = 1/2$, and $\cos(\pi x)$ vanishes there.
# ```
#
# The solution lies in $H^1(\Omega)$, as it is smooth on each half and
# continuous across the jump, so the boundary value $g$, its trace, lies in
# $H^{1/2}(\partial\Omega)$. The source $f$ follows from it in each cell,
# where the diffusivity is constant.
#
# ### Dimensionless groups
#
# For each speed, {py:func}`pi_groups <sumfem.symbolic.pi_groups>` finds the
# dimensionless groups of the model of the equation, with the length scale
# and the diffusivity repeating, as in {doc}`03_units`. The flow is the speed
# times its direction, as ufl-units factorizes only scalar quantities:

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

# The group with the speed is the Péclet number $\mathrm{Pe}$, here of the
# right half, whose diffusivity is the scale of $\kappa$. The cell size $h$
# of the mesh is not part of the symbolic problem, so the mesh Péclet number
# takes it in place of the length scale $L$, with the usual factor one half:
#
# $$
# \begin{aligned}
#   \mathrm{Pe} &= \frac{b L}{\kappa}, \\
#   \mathrm{Pe}_h &= \frac{h}{2 L}\, \mathrm{Pe} = \frac{h}{2 \delta}.
# \end{aligned}
# $$ (weighted-peclet)
#
# ## Solving the discrete problem
#
# Every method is solved on each mesh in the same way. The diffusivity is set
# by interpolating a conditional on the coordinates, which gives each cell the
# value of its half, as the mesh fits the halves. The conditional is only data
# for the known coefficient: it is well defined only in integrals over the
# cells, as on a facet between the halves both sides evaluate it at the same
# points. The error of the unknown, the first of the solution, is measured in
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

# ## The weighted-average method at slow and fast flow
#
# To see how the mesh Péclet number affects the method, it is solved for
# degrees zero to two at both speeds, with a penalty that grows with the
# square of the degree. The mesh Péclet numbers {eq}`weighted-peclet` are
# printed with the side of a square as the cell size, $h / L = 1 / n$ for $n$
# cells along each side:

# +
errors, coarsest = {}, {}
for case, speed in speeds.items():
    if MPI.COMM_WORLD.rank == 0:
        peclet = [peclets[case] / (2 * n) for n in sizes]
        print(f"{case} flow, mesh Peclet numbers {np.round(peclet, 3)}")
    for degree in (0, 1, 2):
        u = symbolic.Field("u", domain, ("DG", degree))
        penalty = 10.0 * degree**2
        model = create_weighted_average_residual(
            u, kappa, flows[case], mu, sources[case], exacts[case], penalty, centroids
        )
        key = ("DG", case, degree)
        errors[key], coarsest[key] = compute_errors(
            f"DG{degree}", model, [], speed, meshes
        )
# -

# At the slow flow, every degree converges at the rate of degree plus one
# across the jump, degree zero with its two-point fluxes. At the fast flow,
# no mesh resolves the layer, and the error over the whole square hardly
# decreases. Upstream of the layer, it converges at the rate of degree plus
# one, as the flow carries the error of the layer downstream:

# +
for degree in (0, 1, 2):
    slow = errors["DG", "slow", degree][:, 0]
    assert np.log2(slow[:-1] / slow[1:]).min() > degree + 1 - 0.15
    upstream = errors["DG", "fast", degree][:, 1]
    assert np.log2(upstream[:-1] / upstream[1:]).min() > degree + 1 - 0.15
# -

# ## Piecewise constant approximation on non-orthogonal meshes
#
# On the crossed meshes, the segment between the centroids of the two cells
# of each facet is orthogonal to it, by symmetry, so the correction
# {eq}`weighted-correction` vanishes. Warping the meshes tilts the facets
# while it keeps the boundary and the line between the halves in place:

# +
warp = 0.05
warped = {}
for n in sizes:
    mesh = dolfinx.mesh.create_unit_square(
        MPI.COMM_WORLD, n, n, diagonal=dolfinx.mesh.DiagonalType.crossed
    )
    points = mesh.geometry.x
    points[:, 0] += (
        warp * np.sin(2 * np.pi * points[:, 0]) ** 2 * np.sin(np.pi * points[:, 1])
    )
    warped[n] = discrete.MeshData(mesh)
# -

# The coarsest of them:

# + tags=["hide-input"]
if MPI.COMM_WORLD.rank == 0:
    coarse = dolfinx.mesh.create_unit_square(
        MPI.COMM_SELF, sizes[0], sizes[0], diagonal=dolfinx.mesh.DiagonalType.crossed
    )
    points = coarse.geometry.x
    points[:, 0] += (
        warp * np.sin(2 * np.pi * points[:, 0]) ** 2 * np.sin(np.pi * points[:, 1])
    )
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.triplot(points[:, 0], points[:, 1], coarse.geometry.dofmap, linewidth=0.5)
    ax.axvline(0.5, color="k", linestyle="--")
    ax.set(xlabel="$x$", ylabel="$y$", aspect="equal")
    plt.show()
# -

# At the slow flow, where the diffusion matters, degree zero is solved on
# them with the correction, as above, and with the correction turned off:

# +
for correct in (True, False):
    u = symbolic.Field("u", domain, ("DG", 0))
    model = create_weighted_average_residual(
        u,
        kappa,
        flows["slow"],
        mu,
        sources["slow"],
        exacts["slow"],
        0.0,
        centroids,
        correct=correct,
    )
    label = "corrected" if correct else "uncorrected"
    errors[label], _ = compute_errors(label, model, [], speeds["slow"], warped)
# -

# With the correction, degree zero converges at first order, as on the
# crossed meshes. Without it, the rate falls as the meshes are refined: the
# two-point fluxes alone are not consistent on these meshes:

# +
for label, converges in (("corrected", True), ("uncorrected", False)):
    whole = errors[label][:, 0]
    assert (np.log2(whole[:-1] / whole[1:]).min() > 1 - 0.15) == converges
# -

# (weighted-continuous-galerkin)=
# ## Continuous Galerkin without upwinding
#
# Where $u$ and $w$ are continuous, and $w$ vanishes on the boundary, the
# facet terms of {eq}`weighted-facets` vanish for the solution, as its flux
# is conserved. The standard continuous Galerkin method keeps only
# $a_\mathcal{K}$ of {eq}`weighted-by-parts`, with the continuous Lagrange
# elements of degree $k$, and takes $u = g$ at the degrees of freedom on the
# boundary. It has no upwinding: the flow enters only in strong form. Its
# model is that of the equation, with a boundary condition:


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

# The same experiments, for degrees one and two at both speeds:

# +
for case, speed in speeds.items():
    if MPI.COMM_WORLD.rank == 0:
        print(f"{case} flow")
    for degree in (1, 2):
        u = symbolic.Field("u", domain, ("Lagrange", degree))
        model, bcs = create_continuous_galerkin_problem(
            u, kappa, flows[case], mu, sources[case], exacts[case]
        )
        key = ("CG", case, degree)
        errors[key], coarsest[key] = compute_errors(
            f"CG{degree}", model, bcs, speed, meshes
        )
# -

# At the slow flow, the continuous method converges at the rate of degree
# plus one as well. At the fast flow, it oscillates from the layer through
# the whole domain, with a large error upstream of the layer too:

# +
for degree in (1, 2):
    slow = errors["CG", "slow", degree][:, 0]
    assert np.log2(slow[:-1] / slow[1:]).min() > degree + 1 - 0.15
# -

# (weighted-comparison)=
# ## Comparison and conclusion
#
# At the fast flow, the discontinuous method is far more accurate than the
# continuous one, over the whole square and upstream of the layer:

# +
for degree in (1, 2):
    assert np.all(errors["DG", "fast", degree] < errors["CG", "fast", degree] / 10)
# -

# The solutions on the coarsest mesh at the fast flow, along a vertical line
# through the layer in the right half, where the diffusivity is smaller, with
# the exact solution, the discontinuous ones as points, which show their
# jumps between the cells:

# + tags=["hide-input"]
line_x = 0.7
exact_y = np.linspace(0.0, 1.0, 2001)
exact_u = create_exact_solution(
    (np.full_like(exact_y, line_x), exact_y), kappa_right, speeds["fast"], np
)
profiles = {}
for key in [("CG", "fast", 1)] + [("DG", "fast", k) for k in (0, 1, 2)]:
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
    fig, (continuous, discontinuous) = plt.subplots(1, 2, figsize=(10, 4))
    for ax in (continuous, discontinuous):
        ax.plot(exact_y, exact_u, "k-", label="exact")
        ax.set_xlabel("$y$")
    continuous.plot(*profiles["CG", "fast", 1], ".-", label="CG1")
    # Crosses at every sixth point for degree one, so the dots of degree two
    # show between them
    for degree, marker, every in ((0, ".", 1), (1, "x", 6), (2, ".", 1)):
        y_values, u_values = profiles["DG", "fast", degree]
        discontinuous.plot(
            y_values,
            u_values,
            marker,
            markersize=4 if marker == "x" else 2,
            markevery=every,
            linestyle="none",
            label=f"DG{degree}",
        )
    continuous.set_ylabel(f"$u({line_x}, y)$")
    continuous.set_title("Continuous Galerkin, fast flow")
    discontinuous.set_title("Discontinuous Galerkin, fast flow")
    for ax in (continuous, discontinuous):
        ax.legend()
    plt.show()
# -

# The continuous solution alternates from one node to the next along the
# whole line, far above the exact one. The discontinuous ones follow the
# exact solution up to the layer, degrees one and two on top of it and degree
# zero in steps of one value per cell, and miss only its drop to the boundary
# value within the last cell.
#
# In conclusion, the weighted averages take the diffusivity of each side
# across the jump, and keep the full order of the method there. Where the
# flow dominates and no mesh resolves the layer, the upwinding confines the
# error to the layer, while continuous Galerkin without upwinding spreads it
# over the whole domain. Of degree zero, with two-point fluxes, the method is
# a finite volume scheme of first order, which needs the non-orthogonal
# correction where the facets are not orthogonal to the segments between the
# centroids.

# ## References
#
# ```{footbibliography}
# ```
