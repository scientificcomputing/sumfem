"""Facet terms of discontinuous Galerkin and finite volume discretizations.

The terms of a scalar equation of advection and diffusion on the facets of a
field of a discontinuous element, which the cell terms of
:class:`~sumfem.models.Diffusion` and the advection models need: weighted
interior penalties and Nitsche's terms for the diffusion, upwinding for the
advection, and for piecewise constants, two-point fluxes with a correction
for non-orthogonal meshes. The tutorial on discretizing advection-dominated
problems with discontinuous coefficients derives them and compares them.
"""

from __future__ import annotations

import numpy.typing as npt
import ufl

from sumfem.symbolic import Field, Functional, Residual, as_expr

__all__ = [
    "InflowBoundary",
    "InteriorUpwinding",
    "LeastSquaresMisfit",
    "NitscheDirichlet",
    "NonOrthogonalCorrection",
    "TwoPointFlux",
    "UpwindFlux",
    "WeightedInteriorPenalty",
]


class WeightedInteriorPenalty(Residual):
    r"""The weighted interior penalty of diffusion on the interior facets.

    For a field :math:`u` of a discontinuous element and a diffusivity
    :math:`\kappa` that may jump between cells, with the values :math:`q^\pm`
    of the two cells :math:`K^\pm` of an interior facet :math:`F`, the
    normal :math:`\mathbf{n}` out of :math:`K^+`, the jump
    :math:`[\![q]\!] = q^+ - q^-` and the penalty constant :math:`\alpha`,

    .. math::
       :label: dg-weighted-interior-penalty

       \begin{aligned}
         \omega^\pm &= \frac{\kappa^\mp}{\kappa^+ + \kappa^-}, \\
         \{\mathbf{q}\}_\omega &= \omega^+ \mathbf{q}^+ + \omega^- \mathbf{q}^-, \\
         \gamma &= \frac{\kappa^+ \kappa^-}{\kappa^+ + \kappa^-}, \\
         h_F &= \frac{|K^+| + |K^-|}{2 |F|}, \\
         a_I(u, w) &= \sum_F \int_F
           \frac{\alpha \gamma}{h_F}\, [\![u]\!]\, [\![w]\!]
           - \{\kappa \nabla u\}_\omega \cdot \mathbf{n}\, [\![w]\!]
           - \{\kappa \nabla w\}_\omega \cdot \mathbf{n}\, [\![u]\!]
           \,\mathrm{d}s.
       \end{aligned}

    Each side is weighted with the diffusivity of the other, as in `Burman
    and Zunino (2006) <https://doi.org/10.1137/050634736>`_ and `Ern,
    Stephansen and Zunino (2009) <https://doi.org/10.1093/imanum/drm050>`_.
    Where :math:`\kappa^+ = \kappa^-`, it is the symmetric interior penalty
    method. The size :math:`h_F` holds in one, two and three dimensions, on
    simplices: FFCx evaluates the cell volume of affine cells only. The terms
    need the diffusivity of each side and no orientation of the facets.
    Sum it with :class:`~sumfem.models.Diffusion` for the cells and
    :class:`NitscheDirichlet` on the boundary; for piecewise constants, use
    :class:`TwoPointFlux` instead.

    Args:
        name: Name of the model.
        field: The field ``u``, of a discontinuous element.
        diffusivity: The scalar diffusivity ``kappa``.
        penalty: The penalty constant ``alpha``, e.g. ten times the square of
            the degree.
    """

    _field: Field
    """The field."""
    _diffusivity: ufl.core.expr.Expr
    """The diffusivity."""
    _penalty: ufl.core.expr.Expr
    """The penalty constant."""

    def __init__(
        self,
        name: str,
        field: Field,
        diffusivity: ufl.core.expr.Expr | float,
        penalty: ufl.core.expr.Expr | float,
    ):
        super().__init__(name)
        self._field = field
        self._diffusivity = as_expr(diffusivity)
        self._penalty = as_expr(penalty)

    def residual(self) -> ufl.Form:
        u, w, domain = self._field, self._field.v, self._field.domain
        kappa_p, kappa_m = self._diffusivity("+"), self._diffusivity("-")
        omega_p = kappa_m / (kappa_p + kappa_m)
        omega_m = kappa_p / (kappa_p + kappa_m)
        gamma = kappa_p * kappa_m / (kappa_p + kappa_m)
        n = ufl.FacetNormal(domain)("+")
        h = ufl.avg(ufl.CellVolume(domain) / ufl.FacetArea(domain))
        grad_u, grad_w = ufl.grad(u), ufl.grad(w)
        flux_u = omega_p * kappa_p * grad_u("+") + omega_m * kappa_m * grad_u("-")
        flux_w = omega_p * kappa_p * grad_w("+") + omega_m * kappa_m * grad_w("-")
        jump_u, jump_w = ufl.jump(u), ufl.jump(w)
        consistency = ufl.dot(flux_u, n) * jump_w + ufl.dot(flux_w, n) * jump_u
        penalty = self._penalty * gamma / h * jump_u * jump_w
        return (penalty - consistency) * domain.dS()


class NitscheDirichlet(Residual):
    r"""A boundary value of diffusion by Nitsche's method.

    With the outward normal :math:`\mathbf{n}`, the boundary value :math:`g`,
    the penalty constant :math:`\alpha` and the size :math:`h_F = |K| / |F|`
    of the cell :math:`K` of a boundary facet :math:`F`, the terms of
    `Nitsche (1971) <https://doi.org/10.1007/BF02995904>`_ are

    .. math::
       :label: dg-nitsche-dirichlet

       \begin{aligned}
         a_B(u, w) &= \sum_{F \subset \Gamma} \int_F
           \frac{\alpha \kappa}{h_F}\, (u - g)\, w
           - \kappa \nabla u \cdot \mathbf{n}\, w
           - (u - g)\, \kappa \nabla w \cdot \mathbf{n} \,\mathrm{d}s.
       \end{aligned}

    Sum it with :class:`~sumfem.models.Diffusion` and, for a discontinuous
    field, :class:`WeightedInteriorPenalty`. Other boundaries have no
    diffusive flux. As there, the cells are simplices.

    Args:
        name: Name of the model.
        field: The field ``u``.
        diffusivity: The scalar diffusivity ``kappa``.
        value: The boundary value ``g``.
        penalty: The penalty constant ``alpha``.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
    """

    _field: Field
    """The field."""
    _diffusivity: ufl.core.expr.Expr
    """The diffusivity."""
    _value: ufl.core.expr.Expr
    """The boundary value."""
    _penalty: ufl.core.expr.Expr
    """The penalty constant."""
    _markers: tuple[str, ...]
    """Facet markers of the boundary."""

    def __init__(
        self,
        name: str,
        field: Field,
        diffusivity: ufl.core.expr.Expr | float,
        value: ufl.core.expr.Expr | float,
        penalty: ufl.core.expr.Expr | float,
        markers: tuple[str, ...] = (),
    ):
        super().__init__(name)
        self._field = field
        self._diffusivity = as_expr(diffusivity)
        self._value = as_expr(value)
        self._penalty = as_expr(penalty)
        self._markers = tuple(markers)

    def residual(self) -> ufl.Form:
        u, w, domain = self._field, self._field.v, self._field.domain
        kappa = self._diffusivity
        n = ufl.FacetNormal(domain)
        difference = u - self._value
        flux_u = ufl.dot(kappa * ufl.grad(u), n)
        flux_w = ufl.dot(kappa * ufl.grad(w), n)
        h = ufl.CellVolume(domain) / ufl.FacetArea(domain)
        penalty = self._penalty * kappa / h * difference * w
        form = penalty - flux_u * w - difference * flux_w
        return form * domain.ds(*self._markers)


class InteriorUpwinding(Residual):
    r"""Upwinding of advection in convective form on the interior facets.

    With the average :math:`\{q\} = \frac{1}{2} (q^+ + q^-)` and the other
    notation of :class:`WeightedInteriorPenalty`,

    .. math::
       :label: dg-interior-upwinding

       \begin{aligned}
         b_I(u, w) &= \sum_F \int_F
           \frac{|\{\boldsymbol{\beta}\} \cdot \mathbf{n}|}{2}\,
           [\![u]\!]\, [\![w]\!]
           - \{\boldsymbol{\beta}\} \cdot \mathbf{n}\, [\![u]\!]\, \{w\}
           \,\mathrm{d}s,
       \end{aligned}

    a centered term and a least-squares penalty of the jumps, which in terms
    of fluxes is upwinding (Section 2.3 of `Di Pietro and Ern (2012)
    <https://doi.org/10.1007/978-3-642-22980-0>`_). For piecewise constants it
    is the upwind finite volume scheme. Sum it with
    :class:`~sumfem.models.ConvectiveAdvection` and :class:`InflowBoundary`;
    for a velocity that is not divergence free, use the conservative form,
    :class:`UpwindFlux`.

    Args:
        name: Name of the model.
        field: The field ``u``, of a discontinuous element.
        velocity: The velocity ``beta``.
    """

    _field: Field
    """The field."""
    _velocity: ufl.core.expr.Expr
    """The velocity."""

    def __init__(
        self,
        name: str,
        field: Field,
        velocity: ufl.core.expr.Expr | npt.ArrayLike,
    ):
        super().__init__(name)
        self._field = field
        self._velocity = as_expr(velocity)

    def residual(self) -> ufl.Form:
        u, w, domain = self._field, self._field.v, self._field.domain
        flux = ufl.dot(ufl.avg(self._velocity), ufl.FacetNormal(domain)("+"))
        upwinding = 0.5 * abs(flux) * ufl.jump(w)
        return (-flux * ufl.avg(w) + upwinding) * ufl.jump(u) * domain.dS()


class InflowBoundary(Residual):
    r"""The boundary value where the flow enters, for the convective form.

    With the outward normal :math:`\mathbf{n}` and the boundary value
    :math:`g`, the weight is the negative part of
    :math:`\boldsymbol{\beta} \cdot \mathbf{n}`,

    .. math::
       :label: dg-inflow-boundary

       \begin{aligned}
         b_B(u, w) &= \sum_{F \subset \Gamma} \int_F
           \frac{|\boldsymbol{\beta} \cdot \mathbf{n}|
           - \boldsymbol{\beta} \cdot \mathbf{n}}{2}\, (u - g)\, w
           \,\mathrm{d}s,
       \end{aligned}

    the upwinding of :class:`InteriorUpwinding` with the boundary value as
    the value outside the domain. Where the flow leaves, it vanishes.

    Args:
        name: Name of the model.
        field: The field ``u``.
        velocity: The velocity ``beta``.
        value: The boundary value ``g``.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
    """

    _field: Field
    """The field."""
    _velocity: ufl.core.expr.Expr
    """The velocity."""
    _value: ufl.core.expr.Expr
    """The boundary value."""
    _markers: tuple[str, ...]
    """Facet markers of the boundary."""

    def __init__(
        self,
        name: str,
        field: Field,
        velocity: ufl.core.expr.Expr | npt.ArrayLike,
        value: ufl.core.expr.Expr | float,
        markers: tuple[str, ...] = (),
    ):
        super().__init__(name)
        self._field = field
        self._velocity = as_expr(velocity)
        self._value = as_expr(value)
        self._markers = tuple(markers)

    def residual(self) -> ufl.Form:
        u, w, domain = self._field, self._field.v, self._field.domain
        flux = ufl.dot(self._velocity, ufl.FacetNormal(domain))
        inflow = 0.5 * (abs(flux) - flux)
        return inflow * (u - self._value) * w * domain.ds(*self._markers)


class UpwindFlux(Residual):
    r"""The upwind flux of advection in conservative form on the interior facets.

    With the notation of :class:`InteriorUpwinding`, the advective flux
    through a facet takes the value of the cell upstream of it,

    .. math::
       :label: dg-upwind-flux

       \begin{aligned}
         b_I^c(u, w) &= \sum_F \int_F
           \left( \{\boldsymbol{\beta}\} \cdot \mathbf{n}\, \{u\}
           + \frac{|\{\boldsymbol{\beta}\} \cdot \mathbf{n}|}{2}\, [\![u]\!]
           \right) [\![w]\!] \,\mathrm{d}s.
       \end{aligned}

    Sum it with :class:`~sumfem.models.ConservativeAdvection`; on the
    boundary, :class:`~sumfem.models.Outflow` where the flow leaves and a
    :class:`~sumfem.models.BoundaryFlux` of the inflow
    :math:`-\boldsymbol{\beta} \cdot \mathbf{n}\, g` where it enters. With
    the test function one, the facet terms cancel, so the advected quantity
    is conserved for any velocity, e.g. a drift that is not divergence free.
    For a divergence-free velocity, the sum equals that of the convective
    form with :class:`InteriorUpwinding` and :class:`InflowBoundary`.

    Args:
        name: Name of the model.
        field: The field ``u``, of a discontinuous element.
        velocity: The velocity ``beta``.
    """

    _field: Field
    """The field."""
    _velocity: ufl.core.expr.Expr
    """The velocity."""

    def __init__(
        self,
        name: str,
        field: Field,
        velocity: ufl.core.expr.Expr | npt.ArrayLike,
    ):
        super().__init__(name)
        self._field = field
        self._velocity = as_expr(velocity)

    def residual(self) -> ufl.Form:
        u, w, domain = self._field, self._field.v, self._field.domain
        flux = ufl.dot(ufl.avg(self._velocity), ufl.FacetNormal(domain)("+"))
        upwind = flux * ufl.avg(u) + 0.5 * abs(flux) * ufl.jump(u)
        return upwind * ufl.jump(w) * domain.dS()


class TwoPointFlux(Residual):
    r"""The two-point fluxes of the diffusion of piecewise constants.

    For piecewise constants, the gradients vanish, so the diffusion acts
    only on the facets. On a simplex, the centroid of a cell :math:`K` lies
    at the distance :math:`\delta_K` from its facet :math:`F`, and the
    two-point fluxes of finite volumes, with harmonic weights where the
    diffusivity jumps (`Eymard, Gallouët and Herbin (2000)
    <https://doi.org/10.1016/S1570-8659(00)07005-8>`_), are

    .. math::
       :label: dg-two-point-flux

       \begin{aligned}
         \delta_K &= \frac{d}{d + 1}\, \frac{|K|}{|F|}, \\
         T &= \frac{1}{\delta_{K^+} / \kappa^+ + \delta_{K^-} / \kappa^-}, \\
         a^0(u, w) &= \sum_F \int_F T\, [\![u]\!]\, [\![w]\!] \,\mathrm{d}s
           + \sum_{F \subset \Gamma} \int_F
           \frac{\kappa}{\delta_K}\, (u - g)\, w \,\mathrm{d}s.
       \end{aligned}

    They are consistent where the segment between the centroids of the two
    cells of a facet is orthogonal to it; elsewhere, add
    :class:`NonOrthogonalCorrection`. Other boundaries have no diffusive
    flux.

    Args:
        name: Name of the model.
        field: The field ``u``, piecewise constant on simplices.
        diffusivity: The scalar diffusivity ``kappa``.
        value: The boundary value ``g``.
        markers: Facet markers of the boundary ``Gamma`` with the value.
            Empty for the whole boundary.
    """

    _field: Field
    """The field."""
    _diffusivity: ufl.core.expr.Expr
    """The diffusivity."""
    _value: ufl.core.expr.Expr
    """The boundary value."""
    _markers: tuple[str, ...]
    """Facet markers of the boundary with the value."""

    def __init__(
        self,
        name: str,
        field: Field,
        diffusivity: ufl.core.expr.Expr | float,
        value: ufl.core.expr.Expr | float,
        markers: tuple[str, ...] = (),
    ):
        super().__init__(name)
        self._field = field
        self._diffusivity = as_expr(diffusivity)
        self._value = as_expr(value)
        self._markers = tuple(markers)

    def residual(self) -> ufl.Form:
        u, w, domain = self._field, self._field.v, self._field.domain
        kappa = self._diffusivity
        d = domain.topological_dimension
        delta = d / (d + 1) * ufl.CellVolume(domain) / ufl.FacetArea(domain)
        T = 1 / (delta("+") / kappa("+") + delta("-") / kappa("-"))
        interior = T * ufl.jump(u) * ufl.jump(w)
        boundary = kappa / delta * (u - self._value) * w
        return interior * domain.dS() + boundary * domain.ds(*self._markers)


class NonOrthogonalCorrection(Residual):
    r"""The flux along the facets that two-point fluxes miss on non-orthogonal meshes.

    The over-relaxed correction of Jasak (PhD thesis, Imperial College
    London, 1996) splits the normal into the direction :math:`\mathbf{d}`
    between the centroids :math:`\mathbf{c}^\pm` of the two cells of a
    facet, which :class:`TwoPointFlux` takes, and a remainder
    :math:`\mathbf{k}` along the facet, whose flux it takes with a cell
    gradient :math:`\mathbf{G}` of the field, e.g. of
    :class:`LeastSquaresMisfit` (Eqs. (3)-(4) of `Darwish, Mangani and
    Moukalled (2017) <https://doi.org/10.1080/10407790.2017.1330060>`_). On a
    boundary facet, its point :math:`\mathbf{x}` takes the place of the other
    centroid (their Eqs. (24)-(25)). Both parts take the diffusivity of the
    two-point flux, :math:`\kappa_T`:

    .. math::
       :label: dg-non-orthogonal-correction

       \begin{aligned}
         \mathbf{d} &= \mathbf{c}^- - \mathbf{c}^+, \\
         \mathbf{k} &= \mathbf{n}
           - \frac{\mathbf{d}}{\mathbf{d} \cdot \mathbf{n}}, \\
         \mathbf{k}_B &= \mathbf{n} - \frac{\mathbf{x} - \mathbf{c}}
           {(\mathbf{x} - \mathbf{c}) \cdot \mathbf{n}}, \\
         \kappa_T &= T\, (\delta_{K^+} + \delta_{K^-}), \\
         c(\mathbf{G}, w) &= -\sum_F \int_F
           \kappa_T\, \mathbf{k} \cdot \{\mathbf{G}\}\, [\![w]\!]
           \,\mathrm{d}s
           - \sum_{F \subset \Gamma} \int_F
           \kappa\, \mathbf{k}_B \cdot \mathbf{G}\, w \,\mathrm{d}s.
       \end{aligned}

    On meshes whose facets are orthogonal to the segments between the
    centroids, e.g. crossed meshes of squares, it vanishes.

    Args:
        name: Name of the model.
        field: The field ``u``, piecewise constant on simplices.
        gradient: The gradient ``G`` of the field, piecewise constant.
        diffusivity: The scalar diffusivity ``kappa``.
        centroids: The centroids of the cells, e.g. a known coefficient of
            piecewise constant vectors set to the spatial coordinate.
        markers: Facet markers of the boundary ``Gamma`` of
            :class:`TwoPointFlux`. Empty for the whole boundary.
    """

    _field: Field
    """The field."""
    _gradient: Field
    """The gradient of the field."""
    _diffusivity: ufl.core.expr.Expr
    """The diffusivity."""
    _centroids: ufl.core.expr.Expr
    """The centroids of the cells."""
    _markers: tuple[str, ...]
    """Facet markers of the boundary of the two-point fluxes."""

    def __init__(
        self,
        name: str,
        field: Field,
        gradient: Field,
        diffusivity: ufl.core.expr.Expr | float,
        centroids: ufl.core.expr.Expr,
        markers: tuple[str, ...] = (),
    ):
        super().__init__(name)
        self._field = field
        self._gradient = gradient
        self._diffusivity = as_expr(diffusivity)
        self._centroids = centroids
        self._markers = tuple(markers)

    def residual(self) -> ufl.Form:
        w, G, domain = self._field.v, self._gradient, self._field.domain
        c, kappa = self._centroids, self._diffusivity
        x, n = ufl.SpatialCoordinate(domain), ufl.FacetNormal(domain)
        between = c("-") - c("+")
        k = n("+") - between / ufl.dot(between, n("+"))
        d = domain.topological_dimension
        delta = d / (d + 1) * ufl.CellVolume(domain) / ufl.FacetArea(domain)
        kappa_T = (delta("+") + delta("-")) / (
            delta("+") / kappa("+") + delta("-") / kappa("-")
        )
        k_boundary = n - (x - c) / ufl.dot(x - c, n)
        interior = -kappa_T * ufl.dot(k, ufl.avg(G)) * ufl.jump(w)
        boundary = -kappa * ufl.dot(k_boundary, G) * w
        return interior * domain.dS() + boundary * domain.ds(*self._markers)


class LeastSquaresMisfit(Functional):
    r"""The misfit of a gradient of piecewise constants to the neighbouring values.

    The gradient :math:`\mathbf{G}_K` of each cell fits the differences of
    the field to the cells :math:`L` across its facets, and to the boundary
    value :math:`g` at the points :math:`\mathbf{x}` of its facets on the
    boundary :math:`\Gamma`, by least squares, so it is exact for linear
    functions on any mesh. The functional sums the misfits over all cells,

    .. math::
       :label: dg-least-squares-misfit

       \begin{aligned}
         J(\mathbf{G}, u) &= \sum_K \sum_{L}
           \frac{\left( \mathbf{G}_K \cdot (\mathbf{c}_L - \mathbf{c}_K)
           - (u_L - u_K) \right)^2}{2\, |\mathbf{c}_L - \mathbf{c}_K|^2},
       \end{aligned}

    with the facet terms averaged over each facet. Its variation in the
    gradient alone, ``to_residual([gradient])``, gives the equations of the
    gradient, the normal equations of the fit, with the field held. Each cell
    needs neighbours in as many independent directions as the dimension.

    Args:
        name: Name of the functional.
        gradient: The gradient ``G``, piecewise constant.
        field: The field ``u``, piecewise constant.
        centroids: The centroids of the cells, see
            :class:`NonOrthogonalCorrection`.
        value: The boundary value ``g``.
        markers: Facet markers of the boundary ``Gamma`` with the value.
            Empty for the whole boundary.
    """

    _gradient: Field
    """The gradient."""
    _field: Field
    """The field."""
    _centroids: ufl.core.expr.Expr
    """The centroids of the cells."""
    _value: ufl.core.expr.Expr
    """The boundary value."""
    _markers: tuple[str, ...]
    """Facet markers of the boundary with the value."""

    def __init__(
        self,
        name: str,
        gradient: Field,
        field: Field,
        centroids: ufl.core.expr.Expr,
        value: ufl.core.expr.Expr | float,
        markers: tuple[str, ...] = (),
    ):
        super().__init__(name)
        self._gradient = gradient
        self._field = field
        self._centroids = centroids
        self._value = as_expr(value)
        self._markers = tuple(markers)

    def functional(self) -> ufl.Form:
        G, u, domain = self._gradient, self._field, self._gradient.domain
        c = self._centroids
        x, area = ufl.SpatialCoordinate(domain), ufl.FacetArea(domain)
        between = c("-") - c("+")
        difference = u("-") - u("+")
        interior = (
            (ufl.dot(between, G("+")) - difference) ** 2
            + (ufl.dot(between, G("-")) - difference) ** 2
        ) / (2 * ufl.dot(between, between) * area("+"))
        to_boundary = x - c
        misfit = ufl.dot(to_boundary, G) - (self._value - u)
        boundary = misfit**2 / (2 * ufl.dot(to_boundary, to_boundary) * area)
        return interior * domain.dS() + boundary * domain.ds(*self._markers)
