"""Facet terms of discontinuous Galerkin and finite volume discretizations.

The terms of a scalar equation of advection and diffusion on the facets of a
field of a discontinuous element, which the cell terms of
:class:`~sumfem.models.Diffusion` and the advection models need: weighted
interior penalties and Nitsche's terms for the diffusion, upwinding for the
advection, and for piecewise constants, two-point fluxes with a correction
for non-orthogonal meshes, and the correction of advection by a discrete flow
that is not divergence free. The tutorial on discretizing advection-dominated
problems with discontinuous coefficients derives them and compares them.
"""

from __future__ import annotations

import numpy.typing as npt
import ufl
from ufl.algorithms import expand_derivatives

from sumfem.symbolic import Field, Functional, Residual, ResidualSum, as_expr

from .diffusion import Source

__all__ = [
    "DivergenceCorrection",
    "InflowBoundary",
    "InteriorUpwinding",
    "LeastSquaresDirichletMisfit",
    "LeastSquaresMisfit",
    "LeastSquaresNeumannMisfit",
    "NitscheDirichlet",
    "NonOrthogonalCorrection",
    "NonOrthogonalDirichletCorrection",
    "NormalVelocityJump",
    "TwoPointDirichlet",
    "TwoPointFlux",
    "UpwindFlux",
    "WeightedInteriorPenalty",
]


class WeightedInteriorPenalty(Residual):
    r"""The weighted interior penalty of diffusion on the interior facets.

    For a field of a discontinuous element and a diffusivity that may jump
    between cells, the terms :eq:`dg-weighted-interior-penalty` weight each
    side of a facet with the diffusivity of the other, as in `Burman and Zunino
    (2006) <https://doi.org/10.1137/050634736>`_ and `Ern, Stephansen and
    Zunino (2009) <https://doi.org/10.1093/imanum/drm050>`_. Where the
    diffusivity is continuous, it is the symmetric interior penalty method. The
    terms need the diffusivity of each side and no orientation of the facets.
    Sum it with :class:`~sumfem.models.Diffusion` for the cells and
    :class:`NitscheDirichlet` on the boundary; for piecewise constants, use
    :class:`TwoPointFlux` instead. The cells are simplices, as FFCx evaluates
    the cell volume of affine cells only.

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
        r"""The penalty and the consistency terms of the jumps.

        With the values :math:`q^\pm` of the two cells :math:`K^\pm` of an
        interior facet :math:`F`, the normal :math:`\mathbf{n}` out of
        :math:`K^+`, the jump :math:`[\![q]\!] = q^+ - q^-` and the penalty
        constant :math:`\alpha`,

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

        Returns:
            The form over the interior facets.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        kappa_p, kappa_m = self._diffusivity("+"), self._diffusivity("-")
        kappa_sum = kappa_p + kappa_m
        omega_p, omega_m = kappa_m / kappa_sum, kappa_p / kappa_sum
        gamma = kappa_p * kappa_m / kappa_sum
        n = ufl.FacetNormal(domain)("+")
        h = ufl.avg(ufl.CellVolume(domain) / ufl.FacetArea(domain))
        grad_u, grad_w = ufl.grad(u), ufl.grad(w)
        flux_u = omega_p * kappa_p * grad_u("+") + omega_m * kappa_m * grad_u("-")
        flux_w = omega_p * kappa_p * grad_w("+") + omega_m * kappa_m * grad_w("-")
        jump_u, jump_w = ufl.jump(u), ufl.jump(w)
        consistency = ufl.inner(ufl.dot(flux_u, n), jump_w) + ufl.inner(
            jump_u, ufl.dot(flux_w, n)
        )
        penalty = ufl.inner(self._penalty * gamma / h * jump_u, jump_w)
        return (penalty - consistency) * domain.dS()


class NitscheDirichlet(Residual):
    r"""A boundary value of diffusion by Nitsche's method.

    The terms :eq:`dg-nitsche-dirichlet` of `Nitsche (1971)
    <https://doi.org/10.1007/BF02995904>`_. Sum
    it with :class:`~sumfem.models.Diffusion` and, for a discontinuous field,
    :class:`WeightedInteriorPenalty`. Other boundaries have no diffusive
    flux. As there, the cells are simplices.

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
        r"""The penalty, consistency and symmetry terms of the boundary value.

        With the outward normal :math:`\mathbf{n}`, the boundary value
        :math:`g`, the penalty constant :math:`\alpha` and the size
        :math:`h_F = |K| / |F|` of the cell :math:`K` of a boundary facet
        :math:`F`,

        .. math::
           :label: dg-nitsche-dirichlet

           \begin{aligned}
             a_B(u, w) &= \sum_{F \subset \Gamma} \int_F
               \frac{\alpha \kappa}{h_F}\, (u - g)\, w
               - \kappa \nabla u \cdot \mathbf{n}\, w
               - (u - g)\, \kappa \nabla w \cdot \mathbf{n} \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the boundary.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        kappa = self._diffusivity
        n = ufl.FacetNormal(domain)
        difference = u - self._value
        flux_u = ufl.dot(kappa * ufl.grad(u), n)
        flux_w = ufl.dot(kappa * ufl.grad(w), n)
        h = ufl.CellVolume(domain) / ufl.FacetArea(domain)
        penalty = ufl.inner(self._penalty * kappa / h * difference, w)
        form = penalty - ufl.inner(flux_u, w) - ufl.inner(difference, flux_w)
        return form * domain.ds(*self._markers)


class InteriorUpwinding(Residual):
    r"""Upwinding of advection in convective form on the interior facets.

    A centered term and a least-squares penalty of the jumps,
    :eq:`dg-interior-upwinding`, which in terms of fluxes is upwinding (Section
    2.3 of `Di Pietro and Ern (2012)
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
        r"""The centered term and the penalty of the jumps.

        With the average :math:`\{q\} = \frac{1}{2} (q^+ + q^-)` and the other
        notation of :eq:`dg-weighted-interior-penalty`,

        .. math::
           :label: dg-interior-upwinding

           \begin{aligned}
             b_I(u, w) &= \sum_F \int_F
               \frac{|\{\boldsymbol{\beta}\} \cdot \mathbf{n}|}{2}\,
               [\![u]\!]\, [\![w]\!]
               - \{\boldsymbol{\beta}\} \cdot \mathbf{n}\, [\![u]\!]\, \{w\}
               \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the interior facets.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        flux = ufl.dot(ufl.avg(self._velocity), ufl.FacetNormal(domain)("+"))
        jump_u = ufl.jump(u)
        upwinding = ufl.inner(0.5 * abs(flux) * jump_u, ufl.jump(w))
        return (upwinding - ufl.inner(flux * jump_u, ufl.avg(w))) * domain.dS()


class InflowBoundary(Residual):
    r"""The boundary value where the flow enters, for the convective form.

    The upwinding of :class:`InteriorUpwinding` with the boundary value as
    the value outside the domain, :eq:`dg-inflow-boundary`. Where the flow
    leaves, it vanishes.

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
        r"""The inflow of the difference to the boundary value.

        With the outward normal :math:`\mathbf{n}` and the boundary value
        :math:`g`, weighted by the negative part of
        :math:`\boldsymbol{\beta} \cdot \mathbf{n}`,

        .. math::
           :label: dg-inflow-boundary

           \begin{aligned}
             b_B(u, w) &= \sum_{F \subset \Gamma} \int_F
               \frac{|\boldsymbol{\beta} \cdot \mathbf{n}|
               - \boldsymbol{\beta} \cdot \mathbf{n}}{2}\, (u - g)\, w
               \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the boundary.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        flux = ufl.dot(self._velocity, ufl.FacetNormal(domain))
        inflow = 0.5 * (abs(flux) - flux)
        form = ufl.inner(inflow * (u - self._value), w)
        return form * domain.ds(*self._markers)


class UpwindFlux(Residual):
    r"""The upwind flux of advection in conservative form on the interior facets.

    The advective flux through a facet takes the value of the cell upstream of
    it, :eq:`dg-upwind-flux`. Sum it with
    :class:`~sumfem.models.ConservativeAdvection`; on the boundary,
    :class:`~sumfem.models.Outflow` where the flow leaves and a
    :class:`~sumfem.models.BoundaryFlux` of the inflow
    :math:`-\boldsymbol{\beta} \cdot \mathbf{n}\, g` where it enters. With the
    test function one, the facet terms cancel, so the advected quantity is
    conserved for any velocity, e.g. a drift that is not divergence free. For a
    divergence-free velocity, the sum equals that of the convective form with
    :class:`InteriorUpwinding` and :class:`InflowBoundary`, and so it does for
    a discrete flow with :class:`DivergenceCorrection`.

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
        r"""The flux of the upstream value through the interior facets.

        With the notation of :eq:`dg-interior-upwinding`,

        .. math::
           :label: dg-upwind-flux

           \begin{aligned}
             b_I^c(u, w) &= \sum_F \int_F
               \left( \{\boldsymbol{\beta}\} \cdot \mathbf{n}\, \{u\}
               + \frac{|\{\boldsymbol{\beta}\} \cdot \mathbf{n}|}{2}\, [\![u]\!]
               \right) [\![w]\!] \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the interior facets.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        flux = ufl.dot(ufl.avg(self._velocity), ufl.FacetNormal(domain)("+"))
        upwind = flux * ufl.avg(u) + 0.5 * abs(flux) * ufl.jump(u)
        return ufl.inner(upwind, ufl.jump(w)) * domain.dS()


class TwoPointFlux(Residual):
    r"""The two-point fluxes of the diffusion of piecewise constants.

    For piecewise constants, the gradients vanish, so the diffusion acts only
    on the facets: the two-point fluxes of finite volumes,
    :eq:`dg-two-point-flux`, with harmonic weights where the diffusivity jumps
    (`Eymard, Gallouët and Herbin (2000)
    <https://doi.org/10.1016/S1570-8659(00)07005-8>`_). They are consistent
    where the segment between the centroids of the two cells of a facet is
    orthogonal to it; elsewhere, add :class:`NonOrthogonalCorrection`. The
    boundary has no diffusive flux without :class:`TwoPointDirichlet`. The
    cells are simplices.

    Args:
        name: Name of the model.
        field: The field ``u``, piecewise constant on simplices.
        diffusivity: The scalar diffusivity ``kappa``.
    """

    _field: Field
    """The field."""
    _diffusivity: ufl.core.expr.Expr
    """The diffusivity."""

    def __init__(
        self, name: str, field: Field, diffusivity: ufl.core.expr.Expr | float
    ):
        super().__init__(name)
        self._field = field
        self._diffusivity = as_expr(diffusivity)

    def residual(self) -> ufl.Form:
        r"""The fluxes between the centroids of the cells of each interior facet.

        On a simplex, the centroid of a cell :math:`K` lies at the distance
        :math:`\delta_K` from its facet :math:`F`, and

        .. math::
           :label: dg-two-point-flux

           \begin{aligned}
             \delta_K &= \frac{d}{d + 1}\, \frac{|K|}{|F|}, \\
             T &= \frac{1}{\delta_{K^+} / \kappa^+ + \delta_{K^-} / \kappa^-}, \\
             a^0(u, w) &= \sum_F \int_F T\, [\![u]\!]\, [\![w]\!] \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the interior facets.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        kappa = self._diffusivity
        d = domain.topological_dimension
        delta = d / (d + 1) * ufl.CellVolume(domain) / ufl.FacetArea(domain)
        T = 1 / (delta("+") / kappa("+") + delta("-") / kappa("-"))
        return ufl.inner(T * ufl.jump(u), ufl.jump(w)) * domain.dS()


class TwoPointDirichlet(Residual):
    r"""The two-point flux of piecewise constants to a boundary value.

    The flux from the centroid of a cell to the value on its facets of the
    boundary, :eq:`dg-two-point-dirichlet`, as :class:`TwoPointFlux` has
    between the centroids of two cells.

    Args:
        name: Name of the model.
        field: The field ``u``, piecewise constant on simplices.
        diffusivity: The scalar diffusivity ``kappa``.
        value: The boundary value ``g``.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
    """

    _field: Field
    """The field."""
    _diffusivity: ufl.core.expr.Expr
    """The diffusivity."""
    _value: ufl.core.expr.Expr
    """The boundary value."""
    _markers: tuple[str, ...]
    """Facet markers of the boundary."""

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
        r"""The fluxes from the centroids to the boundary value.

        With the distance :math:`\delta_K` of :eq:`dg-two-point-flux` and the
        boundary value :math:`g`,

        .. math::
           :label: dg-two-point-dirichlet

           \begin{aligned}
             a^0_\Gamma(u, w) &= \sum_{F \subset \Gamma} \int_F
               \frac{\kappa}{\delta_K}\, (u - g)\, w \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the boundary.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        d = domain.topological_dimension
        delta = d / (d + 1) * ufl.CellVolume(domain) / ufl.FacetArea(domain)
        boundary = ufl.inner(self._diffusivity / delta * (u - self._value), w)
        return boundary * domain.ds(*self._markers)


class NonOrthogonalCorrection(Residual):
    r"""The flux along the facets that two-point fluxes miss on non-orthogonal meshes.

    The over-relaxed correction :eq:`dg-non-orthogonal-correction` of Jasak
    (PhD thesis, Imperial College London, 1996) splits the normal into the
    direction between the centroids of the two cells of a facet, which
    :class:`TwoPointFlux` takes, and a remainder along the facet, whose flux it
    takes with a cell gradient of the field, e.g. of
    :class:`LeastSquaresMisfit` (Eqs. (3)-(4) of `Darwish, Mangani and
    Moukalled (2017) <https://doi.org/10.1080/10407790.2017.1330060>`_). On
    meshes whose facets are orthogonal to the segments between the centroids,
    e.g. crossed meshes of squares, it vanishes.

    Args:
        name: Name of the model.
        field: The field ``u``, piecewise constant on simplices.
        gradient: The gradient ``G`` of the field, piecewise constant.
        diffusivity: The scalar diffusivity ``kappa``.
        centroids: The centroids of the cells, e.g. a known coefficient of
            piecewise constant vectors set to the spatial coordinate.
    """

    _field: Field
    """The field."""
    _gradient: Field
    """The gradient of the field."""
    _diffusivity: ufl.core.expr.Expr
    """The diffusivity."""
    _centroids: ufl.core.expr.Expr
    """The centroids of the cells."""

    def __init__(
        self,
        name: str,
        field: Field,
        gradient: Field,
        diffusivity: ufl.core.expr.Expr | float,
        centroids: ufl.core.expr.Expr,
    ):
        super().__init__(name)
        self._field = field
        self._gradient = gradient
        self._diffusivity = as_expr(diffusivity)
        self._centroids = centroids

    def residual(self) -> ufl.Form:
        r"""The flux of the gradient along the interior facets.

        With the centroids :math:`\mathbf{c}^\pm` of the two cells of a facet,
        :math:`T` and :math:`\delta` of :eq:`dg-two-point-flux`, and the
        gradient :math:`\mathbf{G}`, both parts take the diffusivity of the
        two-point flux, :math:`\kappa_T`:

        .. math::
           :label: dg-non-orthogonal-correction

           \begin{aligned}
             \mathbf{d} &= \mathbf{c}^- - \mathbf{c}^+, \\
             \mathbf{k} &= \mathbf{n}
               - \frac{\mathbf{d}}{\mathbf{d} \cdot \mathbf{n}}, \\
             \kappa_T &= T\, (\delta_{K^+} + \delta_{K^-}), \\
             c(\mathbf{G}, w) &= -\sum_F \int_F
               \kappa_T\, \mathbf{k} \cdot \{\mathbf{G}\}\, [\![w]\!]
               \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the interior facets.
        """
        w, G, domain = self._field.v, self._gradient, self._field.domain
        c, kappa = self._centroids, self._diffusivity
        n = ufl.FacetNormal(domain)
        between = c("-") - c("+")
        k = n("+") - between / ufl.dot(between, n("+"))
        d = domain.topological_dimension
        delta = d / (d + 1) * ufl.CellVolume(domain) / ufl.FacetArea(domain)
        kappa_T = (delta("+") + delta("-")) / (
            delta("+") / kappa("+") + delta("-") / kappa("-")
        )
        flux = kappa_T * ufl.dot(ufl.avg(G), k)
        return -ufl.inner(flux, ufl.jump(w)) * domain.dS()


class NonOrthogonalDirichletCorrection(Residual):
    r"""The correction of :class:`TwoPointDirichlet` on non-orthogonal boundary facets.

    The correction of :class:`NonOrthogonalCorrection` on a facet of the
    boundary, :eq:`dg-non-orthogonal-dirichlet-correction`, where the
    facet's point takes the place of the other centroid
    (Eqs. (24)-(25) of `Darwish, Mangani and Moukalled (2017)
    <https://doi.org/10.1080/10407790.2017.1330060>`_).

    Args:
        name: Name of the model.
        field: The field ``u``, piecewise constant on simplices.
        gradient: The gradient ``G`` of the field, piecewise constant.
        diffusivity: The scalar diffusivity ``kappa``.
        centroids: The centroids of the cells.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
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
    """Facet markers of the boundary."""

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
        r"""The flux of the gradient along the boundary facets.

        With the point :math:`\mathbf{x}` of a facet of the boundary
        :math:`\Gamma` and the centroid :math:`\mathbf{c}` of its cell,

        .. math::
           :label: dg-non-orthogonal-dirichlet-correction

           \begin{aligned}
             \mathbf{k}_\Gamma &= \mathbf{n} - \frac{\mathbf{x} - \mathbf{c}}
               {(\mathbf{x} - \mathbf{c}) \cdot \mathbf{n}}, \\
             c_\Gamma(\mathbf{G}, w) &= -\sum_{F \subset \Gamma} \int_F
               \kappa\, \mathbf{k}_\Gamma \cdot \mathbf{G}\, w \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the boundary.
        """
        w, G, domain = self._field.v, self._gradient, self._field.domain
        c = self._centroids
        x, n = ufl.SpatialCoordinate(domain), ufl.FacetNormal(domain)
        k = n - (x - c) / ufl.dot(x - c, n)
        boundary = -ufl.inner(self._diffusivity * ufl.dot(G, k), w)
        return boundary * domain.ds(*self._markers)


class LeastSquaresMisfit(Functional):
    r"""The misfit of a gradient of piecewise constants to the neighbouring values.

    The gradient of each cell fits the differences of the field to the cells
    across its facets by least squares, :eq:`dg-least-squares-misfit`, so it
    is exact for linear functions
    on any mesh. Its variation in the gradient alone,
    ``to_residual([gradient])``, gives the equations of the gradient, the
    normal equations of the fit, with the field held. Each cell needs
    neighbours in as many independent directions as the dimension; on the
    boundary, :class:`LeastSquaresDirichletMisfit` and
    :class:`LeastSquaresNeumannMisfit` add them.

    Args:
        name: Name of the functional.
        gradient: The gradient ``G``, piecewise constant.
        field: The field ``u``, piecewise constant.
        centroids: The centroids of the cells, see
            :class:`NonOrthogonalCorrection`.
    """

    _gradient: Field
    """The gradient."""
    _field: Field
    """The field."""
    _centroids: ufl.core.expr.Expr
    """The centroids of the cells."""

    def __init__(
        self,
        name: str,
        gradient: Field,
        field: Field,
        centroids: ufl.core.expr.Expr,
    ):
        super().__init__(name)
        self._gradient = gradient
        self._field = field
        self._centroids = centroids

    def functional(self) -> ufl.Form:
        r"""The misfits to the neighbours, summed over all cells.

        With the centroids :math:`\mathbf{c}_K` and :math:`\mathbf{c}_L` of
        the cells on either side of a facet, and the terms of each facet
        averaged over it,

        .. math::
           :label: dg-least-squares-misfit

           \begin{aligned}
             J(\mathbf{G}, u) &= \sum_K \sum_{L}
               \frac{\left( \mathbf{G}_K \cdot (\mathbf{c}_L - \mathbf{c}_K)
               - (u_L - u_K) \right)^2}{2\, |\mathbf{c}_L - \mathbf{c}_K|^2}.
           \end{aligned}

        Returns:
            The form over the interior facets.
        """
        G, u, domain = self._gradient, self._field, self._gradient.domain
        c, area = self._centroids, ufl.FacetArea(domain)
        between = c("-") - c("+")
        difference = u("-") - u("+")
        plus = ufl.dot(G("+"), between) - difference
        minus = ufl.dot(G("-"), between) - difference
        squared = ufl.inner(plus, plus) + ufl.inner(minus, minus)
        interior = squared / (2 * ufl.dot(between, between) * area("+"))
        return interior * domain.dS()


class LeastSquaresDirichletMisfit(Functional):
    r"""The misfit of a gradient of piecewise constants to a boundary value.

    The term of :class:`LeastSquaresMisfit` of a facet of the boundary,
    :eq:`dg-least-squares-dirichlet-misfit`, with the value at the facet's
    point in the place of the neighbour.

    Args:
        name: Name of the functional.
        gradient: The gradient ``G``, piecewise constant.
        field: The field ``u``, piecewise constant.
        centroids: The centroids of the cells.
        value: The boundary value ``g``.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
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
    """Facet markers of the boundary."""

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
        r"""The misfits to the boundary value.

        With the point :math:`\mathbf{x}` of a facet of the boundary
        :math:`\Gamma`, the centroid :math:`\mathbf{c}_K` of its cell and the
        value :math:`g`,

        .. math::
           :label: dg-least-squares-dirichlet-misfit

           \begin{aligned}
             J_\Gamma(\mathbf{G}, u) &= \sum_{F \subset \Gamma}
               \frac{\left( \mathbf{G}_K \cdot (\mathbf{x} - \mathbf{c}_K)
               - (g - u_K) \right)^2}{2\, |\mathbf{x} - \mathbf{c}_K|^2}.
           \end{aligned}

        Returns:
            The form over the boundary.
        """
        G, u, domain = self._gradient, self._field, self._gradient.domain
        x, area = ufl.SpatialCoordinate(domain), ufl.FacetArea(domain)
        to_boundary = x - self._centroids
        misfit = ufl.dot(G, to_boundary) - (self._value - u)
        squared = ufl.inner(misfit, misfit)
        boundary = squared / (2 * ufl.dot(to_boundary, to_boundary) * area)
        return boundary * domain.ds(*self._markers)


class LeastSquaresNeumannMisfit(Functional):
    r"""The misfit of a gradient of piecewise constants to a zero normal derivative.

    The term of :class:`LeastSquaresMisfit` of a facet of a boundary where
    the field has no normal derivative, e.g. a wall without flux,
    :eq:`dg-least-squares-neumann-misfit`.

    Args:
        name: Name of the functional.
        gradient: The gradient ``G``, piecewise constant.
        markers: Facet markers of the boundary ``Gamma_N``. Empty for the
            whole boundary.
    """

    _gradient: Field
    """The gradient."""
    _markers: tuple[str, ...]
    """Facet markers of the boundary."""

    def __init__(self, name: str, gradient: Field, markers: tuple[str, ...] = ()):
        super().__init__(name)
        self._gradient = gradient
        self._markers = tuple(markers)

    def functional(self) -> ufl.Form:
        r"""The normal derivatives of the gradient on the boundary.

        With the outward normal :math:`\mathbf{n}` of a facet of the boundary
        :math:`\Gamma_N`,

        .. math::
           :label: dg-least-squares-neumann-misfit

           \begin{aligned}
             J_N(\mathbf{G}) &= \sum_{F \subset \Gamma_N}
               \frac{(\mathbf{n} \cdot \mathbf{G}_K)^2}{2}.
           \end{aligned}

        Returns:
            The form over the boundary.
        """
        G, domain = self._gradient, self._gradient.domain
        n, area = ufl.FacetNormal(domain), ufl.FacetArea(domain)
        normal = ufl.dot(G, n)
        wall = ufl.inner(normal, normal) / (2 * area)
        return wall * domain.ds(*self._markers)


class NormalVelocityJump(Residual):
    r"""The jump of the normal component of a velocity across the interior facets.

    The jumps :eq:`dg-normal-velocity-jump` vanish for a velocity of
    continuous normal component; for one that jumps,
    e.g. the gradient of a pressure of continuous elements, see
    :class:`DivergenceCorrection`.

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
        r"""The jumps times the average of the field and the test function.

        With the jump :math:`[\![\boldsymbol{\beta}]\!] \cdot \mathbf{n} =
        \boldsymbol{\beta}^+ \cdot \mathbf{n}^+ + \boldsymbol{\beta}^- \cdot
        \mathbf{n}^-`,

        .. math::
           :label: dg-normal-velocity-jump

           \begin{aligned}
             j(u, w) &= \sum_F \int_F [\![\boldsymbol{\beta}]\!] \cdot \mathbf{n}\,
               \{u\, w\} \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the interior facets.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        # Not ufl.jump(beta, n), which is a vector for a constant velocity
        normal = ufl.dot(self._velocity, ufl.FacetNormal(domain))
        jump = normal("+") + normal("-")
        return jump * ufl.avg(ufl.inner(u, w)) * domain.dS()


class DivergenceCorrection(ResidualSum):
    r"""The source of a discrete flow that is not free of divergence, removed.

    A discrete velocity :math:`\boldsymbol{\beta}`, e.g. of Taylor-Hood
    elements or the gradient of a Darcy pressure, has divergence in the cells
    and, if discontinuous, jumps of its normal component across the facets.
    With them, the conservative form of advection, the cells' term of
    :class:`~sumfem.models.ConservativeAdvection` with :class:`UpwindFlux`,
    :class:`~sumfem.models.Outflow` and the inflow
    :math:`-\boldsymbol{\beta} \cdot \mathbf{n}\, g`, has a source: by
    summation by parts over the cells, it is the convective form of
    :class:`~sumfem.models.ConvectiveAdvection`, :class:`InteriorUpwinding`
    and :class:`InflowBoundary` plus

    .. math::
       :label: dg-divergence-correction

       \begin{aligned}
         s(u, w) &= \sum_K \int_K u\, \nabla \cdot \boldsymbol{\beta}\, w
           \,\mathrm{d}x - j(u, w),
       \end{aligned}

    with :math:`j` of :eq:`dg-normal-velocity-jump`, where the boundary
    without these terms has :math:`\boldsymbol{\beta} \cdot \mathbf{n} = 0`.
    By this source, a uniform field is not a solution of the conservative
    form, and piles up where the discrete flow converges. The sum removes it,
    so that the conservative form becomes the convective one, which keeps a
    uniform field uniform for any velocity and degree; the field is then
    conserved up to the divergence of the discrete flow, which vanishes as it
    converges. It is the sum of:

    - ``"<name>_cells"``: the divergence in the cells, a
      :class:`~sumfem.models.Source` of :math:`u \nabla \cdot \boldsymbol{\beta}`,
      unless it vanishes, e.g. for a piecewise constant velocity;
    - ``"<name>_facets"``: the jumps, :class:`NormalVelocityJump`.

    Of a drift that also has a physical divergence, e.g. by migration, the
    conservative form of the whole drift keeps that divergence, and this sum
    removes the flow's alone.

    Args:
        name: Name of the sum, and prefix of its summands' names.
        field: The field ``u``, of a discontinuous element.
        velocity: The discrete velocity ``beta`` of the flow.
    """

    def __init__(
        self,
        name: str,
        field: Field,
        velocity: ufl.core.expr.Expr | npt.ArrayLike,
    ):
        beta = as_expr(velocity)
        cells = Source(f"{name}_cells", field, field * ufl.div(beta))
        facets = NormalVelocityJump(f"{name}_facets", field, beta)
        # Without divergence in the cells, e.g. of a piecewise constant
        # velocity, the cells have no term
        vanishes = expand_derivatives(cells.residual()).empty()
        super().__init__([facets] if vanishes else [cells, facets], name=name)
