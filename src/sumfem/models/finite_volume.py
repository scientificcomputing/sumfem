"""Finite volume terms of piecewise constants.

For a field of piecewise constants on simplices, the gradients in the cells
vanish, so the diffusion acts through the facets alone: the two-point fluxes
between the centroids of the cells, corrected on non-orthogonal meshes with
a gradient of each cell that fits the neighbouring values by least squares.
The advection takes the upwinding of :mod:`sumfem.models.dg`, which holds for
any degree. The tutorial on discretizing advection-dominated problems with
discontinuous coefficients derives them.
"""

from __future__ import annotations

import ufl
from ufl.domain import extract_unique_domain

from sumfem.symbolic import Domain, Field, Functional, as_expr

from .boundary import BoundaryFlux, BoundaryMisfit
from .dg import InteriorFlux

__all__ = [
    "LeastSquaresDirichletMisfit",
    "LeastSquaresMisfit",
    "LeastSquaresNeumannMisfit",
    "NonOrthogonalCorrection",
    "NonOrthogonalDirichletCorrection",
    "TwoPointDirichlet",
    "TwoPointFlux",
    "centroid_to_facet_distance",
    "transmissibility",
]


def centroid_to_facet_distance(domain: Domain) -> ufl.core.expr.Expr:
    r"""The distance from the centroid of a simplex to its facet.

    The centroid of a simplex :math:`K` of dimension :math:`d` lies at
    :math:`1 / (d + 1)` of the height :math:`h` of :math:`K` over its facet
    :math:`F`, and :math:`|K| = h\, |F| / d`, so

    .. math::
       :label: fv-centroid-to-facet-distance

       \begin{aligned}
         \delta_K &= \frac{h}{d + 1} = \frac{d}{d + 1}\, \frac{|K|}{|F|}.
       \end{aligned}

    Args:
        domain: The domain, of simplices.

    Returns:
        The distance, on each side of a facet.
    """
    d = domain.topological_dimension
    return d / (d + 1) * ufl.CellVolume(domain) / ufl.FacetArea(domain)


def transmissibility(
    domain: Domain, diffusivity: ufl.core.expr.Expr | float
) -> ufl.core.expr.Expr:
    r"""The transmissibility of an interior facet between two centroids.

    The diffusivities :math:`\kappa^\pm` of the two cells of the facet, in
    series over the distances :math:`\delta_{K^\pm}` of
    :eq:`fv-centroid-to-facet-distance` from their centroids,

    .. math::
       :label: fv-transmissibility

       \begin{aligned}
         T &= \frac{1}{\delta_{K^+} / \kappa^+ + \delta_{K^-} / \kappa^-}.
       \end{aligned}

    Args:
        domain: The domain, of simplices.
        diffusivity: The scalar diffusivity ``kappa``.

    Returns:
        The transmissibility of each interior facet.
    """
    delta, kappa = centroid_to_facet_distance(domain), as_expr(diffusivity)
    return 1 / (delta("+") / kappa("+") + delta("-") / kappa("-"))


class TwoPointFlux(InteriorFlux):
    r"""The two-point fluxes of the diffusion of piecewise constants.

    For piecewise constants, the gradients vanish, so the diffusion acts only
    on the facets: the two-point fluxes of finite volumes, with harmonic
    weights where the diffusivity jumps (`Eymard, Gallouët and Herbin (2000)
    <https://doi.org/10.1016/S1570-8659(00)07005-8>`_). With the
    transmissibility :math:`T` of :eq:`fv-transmissibility`, the flux of
    :eq:`dg-interior-flux` is

    .. math::
       :label: fv-two-point-flux

       \begin{aligned}
         \hat{F} &= T\, [\![u]\!].
       \end{aligned}

    They are consistent where the segment between the centroids of the two
    cells of a facet is orthogonal to it; elsewhere, add
    :class:`NonOrthogonalCorrection`. The boundary has no diffusive flux
    without :class:`TwoPointDirichlet`. The cells are simplices.

    Args:
        name: Name of the model.
        field: The field ``u``, piecewise constant on simplices.
        diffusivity: The scalar diffusivity ``kappa``.
    """

    def __init__(
        self, name: str, field: Field, diffusivity: ufl.core.expr.Expr | float
    ):
        T = transmissibility(field.domain, diffusivity)
        super().__init__(name, field, T * ufl.jump(field))


class TwoPointDirichlet(BoundaryFlux):
    r"""The two-point flux of piecewise constants to a boundary value.

    The flux from the centroid of a cell to the value :math:`g` on its
    facets of the boundary, as :class:`TwoPointFlux` has between the
    centroids of two cells: with the distance :math:`\delta_K` of
    :eq:`fv-centroid-to-facet-distance`, the inflow of
    :class:`~sumfem.models.BoundaryFlux` is

    .. math::
       :label: fv-two-point-dirichlet

       \begin{aligned}
         q &= -\frac{\kappa}{\delta_K}\, (u - g).
       \end{aligned}

    Args:
        name: Name of the model.
        field: The field ``u``, piecewise constant on simplices.
        diffusivity: The scalar diffusivity ``kappa``.
        value: The boundary value ``g``.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
    """

    def __init__(
        self,
        name: str,
        field: Field,
        diffusivity: ufl.core.expr.Expr | float,
        value: ufl.core.expr.Expr | float,
        markers: tuple[str, ...] = (),
    ):
        delta = centroid_to_facet_distance(field.domain)
        inflow = -as_expr(diffusivity) / delta * (field - as_expr(value))
        super().__init__(name, field, inflow, markers)


class NonOrthogonalCorrection(InteriorFlux):
    r"""The flux along the facets that two-point fluxes miss on non-orthogonal meshes.

    The over-relaxed correction of Jasak (PhD thesis, Imperial College
    London, 1996) splits the normal into the direction between the centroids
    :math:`\mathbf{c}^\pm` of the two cells of a facet, which
    :class:`TwoPointFlux` takes, and a remainder along the facet, whose flux
    it takes with a cell gradient :math:`\mathbf{G}` of the field, e.g. of
    :class:`LeastSquaresMisfit` (Eqs. (3)-(4) of `Darwish, Mangani and
    Moukalled (2017) <https://doi.org/10.1080/10407790.2017.1330060>`_). Both
    parts take the diffusivity of the two-point flux, :math:`\kappa_T`, with
    :math:`T` of :eq:`fv-transmissibility` and :math:`\delta` of
    :eq:`fv-centroid-to-facet-distance`, so the flux of
    :eq:`dg-interior-flux` is

    .. math::
       :label: fv-non-orthogonal-correction

       \begin{aligned}
         \mathbf{d} &= \mathbf{c}^- - \mathbf{c}^+, \\
         \mathbf{k} &= \mathbf{n}
           - \frac{\mathbf{d}}{\mathbf{d} \cdot \mathbf{n}}, \\
         \kappa_T &= T\, (\delta_{K^+} + \delta_{K^-}), \\
         \hat{F} &= -\kappa_T\, \mathbf{k} \cdot \{\mathbf{G}\}.
       \end{aligned}

    On meshes whose facets are orthogonal to the segments between the
    centroids, e.g. crossed meshes of squares, it vanishes.

    Args:
        name: Name of the model.
        field: The field ``u``, piecewise constant on simplices.
        gradient: The gradient ``G`` of the field, piecewise constant: a
            field of vectors, or a vector of the fields of its components.
        diffusivity: The scalar diffusivity ``kappa``.
        centroids: The centroids of the cells, e.g. a known coefficient of
            piecewise constant vectors set to the spatial coordinate.
    """

    def __init__(
        self,
        name: str,
        field: Field,
        gradient: ufl.core.expr.Expr,
        diffusivity: ufl.core.expr.Expr | float,
        centroids: ufl.core.expr.Expr,
    ):
        domain, c = field.domain, centroids
        n = ufl.FacetNormal(domain)("+")
        between = c("-") - c("+")
        k = n - between / ufl.dot(between, n)
        delta = centroid_to_facet_distance(domain)
        kappa_T = transmissibility(domain, diffusivity) * (delta("+") + delta("-"))
        flux = -kappa_T * ufl.dot(ufl.avg(gradient), k)
        super().__init__(name, field, flux)


class NonOrthogonalDirichletCorrection(BoundaryFlux):
    r"""The correction of :class:`TwoPointDirichlet` on non-orthogonal boundary facets.

    The correction of :class:`NonOrthogonalCorrection` on a facet of the
    boundary, where the facet's point :math:`\mathbf{x}` takes the place of
    the other centroid (Eqs. (24)-(25) of `Darwish, Mangani and Moukalled
    (2017) <https://doi.org/10.1080/10407790.2017.1330060>`_): with the
    centroid :math:`\mathbf{c}` of the facet's cell, the inflow of
    :class:`~sumfem.models.BoundaryFlux` is

    .. math::
       :label: fv-non-orthogonal-dirichlet-correction

       \begin{aligned}
         \mathbf{k}_\Gamma &= \mathbf{n} - \frac{\mathbf{x} - \mathbf{c}}
           {(\mathbf{x} - \mathbf{c}) \cdot \mathbf{n}}, \\
         q &= \kappa\, \mathbf{k}_\Gamma \cdot \mathbf{G}.
       \end{aligned}

    Args:
        name: Name of the model.
        field: The field ``u``, piecewise constant on simplices.
        gradient: The gradient ``G`` of the field, piecewise constant: a
            field of vectors, or a vector of the fields of its components.
        diffusivity: The scalar diffusivity ``kappa``.
        centroids: The centroids of the cells.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
    """

    def __init__(
        self,
        name: str,
        field: Field,
        gradient: ufl.core.expr.Expr,
        diffusivity: ufl.core.expr.Expr | float,
        centroids: ufl.core.expr.Expr,
        markers: tuple[str, ...] = (),
    ):
        domain = field.domain
        x, n = ufl.SpatialCoordinate(domain), ufl.FacetNormal(domain)
        to_boundary = x - centroids
        k = n - to_boundary / ufl.dot(to_boundary, n)
        inflow = as_expr(diffusivity) * ufl.dot(gradient, k)
        super().__init__(name, field, inflow, markers)


class LeastSquaresMisfit(Functional):
    r"""The misfit of a gradient of piecewise constants to the neighbouring values.

    The gradient of each cell fits the differences of the field to the cells
    across its facets by least squares, :eq:`fv-least-squares-misfit`, so it
    is exact for linear functions on any mesh. Its variation in the gradient
    alone, ``to_residual([gradient])``, gives the equations of the gradient,
    the normal equations of the fit, with the field held. Each cell needs
    neighbours in as many independent directions as the dimension; on the
    boundary, :class:`~sumfem.models.BoundaryMisfit` adds them, e.g.
    :class:`LeastSquaresDirichletMisfit` and :class:`LeastSquaresNeumannMisfit`.

    Args:
        name: Name of the functional.
        gradient: The gradient ``G``, piecewise constant: a field of
            vectors, or a vector of the fields of its components.
        field: The field ``u``, piecewise constant.
        centroids: The centroids of the cells, see
            :class:`NonOrthogonalCorrection`.
    """

    _gradient: ufl.core.expr.Expr
    """The gradient."""
    _field: Field
    """The field."""
    _centroids: ufl.core.expr.Expr
    """The centroids of the cells."""

    def __init__(
        self,
        name: str,
        gradient: ufl.core.expr.Expr,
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
           :label: fv-least-squares-misfit

           \begin{aligned}
             J(\mathbf{G}, u) &= \sum_K \sum_{L}
               \frac{\left( \mathbf{G}_K \cdot (\mathbf{c}_L - \mathbf{c}_K)
               - (u_L - u_K) \right)^2}{2\, |\mathbf{c}_L - \mathbf{c}_K|^2}.
           \end{aligned}

        Returns:
            The form over the interior facets.
        """
        G, u, domain = self._gradient, self._field, self._field.domain
        c, area = self._centroids, ufl.FacetArea(domain)
        between = c("-") - c("+")
        difference = u("-") - u("+")
        plus = ufl.dot(G("+"), between) - difference
        minus = ufl.dot(G("-"), between) - difference
        squared = ufl.inner(plus, plus) + ufl.inner(minus, minus)
        interior = squared / (2 * ufl.dot(between, between) * area("+"))
        return interior * domain.dS()


class LeastSquaresDirichletMisfit(BoundaryMisfit):
    r"""The misfit of a gradient of piecewise constants to a boundary value.

    The boundary value :math:`g` at the facet's point :math:`\mathbf{x}`
    takes the place of the neighbour of :eq:`fv-least-squares-misfit`, with
    the centroid :math:`\mathbf{c}_K` of the facet's cell: the misfit and the
    weight of :class:`~sumfem.models.BoundaryMisfit`, averaged over each
    facet :math:`F`, are

    .. math::
       :label: fv-least-squares-dirichlet-misfit

       \begin{aligned}
         e &= \mathbf{G}_K \cdot (\mathbf{x} - \mathbf{c}_K) - (g - u_K), \\
         w &= \frac{1}{|\mathbf{x} - \mathbf{c}_K|^2\, |F|}.
       \end{aligned}

    Args:
        name: Name of the functional.
        gradient: The gradient ``G``, piecewise constant: a field of
            vectors, or a vector of the fields of its components.
        field: The field ``u``, piecewise constant.
        centroids: The centroids of the cells.
        value: The boundary value ``g``.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
    """

    def __init__(
        self,
        name: str,
        gradient: ufl.core.expr.Expr,
        field: Field,
        centroids: ufl.core.expr.Expr,
        value: ufl.core.expr.Expr | float,
        markers: tuple[str, ...] = (),
    ):
        domain = field.domain
        to_boundary = ufl.SpatialCoordinate(domain) - centroids
        misfit = ufl.dot(gradient, to_boundary) - (as_expr(value) - field)
        area = ufl.FacetArea(domain)
        weight = 1 / (ufl.dot(to_boundary, to_boundary) * area)
        super().__init__(name, misfit, weight, markers)


class LeastSquaresNeumannMisfit(BoundaryMisfit):
    r"""The misfit of a gradient of piecewise constants to a zero normal derivative.

    On a boundary where the field has no normal derivative, e.g. a wall
    without flux, the misfit and the weight of
    :class:`~sumfem.models.BoundaryMisfit`, with the outward normal
    :math:`\mathbf{n}` and averaged over each facet :math:`F`, are

    .. math::
       :label: fv-least-squares-neumann-misfit

       \begin{aligned}
         e &= \mathbf{n} \cdot \mathbf{G}_K, \\
         w &= \frac{1}{|F|}.
       \end{aligned}

    Args:
        name: Name of the functional.
        gradient: The gradient ``G``, piecewise constant: a field of
            vectors, or a vector of the fields of its components.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
    """

    def __init__(
        self,
        name: str,
        gradient: ufl.core.expr.Expr,
        markers: tuple[str, ...] = (),
    ):
        domain = extract_unique_domain(gradient)
        normal = ufl.dot(gradient, ufl.FacetNormal(domain))
        super().__init__(name, normal, 1 / ufl.FacetArea(domain), markers)
