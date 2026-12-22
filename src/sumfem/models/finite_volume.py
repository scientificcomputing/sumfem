"""Finite volume terms of piecewise constants.

For a field of piecewise constants on simplices, the gradients in the cells
vanish, so the diffusion acts through the facets alone: the two-point fluxes
between the centroids of the cells, corrected on non-orthogonal meshes with
a gradient of each cell that fits the neighbouring values by least squares.
Hybrid finite volumes take a second unknown on each facet instead, whose
cell gradients need no correction and no fit.
"""

from __future__ import annotations

import ufl
from ufl.domain import extract_unique_domain

from sumfem.error_handling import ComponentError
from sumfem.symbolic import (
    Domain,
    Field,
    Functional,
    ResidualSum,
    as_expr,
    check_discontinuous,
)

from .boundary import BoundaryFlux, BoundaryMisfit
from .dg import InteriorFlux
from .diffusion import Diffusion

__all__ = [
    "HybridDiffusion",
    "HybridStabilization",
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
    London, 1996), Eqs. (3)-(4) of `Darwish, Mangani and Moukalled (2017)
    <https://doi.org/10.1080/10407790.2017.1330060>`_. :class:`TwoPointFlux`
    takes the flux along the segment between the centroids
    :math:`\mathbf{c}^\pm`; this model adds the remainder along the facet,
    with a cell gradient :math:`\mathbf{G}`, e.g. of
    :class:`LeastSquaresMisfit`. With :math:`T` of :eq:`fv-transmissibility`
    and :math:`\delta` of :eq:`fv-centroid-to-facet-distance`, the flux of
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

    It vanishes where the facets are orthogonal to the segments between the
    centroids.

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

    The gradient of each cell fits the differences of the field to its
    neighbours by least squares, :eq:`fv-least-squares-misfit`, and is exact
    for linear functions.

    - ``to_residual([gradient])`` gives the equations of the gradient, the
      normal equations of the fit, with the field held.
    - Each cell needs neighbours in as many independent directions as the
      dimension. On the boundary, add them with
      :class:`LeastSquaresDirichletMisfit` or
      :class:`LeastSquaresNeumannMisfit`.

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
         \theta &= \frac{1}{|\mathbf{x} - \mathbf{c}_K|^2\, |F|}.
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
    r"""The misfit of a gradient of piecewise constants to a normal derivative.

    On a boundary where the field has a known normal derivative :math:`g`,
    e.g. zero where the diffusion has no flux, the misfit and the weight of
    :class:`~sumfem.models.BoundaryMisfit`, with the outward normal
    :math:`\mathbf{n}` and averaged over each facet :math:`F`, are

    .. math::
       :label: fv-least-squares-neumann-misfit

       \begin{aligned}
         e &= \mathbf{n} \cdot \mathbf{G}_K - g, \\
         \theta &= \frac{1}{|F|}.
       \end{aligned}

    Args:
        name: Name of the functional.
        gradient: The gradient ``G``, piecewise constant: a field of
            vectors, or a vector of the fields of its components.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
        derivative: The normal derivative :math:`g` on the boundary, e.g. of
            a balance of fluxes. Zero by default.
    """

    def __init__(
        self,
        name: str,
        gradient: ufl.core.expr.Expr,
        markers: tuple[str, ...] = (),
        derivative: ufl.core.expr.Expr | float = 0.0,
    ):
        domain = extract_unique_domain(gradient)
        misfit = ufl.dot(gradient, ufl.FacetNormal(domain)) - derivative
        super().__init__(name, misfit, 1 / ufl.FacetArea(domain), markers)


def _check_facet_field(field: Field) -> None:
    """Check that the facet unknowns of a hybrid scheme are Crouzeix-Raviart.

    Args:
        field: The field of the facet unknowns.

    Raises:
        ComponentError: If its element is not Crouzeix-Raviart of degree one.
    """
    element = field.ufl_element()
    family = getattr(element, "family_name", None)
    if family != "CR" or element.embedded_superdegree != 1:
        raise ComponentError(
            f"The facet unknowns '{field.name}' need the Crouzeix-Raviart "
            f"element of degree one, ('CR', 1), got {element}."
        )


class HybridStabilization(Functional):
    r"""The stabilization of hybrid finite volumes, with one unknown per facet.

    The SUSHI scheme of `Eymard, Gallouët and Herbin (2010)
    <https://doi.org/10.1093/imanum/drn084>`_ has an unknown :math:`u_K` in
    each cell and :math:`\lambda_F` on each facet. On a simplex :math:`K`, its
    cell gradient and the remainders of its facets :math:`F` are, with the
    outward normals :math:`\mathbf{n}_{KF}`, the centroid
    :math:`\mathbf{c}_K` and the centers :math:`\mathbf{x}_F` of the facets,

    .. math::
       :label: fv-hybrid-gradient

       \begin{aligned}
         \nabla_K u &= \frac{1}{|K|} \sum_{F \subset \partial K}
           |F|\, (\lambda_F - u_K)\, \mathbf{n}_{KF}, \\
         R_{KF} &= \lambda_F - u_K - \nabla_K u \cdot (\mathbf{x}_F - \mathbf{c}_K).
       \end{aligned}

    Take :math:`\lambda` of the Crouzeix-Raviart element of degree one,
    linear in each cell, with the value :math:`\lambda_F` at the center of
    each facet. The normals of a cell sum to zero when weighted by the
    areas of its facets, and the divergence theorem integrates the
    gradient of a linear function exactly, so :math:`\nabla_K u` is the
    gradient of :math:`\lambda` on :math:`K`. As :math:`\lambda` is linear on
    :math:`K`, every remainder of :math:`K` is the same,

    .. math::
       :label: fv-hybrid-remainder

       \begin{aligned}
         R_{KF} &= \lambda_K(\mathbf{c}_K) - u_K
           = \lambda_K + \nabla \lambda_K \cdot (\mathbf{c}_K - \mathbf{x})
           - u_K,
       \end{aligned}

    where :math:`\lambda_K` is :math:`\lambda` on :math:`K`, and
    :math:`\mathbf{x}` any point. The stabilization of SUSHI weights the
    squares of the remainders by the areas of the facets over their
    distances :math:`\delta_K` of :eq:`fv-centroid-to-facet-distance` from the
    centroid. With :math:`\alpha` positive and constant in each cell, the
    functional is

    .. math::
       :label: fv-hybrid-stabilization

       \begin{aligned}
         J(u, \lambda) &= \frac{1}{2} \sum_K \sum_{F \subset \partial K}
           \int_F \frac{\alpha\, \kappa_K}{\delta_K}
           \left( \lambda_K(\mathbf{c}_K) - u_K \right)^2 \mathrm{d}s.
       \end{aligned}

    ``to_residual([u, lambda])`` gives its variation in both unknowns. The
    cell's equation then balances the fluxes from the cell to its facets.
    :class:`HybridDiffusion` sums it with the diffusion of the facet
    unknowns. The scheme is exact for linear functions: their remainders
    vanish. The cells are simplices.

    With :math:`\alpha = 1`, :math:`J` is the stabilization of SUSHI. SUSHI
    scales each remainder by :math:`\sqrt{d} / \delta_K` and integrates over
    the cone from the centroid to the facet, of volume
    :math:`|F|\, \delta_K / d`. A constant :math:`\alpha_S` in place of
    :math:`\sqrt{d}` corresponds to :math:`\alpha = \alpha_S^2 / d`. SUSHI
    takes a larger constant on distorted meshes to keep the solution
    positive, at the cost of a larger error. SUSHI also takes :math:`\kappa`
    constant in each cell; for a :math:`\kappa` that varies inside a cell,
    :math:`J` differs from its stabilization.

    Args:
        name: Name of the functional.
        field: The cell unknowns ``u``, piecewise constant on simplices.
        facet_field: The facet unknowns ``lambda``, of the Crouzeix-Raviart
            element of degree one.
        diffusivity: The scalar diffusivity ``kappa``, constant in each cell
            for SUSHI.
        stabilization: The stabilization ``alpha``, positive and constant in
            each cell; one for SUSHI.

    Raises:
        ComponentError: If ``field`` is not piecewise constant, ``facet_field``
            not Crouzeix-Raviart of degree one, the two fields not scalar or
            not on the same domain, or ``diffusivity`` or ``stabilization`` not
            scalar.
    """

    _field: Field
    """The cell unknowns."""
    _facet_field: Field
    """The facet unknowns."""
    _diffusivity: ufl.core.expr.Expr
    """The diffusivity."""
    _stabilization: ufl.core.expr.Expr
    """The constant of the stabilization."""

    def __init__(
        self,
        name: str,
        field: Field,
        facet_field: Field,
        diffusivity: ufl.core.expr.Expr | float,
        stabilization: ufl.core.expr.Expr | float = 1.0,
    ):
        super().__init__(name)
        check_discontinuous(field, "The cell unknowns", max_degree=0)
        _check_facet_field(facet_field)
        if facet_field.domain is not field.domain:
            raise ComponentError(
                f"The cell unknowns '{field.name}' and the facet unknowns "
                f"'{facet_field.name}' of '{name}' need the same domain."
            )
        self._field = field
        self._facet_field = facet_field
        self._diffusivity = as_expr(diffusivity)
        self._stabilization = as_expr(stabilization)
        for what, value in (
            ("cell unknowns", field),
            ("facet unknowns", facet_field),
            ("diffusivity", self._diffusivity),
            ("stabilization", self._stabilization),
        ):
            if value.ufl_shape != ():
                raise ComponentError(
                    f"The {what} of '{name}' need to be scalar, got the shape "
                    f"{value.ufl_shape}."
                )

    def functional(self) -> ufl.Form:
        """The weighted squares of the remainders, :eq:`fv-hybrid-stabilization`.

        Returns:
            The form over the interior and the boundary facets, each interior
            facet with the terms of both its cells.
        """
        u, lam, domain = self._field, self._facet_field, self._field.domain
        x = ufl.SpatialCoordinate(domain)
        centroids, delta = domain.centroids, centroid_to_facet_distance(domain)
        weight = self._stabilization * self._diffusivity / delta
        remainder = lam + ufl.dot(ufl.grad(lam), centroids - x) - u
        squared = weight * remainder**2 / 2
        return (squared("+") + squared("-")) * domain.dS() + squared * domain.ds()


class HybridDiffusion(ResidualSum):
    r"""The diffusion of hybrid finite volumes, with one unknown per facet.

    The SUSHI scheme of `Eymard, Gallouët and Herbin (2010)
    <https://doi.org/10.1093/imanum/drn084>`_, with the facet unknowns of the
    Crouzeix-Raviart element of degree one, :class:`HybridStabilization`. Its
    weak form is the variation of

    .. math::
       :label: fv-hybrid-diffusion

       \begin{aligned}
         E(u, \lambda) &= \frac{1}{2} \int_\Omega \kappa\,
           |\nabla \lambda|^2 \,\mathrm{d}x + J(u, \lambda)
       \end{aligned}

    in both unknowns, with :math:`J` of :eq:`fv-hybrid-stabilization`: the
    sum of ``"<name>_facets"``, a :class:`~sumfem.models.Diffusion` of the
    facet unknowns, and ``"<name>_stabilization"``. The gradient of the facet
    unknowns in each cell is exact for linear functions on any mesh of
    simplices, so the scheme needs no non-orthogonal correction.

    A cell unknown enters :math:`E` only through the remainder of its own
    cell. In pure diffusion with a source :math:`f` constant in each cell,
    the equation of the cell gives its remainder, and the equations of the
    facets are then those of the Crouzeix-Raviart element for any
    :math:`\alpha`, as :math:`\int_K \mu\, \mathrm{d}x = |K|\,
    \mu(\mathbf{c}_K)` for a linear :math:`\mu`:

    .. math::
       :label: fv-hybrid-crouzeix-raviart

       \begin{aligned}
         \int_\Omega \kappa\, \nabla \lambda \cdot \nabla \mu \,\mathrm{d}x
           &= \int_\Omega f \mu \,\mathrm{d}x, \\
         u_K &= \lambda_K(\mathbf{c}_K) + \frac{|K|\, f_K}{W_K}, \\
         W_K &= \sum_{F \subset \partial K}
           \frac{\alpha\, \kappa_K\, |F|}{\delta_K}.
       \end{aligned}

    The constant :math:`\alpha` thus only sets how closely the cell unknowns
    follow :math:`\lambda` at the centroids. It matters where storage,
    reaction or advection act on the cell unknowns, which replace
    :math:`f_K` by :math:`f_K` minus their terms. With the stabilization
    :math:`\alpha_K^*` in each cell, the scheme is the hybridized mixed method
    of the lowest-order Raviart-Thomas element: its cell unknowns are the
    mixed method's, and its facet unknowns the multipliers. With the dimension
    :math:`d`,

    .. math::
       :label: fv-hybrid-raviart-thomas

       \begin{aligned}
         \alpha_K^* &= \frac{d^2 |K|^2}{M_K}
           \left( \sum_{F \subset \partial K} \frac{|F|}{\delta_K} \right)^{-1}, \\
         M_K &= \int_K |\mathbf{x} - \mathbf{c}_K|^2 \,\mathrm{d}x, \\
         \boldsymbol\sigma &= -\kappa_K \nabla \lambda_K
           + \frac{f_K}{d} (\mathbf{x} - \mathbf{c}_K),
       \end{aligned}

    where :math:`\boldsymbol\sigma` is the mixed flux on :math:`K`, as in
    `Marini (1985) <https://doi.org/10.1137/0722029>`_. `Droniou (2014,
    Sec. 4) <https://doi.org/10.1142/S0218202514400041>`_ presents this
    family of schemes, the hybrid mimetic mixed methods, in eqs. (4.7)-(4.9).

    The boundary has no diffusive flux by default. A boundary value is a
    :class:`~sumfem.symbolic.DirichletBC` of the facet unknowns, and a
    prescribed diffusive flux a :class:`~sumfem.models.BoundaryFlux` of them.

    Args:
        name: Name of the sum, and prefix of its summands' names.
        field: The cell unknowns ``u``, piecewise constant on simplices.
        facet_field: The facet unknowns ``lambda``, of the Crouzeix-Raviart
            element of degree one.
        diffusivity: The scalar diffusivity ``kappa``, constant in each cell
            for SUSHI.
        stabilization: The stabilization ``alpha`` of
            :eq:`fv-hybrid-stabilization`, positive and constant in each cell;
            one for SUSHI, :math:`\alpha_K^*` of :eq:`fv-hybrid-raviart-thomas`
            for the mixed method.

    Raises:
        ComponentError: If ``field`` is not piecewise constant, ``facet_field``
            not Crouzeix-Raviart of degree one, the two fields not scalar or
            not on the same domain, or ``diffusivity`` or ``stabilization`` not
            scalar.
    """

    def __init__(
        self,
        name: str,
        field: Field,
        facet_field: Field,
        diffusivity: ufl.core.expr.Expr | float,
        stabilization: ufl.core.expr.Expr | float = 1.0,
    ):
        stabilizing = HybridStabilization(
            f"{name}_stabilization", field, facet_field, diffusivity, stabilization
        )
        super().__init__(
            [
                Diffusion(f"{name}_facets", facet_field, as_expr(diffusivity)),
                stabilizing.to_residual([field, facet_field]),
            ],
            name=name,
        )
