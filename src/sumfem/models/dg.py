"""Facet terms of discontinuous Galerkin discretizations.

Interior penalties and Nitsche's terms of a viscous flux, upwinding of
advection, and the correction of advection by a discrete flow with
divergence, for discontinuous fields and H(div) velocities.
"""

from __future__ import annotations

import numpy.typing as npt
import ufl

from sumfem.symbolic import Field, Residual, ResidualSum, as_expr
from sumfem.symbolic.expressions import expand_form_derivatives

from .boundary import BoundaryFlux
from .diffusion import Source
from .operators import (
    ViscousFlux,
    adjoint_flux,
    diffusivity_weight,
    facet_size,
    normal_outer,
    restricted,
    upwind_weight,
    weighted_average,
)

__all__ = [
    "DivergenceCorrection",
    "InflowBoundary",
    "InteriorConsistency",
    "InteriorFlux",
    "InteriorPenalty",
    "InteriorSymmetry",
    "InteriorUpwinding",
    "NitscheConsistency",
    "NitscheDirichlet",
    "NitschePenalty",
    "NitscheSymmetry",
    "NormalVelocityJump",
    "UpwindFlux",
    "WeightedInteriorPenalty",
]


def _diffusive_flux(diffusivity: ufl.core.expr.Expr) -> ViscousFlux:
    """Create the viscous flux of a scalar diffusivity.

    Args:
        diffusivity: The scalar diffusivity ``kappa``.

    Returns:
        The flux ``F(u, grad_u) = kappa grad_u``.
    """
    return lambda u, grad_u: diffusivity * grad_u


class InteriorPenalty(Residual):
    r"""The penalty of the jumps of a field on the interior facets.

    The penalty :eq:`dg-interior-penalty` weights the jumps with a coefficient
    of the facets over the size of the cells, from :func:`facet_size`.

    Args:
        name: Name of the model.
        field: The field ``u``, of a discontinuous element.
        coefficient: The coefficient ``gamma``, an expression of the interior
            facets, e.g. the average of the diffusivity.
        penalty: The penalty constant ``alpha``, e.g. ten times the square of
            the degree.
    """

    _field: Field
    """The field."""
    _coefficient: ufl.core.expr.Expr
    """The coefficient of the facets."""
    _penalty: ufl.core.expr.Expr
    """The penalty constant."""

    def __init__(
        self,
        name: str,
        field: Field,
        coefficient: ufl.core.expr.Expr | float,
        penalty: ufl.core.expr.Expr | float,
    ):
        super().__init__(name)
        self._field = field
        self._coefficient = as_expr(coefficient)
        self._penalty = as_expr(penalty)

    def residual(self) -> ufl.Form:
        r"""The penalty of the jumps.

        With the jump :math:`[\![q]\!] = q^+ - q^-` across an interior facet
        :math:`F` between the cells :math:`K^\pm`, the coefficient
        :math:`\gamma`, the penalty constant :math:`\alpha` and the sizes
        :eq:`facet-size` of the cells,

        .. math::
           :label: dg-interior-penalty

           \begin{aligned}
             h_F &= \frac{|K^+| + |K^-|}{2 |F|}, \\
             p_I(u, w) &= \sum_F \int_F
               \frac{\alpha \gamma}{h_F}\, [\![u]\!]\, [\![w]\!] \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the interior facets.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        h = ufl.avg(facet_size(domain))
        penalty = self._penalty * self._coefficient / h * ufl.jump(u)
        return ufl.inner(penalty, ufl.jump(w)) * domain.dS()


class InteriorConsistency(Residual):
    r"""The averaged viscous flux of a field against the jumps of its test function.

    The term :eq:`dg-interior-consistency` comes from integrating the
    divergence of the viscous flux by parts in each cell, as in `Houston and
    Sime (2018) <https://doi.org/10.1137/17M1129751>`_. The flux is averaged
    by :func:`weighted_average`.

    Args:
        name: Name of the model.
        field: The field ``u``, of a discontinuous or an H(div) element.
        flux: The viscous flux ``F(u, grad_u)``, e.g.
            :meth:`~sumfem.models.Diffusion.viscous_flux`.
        weight: The weight ``omega`` of the ``"+"`` side in the average.
    """

    _field: Field
    """The field."""
    _flux: ViscousFlux
    """The viscous flux."""
    _weight: ufl.core.expr.Expr
    """The weight of the ``"+"`` side."""

    def __init__(
        self,
        name: str,
        field: Field,
        flux: ViscousFlux,
        weight: ufl.core.expr.Expr | float = 0.5,
    ):
        super().__init__(name)
        self._field = field
        self._flux = flux
        self._weight = as_expr(weight)

    def residual(self) -> ufl.Form:
        r"""The averaged flux of the field against the jumps of the test function.

        With the normal :math:`\mathbf{n}` out of the ``"+"`` side of an
        interior facet and the average :eq:`dg-weighted-average`,

        .. math::
           :label: dg-interior-consistency

           \begin{aligned}
             c_I(u, w) &= -\sum_F \int_F
               \{\mathbf{F}(u, \nabla u)\}_\omega :
               ([\![w]\!] \otimes \mathbf{n}) \,\mathrm{d}s,
           \end{aligned}

        where :math:`[\![w]\!] \otimes \mathbf{n} = [\![w]\!]\, \mathbf{n}`
        for a scalar :math:`w`.

        Returns:
            The form over the interior facets.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        n = ufl.FacetNormal(domain)("+")
        flux = weighted_average(self._flux(u, ufl.grad(u)), self._weight)
        jump = restricted(w, "+") - restricted(w, "-")
        return -ufl.inner(flux, normal_outer(jump, n)) * domain.dS()


class InteriorSymmetry(InteriorConsistency):
    r"""The jumps of a quantity against the averaged adjoint flux of a test function.

    The term :eq:`dg-interior-symmetry` of `Houston and Sime (2018)
    <https://doi.org/10.1137/17M1129751>`_. The jumped quantity defaults to
    the field. Another quantity, e.g. an expression of other fields, puts its
    jumps into the equation of the field.

    Args:
        name: Name of the model.
        field: The field whose test function ``w`` the average takes.
        flux: The viscous flux ``F(u, grad_u)``, whose homogeneity tensor the
            term takes.
        weight: The weight ``omega`` of the ``"+"`` side in the average.
        quantity: The jumped quantity ``q``. Defaults to the field.
    """

    _quantity: ufl.core.expr.Expr
    """The jumped quantity."""

    def __init__(
        self,
        name: str,
        field: Field,
        flux: ViscousFlux,
        weight: ufl.core.expr.Expr | float = 0.5,
        quantity: ufl.core.expr.Expr | None = None,
    ):
        super().__init__(name, field, flux, weight)
        self._quantity = field if quantity is None else as_expr(quantity)

    def residual(self) -> ufl.Form:
        r"""The jumps of the quantity against the averaged adjoint flux.

        With the adjoint flux :eq:`adjoint-flux` at the quantity,

        .. math::
           :label: dg-interior-symmetry

           \begin{aligned}
             s_I(q, w) &= -\sum_F \int_F
               \{\mathbb{G}(q, \nabla q)^\top \nabla w\}_\omega :
               ([\![q]\!] \otimes \mathbf{n}) \,\mathrm{d}s.
           \end{aligned}

        For a flux :math:`\mathbb{G} \nabla u` whose tensor is symmetric and
        independent of :math:`u`, e.g. :math:`\kappa \nabla u`,
        :math:`s_I(u, w) = c_I(w, u)`.

        Returns:
            The form over the interior facets.
        """
        q, w, domain = self._quantity, self._field.v, self._field.domain
        n = ufl.FacetNormal(domain)("+")
        flux = weighted_average(adjoint_flux(self._flux, q, w), self._weight)
        jump = restricted(q, "+") - restricted(q, "-")
        return -ufl.inner(flux, normal_outer(jump, n)) * domain.dS()


class WeightedInteriorPenalty(ResidualSum):
    r"""The weighted interior penalty of diffusion on the interior facets.

    For a field of a discontinuous element and a diffusivity that may jump
    between cells, each side of a facet takes the weight of the diffusivity
    of the other, as in `Burman and Zunino (2006)
    <https://doi.org/10.1137/050634736>`_ and `Ern, Stephansen and Zunino
    (2009) <https://doi.org/10.1093/imanum/drm050>`_. The weight of the
    ``"+"`` side is :eq:`diffusivity-weight`, from :func:`diffusivity_weight`,
    and the coefficient of the penalty is half the harmonic mean of the
    diffusivities,

    .. math::
       :label: dg-penalty-coefficient

       \begin{aligned}
         \gamma &= \kappa^+ \omega = \frac{\kappa^+ \kappa^-}{\kappa^+ + \kappa^-}.
       \end{aligned}

    Where the diffusivity is continuous, the terms are the symmetric interior
    penalty method. The model is the sum

    .. math::
       :label: dg-weighted-interior-penalty

       \begin{aligned}
         a_I(u, w) &= p_I(u, w) + c_I(u, w) + s_I(u, w)
       \end{aligned}

    of ``"<name>_penalty"``, :class:`InteriorPenalty`,
    :eq:`dg-interior-penalty`, ``"<name>_consistency"``,
    :class:`InteriorConsistency`, :eq:`dg-interior-consistency`, and
    ``"<name>_symmetry"``, :class:`InteriorSymmetry`,
    :eq:`dg-interior-symmetry`. The terms need the diffusivity of each side,
    and no orientation of the facets. Sum the model with
    :class:`~sumfem.models.Diffusion` for the cells and
    :class:`NitscheDirichlet` on the boundary. For piecewise constants, use
    :class:`~sumfem.models.TwoPointFlux` instead.

    For a velocity of an H(div) element, only the tangential jumps remain,
    and the pressure in the flux of :class:`~sumfem.models.Stokes` adds
    nothing.

    Args:
        name: Name of the sum, and prefix of its summands' names.
        field: The field ``u``, of a discontinuous or an H(div) element.
        diffusivity: The scalar diffusivity ``kappa`` of the weights and the
            penalty.
        penalty: The penalty constant ``alpha``, e.g. ten times the square of
            the degree.
        flux: The viscous flux ``F(u, grad_u)``, e.g.
            :meth:`~sumfem.models.Stokes.viscous_flux` with the viscosity as
            the diffusivity. Defaults to ``kappa grad_u``.
    """

    def __init__(
        self,
        name: str,
        field: Field,
        diffusivity: ufl.core.expr.Expr | float,
        penalty: ufl.core.expr.Expr | float,
        flux: ViscousFlux | None = None,
    ):
        kappa = as_expr(diffusivity)
        weight = diffusivity_weight(kappa)
        coefficient = restricted(kappa, "+") * weight
        if flux is None:
            flux = _diffusive_flux(kappa)
        super().__init__(
            [
                InteriorPenalty(f"{name}_penalty", field, coefficient, penalty),
                InteriorConsistency(f"{name}_consistency", field, flux, weight),
                InteriorSymmetry(f"{name}_symmetry", field, flux, weight),
            ],
            name=name,
        )


class NitschePenalty(Residual):
    r"""The penalty of the difference of a field from a boundary value.

    The penalty :eq:`dg-nitsche-penalty` weights the difference with the
    diffusivity over the size of the cell, from :func:`facet_size`.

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
        r"""The penalty of the difference from the boundary value.

        With the boundary value :math:`g`, the penalty constant
        :math:`\alpha` and the size :math:`h_F = |K| / |F|` :eq:`facet-size`
        of the cell :math:`K` of a boundary facet :math:`F`,

        .. math::
           :label: dg-nitsche-penalty

           \begin{aligned}
             p_B(u, w) &= \sum_{F \subset \Gamma} \int_F
               \frac{\alpha \kappa}{h_F}\, (u - g)\, w \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the boundary.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        h = facet_size(domain)
        penalty = self._penalty * self._diffusivity / h * (u - self._value)
        return ufl.inner(penalty, w) * domain.ds(*self._markers)


class NitscheConsistency(Residual):
    r"""The viscous flux of a field out of the boundary against its test function.

    The term :eq:`dg-nitsche-consistency` is the boundary term of the
    divergence of the viscous flux integrated by parts.

    Args:
        name: Name of the model.
        field: The field ``u``.
        flux: The viscous flux ``F(u, grad_u)``, e.g.
            :meth:`~sumfem.models.Diffusion.viscous_flux`.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
    """

    _field: Field
    """The field."""
    _flux: ViscousFlux
    """The viscous flux."""
    _markers: tuple[str, ...]
    """Facet markers of the boundary."""

    def __init__(
        self,
        name: str,
        field: Field,
        flux: ViscousFlux,
        markers: tuple[str, ...] = (),
    ):
        super().__init__(name)
        self._field = field
        self._flux = flux
        self._markers = tuple(markers)

    def residual(self) -> ufl.Form:
        r"""The flux of the field out of the boundary against the test function.

        With the outward normal :math:`\mathbf{n}`,

        .. math::
           :label: dg-nitsche-consistency

           \begin{aligned}
             c_B(u, w) &= -\sum_{F \subset \Gamma} \int_F
               \mathbf{F}(u, \nabla u) : (w \otimes \mathbf{n}) \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the boundary.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        n = ufl.FacetNormal(domain)
        flux = self._flux(u, ufl.grad(u))
        return -ufl.inner(flux, normal_outer(w, n)) * domain.ds(*self._markers)


class NitscheSymmetry(NitscheConsistency):
    r"""A quantity less its boundary value against the adjoint flux of a test function.

    The term :eq:`dg-nitsche-symmetry` of `Houston and Sime (2018)
    <https://doi.org/10.1137/17M1129751>`_. The quantity defaults to the
    field. Another quantity, e.g. an expression of other fields, puts its
    boundary value into the equation of the field.

    Args:
        name: Name of the model.
        field: The field whose test function ``w`` the flux takes.
        flux: The viscous flux ``F(u, grad_u)``, whose homogeneity tensor the
            term takes.
        value: The boundary value ``g`` of the quantity.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
        quantity: The quantity ``q``. Defaults to the field.
    """

    _value: ufl.core.expr.Expr
    """The boundary value of the quantity."""
    _quantity: ufl.core.expr.Expr
    """The quantity."""

    def __init__(
        self,
        name: str,
        field: Field,
        flux: ViscousFlux,
        value: ufl.core.expr.Expr | float,
        markers: tuple[str, ...] = (),
        quantity: ufl.core.expr.Expr | None = None,
    ):
        super().__init__(name, field, flux, markers)
        self._value = as_expr(value)
        self._quantity = field if quantity is None else as_expr(quantity)

    def residual(self) -> ufl.Form:
        r"""The quantity less its boundary value against the adjoint flux.

        With the adjoint flux :eq:`adjoint-flux` at the boundary value
        :math:`g`,

        .. math::
           :label: dg-nitsche-symmetry

           \begin{aligned}
             s_B(q, w) &= -\sum_{F \subset \Gamma} \int_F
               \mathbb{G}(g, \nabla q)^\top \nabla w :
               ((q - g) \otimes \mathbf{n}) \,\mathrm{d}s.
           \end{aligned}

        For a flux :math:`\mathbb{G} \nabla u` whose tensor is symmetric and
        independent of :math:`u`, :math:`s_B(u, w) = c_B(w, u - g)`.

        Returns:
            The form over the boundary.
        """
        q, g = self._quantity, self._value
        w, domain = self._field.v, self._field.domain
        n = ufl.FacetNormal(domain)
        flux = adjoint_flux(self._flux, q, w, g)
        return -ufl.inner(flux, normal_outer(q - g, n)) * domain.ds(*self._markers)


class NitscheDirichlet(ResidualSum):
    r"""A boundary value of diffusion by Nitsche's method.

    The terms of `Nitsche (1971) <https://doi.org/10.1007/BF02995904>`_, the
    sum

    .. math::
       :label: dg-nitsche-dirichlet

       \begin{aligned}
         a_B(u, w) &= p_B(u, w) + c_B(u, w) + s_B(u, w)
       \end{aligned}

    of ``"<name>_penalty"``, :class:`NitschePenalty`,
    :eq:`dg-nitsche-penalty`, ``"<name>_consistency"``,
    :class:`NitscheConsistency`, :eq:`dg-nitsche-consistency`, and
    ``"<name>_symmetry"``, :class:`NitscheSymmetry`,
    :eq:`dg-nitsche-symmetry`. Sum the model with
    :class:`~sumfem.models.Diffusion` and, for a discontinuous field,
    :class:`WeightedInteriorPenalty`. Other boundaries have no diffusive
    flux.

    For a velocity of an H(div) element, set the normal component on the
    degrees of freedom instead.

    Args:
        name: Name of the sum, and prefix of its summands' names.
        field: The field ``u``.
        diffusivity: The scalar diffusivity ``kappa`` of the penalty.
        value: The boundary value ``g``.
        penalty: The penalty constant ``alpha``.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
        flux: The viscous flux ``F(u, grad_u)``, e.g.
            :meth:`~sumfem.models.Stokes.viscous_flux` with the viscosity as
            the diffusivity. Defaults to ``kappa grad_u``.
    """

    def __init__(
        self,
        name: str,
        field: Field,
        diffusivity: ufl.core.expr.Expr | float,
        value: ufl.core.expr.Expr | float,
        penalty: ufl.core.expr.Expr | float,
        markers: tuple[str, ...] = (),
        flux: ViscousFlux | None = None,
    ):
        if flux is None:
            flux = _diffusive_flux(as_expr(diffusivity))
        super().__init__(
            [
                NitschePenalty(
                    f"{name}_penalty", field, diffusivity, value, penalty, markers
                ),
                NitscheConsistency(f"{name}_consistency", field, flux, markers),
                NitscheSymmetry(f"{name}_symmetry", field, flux, value, markers),
            ],
            name=name,
        )


class InteriorUpwinding(Residual):
    r"""Upwinding of advection in convective form on the interior facets.

    The jumps of the field against the downstream value of the test
    function, :eq:`dg-interior-upwinding`: a centered term and a
    least-squares penalty of the jumps, which in terms of fluxes is upwinding
    (Section 2.3 of `Di Pietro and Ern (2012)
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
        r"""The jumps of the field against the downstream test function.

        With the normal :math:`\mathbf{n}` out of the ``"+"`` side, the normal
        velocity :math:`b = \{\boldsymbol{\beta}\} \cdot \mathbf{n}`, its
        upwind weight :eq:`upwind-weight`, the average
        :math:`\{q\} = \frac{1}{2} (q^+ + q^-)` and the weighted average
        :eq:`dg-weighted-average`,

        .. math::
           :label: dg-interior-upwinding

           \begin{aligned}
             b_I(u, w) &= -\sum_F \int_F b\, [\![u]\!]\,
               \{w\}_{1 - \omega_\uparrow} \,\mathrm{d}s \\
             &= \sum_F \int_F \frac{|b|}{2}\, [\![u]\!]\, [\![w]\!]
               - b\, [\![u]\!]\, \{w\} \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the interior facets.
        """
        u, w, domain = self._field, self._field.v, self._field.domain
        b = ufl.dot(ufl.avg(self._velocity), ufl.FacetNormal(domain)("+"))
        downstream = weighted_average(w, 1 - upwind_weight(b))
        return -ufl.inner(b * ufl.jump(u), downstream) * domain.dS()


class InflowBoundary(BoundaryFlux):
    r"""The boundary value where the flow enters, for the convective form.

    The upwinding of :class:`InteriorUpwinding` with the boundary value
    :math:`g` as the value outside the domain. With the outward normal
    :math:`\mathbf{n}`, the normal velocity
    :math:`b = \boldsymbol{\beta} \cdot \mathbf{n}` and the upwind weight
    :math:`\omega_\uparrow` :eq:`upwind-weight` of the inside, the inflow of
    :class:`~sumfem.models.BoundaryFlux` is

    .. math::
       :label: dg-inflow-boundary

       \begin{aligned}
         q &= b\, (1 - \omega_\uparrow)\, (u - g)
           = -\frac{|b| - b}{2}\, (u - g).
       \end{aligned}

    Where the flow leaves, it vanishes.

    Args:
        name: Name of the model.
        field: The field ``u``.
        velocity: The velocity ``beta``.
        value: The boundary value ``g``.
        markers: Facet markers of the boundary ``Gamma``. Empty for the whole
            boundary.
    """

    def __init__(
        self,
        name: str,
        field: Field,
        velocity: ufl.core.expr.Expr | npt.ArrayLike,
        value: ufl.core.expr.Expr | float,
        markers: tuple[str, ...] = (),
    ):
        b = ufl.dot(as_expr(velocity), ufl.FacetNormal(field.domain))
        inflow = b * (1 - upwind_weight(b)) * (field - as_expr(value))
        super().__init__(name, field, inflow, markers)


class InteriorFlux(Residual):
    r"""A numerical flux of a discontinuous field through the interior facets.

    The flux exchanges the field between the two cells of each interior
    facet, :eq:`dg-interior-flux`. With the test function one, the terms of
    each facet cancel, so the field is conserved.

    Args:
        name: Name of the model.
        field: The field ``u``, of a discontinuous element.
        flux: The flux through each interior facet, along the normal out of
            its ``"+"`` side, of the field's shape.

    Raises:
        ValueError: If the flux has another shape than the field.
    """

    _field: Field
    """The field."""
    _flux: ufl.core.expr.Expr
    """The flux through the interior facets."""

    def __init__(
        self,
        name: str,
        field: Field,
        flux: ufl.core.expr.Expr | npt.ArrayLike,
    ):
        super().__init__(name)
        self._field = field
        self._flux = as_expr(flux)
        if self._flux.ufl_shape != field.ufl_shape:
            raise ValueError(
                f"The flux of {name!r} has the shape {self._flux.ufl_shape}, "
                f"but {field.name!r} has {field.ufl_shape}."
            )

    def residual(self) -> ufl.Form:
        r"""The flux times the jump of the test function.

        With the flux :math:`\hat{F}` and the jump
        :math:`[\![w]\!] = w^+ - w^-` across each interior facet :math:`F`,

        .. math::
           :label: dg-interior-flux

           \begin{aligned}
             b(u, w) &= \sum_F \int_F \hat{F}\, [\![w]\!] \,\mathrm{d}s.
           \end{aligned}

        Returns:
            The form over the interior facets.
        """
        w, domain = self._field.v, self._field.domain
        return ufl.inner(self._flux, ufl.jump(w)) * domain.dS()


class UpwindFlux(InteriorFlux):
    r"""The upwind flux of advection in conservative form on the interior facets.

    The advective flux through a facet takes the value of the cell upstream
    of it. With the normal :math:`\mathbf{n}` out of the ``"+"`` side, the
    normal velocity :math:`b = \{\boldsymbol{\beta}\} \cdot \mathbf{n}`, its
    upwind weight :eq:`upwind-weight`, the weighted average
    :eq:`dg-weighted-average`, the average
    :math:`\{q\} = \frac{1}{2} (q^+ + q^-)` and the jump of
    :eq:`dg-interior-flux`, the flux is

    .. math::
       :label: dg-upwind-flux

       \begin{aligned}
         \hat{F} &= b\, \{u\}_{\omega_\uparrow}
           = b\, \{u\} + \frac{|b|}{2}\, [\![u]\!].
       \end{aligned}

    Sum it with :class:`~sumfem.models.ConservativeAdvection`; on the
    boundary, :class:`~sumfem.models.Outflow` where the flow leaves and a
    :class:`~sumfem.models.BoundaryFlux` of the inflow
    :math:`-\boldsymbol{\beta} \cdot \mathbf{n}\, g` where it enters. The
    advected quantity is conserved for any velocity, e.g. a drift that is not
    divergence free. For a divergence-free velocity, the sum equals that of
    the convective form with :class:`InteriorUpwinding` and
    :class:`InflowBoundary`, and so it does for a discrete flow with
    :class:`DivergenceCorrection`.

    Args:
        name: Name of the model.
        field: The field ``u``, of a discontinuous element.
        velocity: The velocity ``beta``.
    """

    def __init__(
        self,
        name: str,
        field: Field,
        velocity: ufl.core.expr.Expr | npt.ArrayLike,
    ):
        n = ufl.FacetNormal(field.domain)("+")
        b = ufl.dot(ufl.avg(as_expr(velocity)), n)
        super().__init__(name, field, b * weighted_average(field, upwind_weight(b)))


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
    elements or a Darcy pressure, has divergence in the cells and jumps of
    its normal component across the facets. In the conservative form of
    advection, :class:`~sumfem.models.ConservativeAdvection` with
    :class:`UpwindFlux`, they act as the source

    .. math::
       :label: dg-divergence-correction

       \begin{aligned}
         s(u, w) &= \sum_K \int_K u\, \nabla \cdot \boldsymbol{\beta}\, w
           \,\mathrm{d}x - j(u, w),
       \end{aligned}

    with :math:`j` of :eq:`dg-normal-velocity-jump`, so a uniform field piles
    up where the flow converges. Removing :math:`s` gives the convective
    form, which keeps a uniform field uniform. Boundaries without inflow or
    outflow terms need :math:`\boldsymbol{\beta} \cdot \mathbf{n} = 0`. It is
    the sum of:

    - ``"<name>_cells"``: a :class:`~sumfem.models.Source` of
      :math:`u \nabla \cdot \boldsymbol{\beta}`, left out where it vanishes;
    - ``"<name>_facets"``: the jumps, :class:`NormalVelocityJump`.

    Of a drift with a physical divergence, e.g. by migration, it removes the
    flow's divergence only.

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
        vanishes = expand_form_derivatives(cells.residual()).empty()
        super().__init__([facets] if vanishes else [cells, facets], name=name)
