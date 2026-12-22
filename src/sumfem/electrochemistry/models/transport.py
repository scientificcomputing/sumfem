"""Transport of ions by diffusion, migration and advection."""

from __future__ import annotations

import abc
import typing

import ufl

from sumfem.error_handling import ComponentError
from sumfem.models import (
    Accumulation,
    BoundaryFlux,
    DivergenceCorrection,
    HybridDiffusion,
    LeastSquaresDirichletMisfit,
    LeastSquaresMisfit,
    LeastSquaresNeumannMisfit,
    NitscheDirichlet,
    NonOrthogonalCorrection,
    NonOrthogonalDirichletCorrection,
    TwoPointDirichlet,
    TwoPointFlux,
    UpwindFlux,
    WeightedInteriorPenalty,
    upwind_weight,
)
from sumfem.symbolic import (
    Field,
    Functional,
    Residual,
    ResidualSum,
    as_expr,
    check_discontinuous,
)

from ..materials import Electrolyte, Ion, Region, check_transported

__all__ = [
    "NernstPlanck",
    "DiscontinuousNernstPlanck",
    "FiniteVolumeNernstPlanck",
    "HybridNernstPlanck",
    "IonTransport",
    "TransientNernstPlanck",
]


class IonTransport(Residual, abc.ABC):
    r"""The transport of one ion, the parent of its discretizations.

    A transport model writes the equation of one transported ion over regions
    filled with electrolyte. :class:`TransientNernstPlanck` adds the storage
    in each of these regions to any transport model, so that continuous,
    discontinuous and piecewise constant concentrations are transient alike.
    The subclasses are

    - :class:`NernstPlanck`, for a continuous concentration;
    - :class:`DiscontinuousNernstPlanck`, for a discontinuous concentration of
      degree one or higher;
    - :class:`FiniteVolumeNernstPlanck`, for a piecewise constant
      concentration;
    - :class:`HybridNernstPlanck`, for a piecewise constant concentration with
      an unknown on each facet.
    """

    @property
    @abc.abstractmethod
    def ion(self) -> Ion:
        """The transported ion."""

    @property
    @abc.abstractmethod
    def regions(self) -> tuple[Region, ...]:
        """The regions filled with electrolyte that the model covers."""

    @abc.abstractmethod
    def flux(self) -> ufl.core.expr.Expr:
        r"""The molar flux :math:`\mathbf{N}` of the ion."""


class NernstPlanck(IonTransport):
    r"""Nernst-Planck transport of one ion, :math:`-(\mathbf{N}, \nabla w)`.

    The molar flux of the ion of charge :math:`z` and concentration
    :math:`c` is

    .. math::
       :label: nernst-planck-flux

       \begin{aligned}
         \mathbf{N} &= -D_\text{eff} \nabla c
           - \frac{z F}{R T} D_\text{eff} c \nabla \phi + \mathbf{u} c,
       \end{aligned}

    with the electrolyte potential :math:`\phi`, the superficial velocity
    :math:`\mathbf{u}`, and the effective diffusivity :math:`D_\text{eff} =
    f D`. The diffusivity :math:`D` is the ion's. The correction factor
    :math:`f`, :attr:`~sumfem.electrochemistry.Region.transport`, takes the
    value of each region in its cells, by
    :meth:`~sumfem.symbolic.Domain.piecewise`. The second term is the
    migration of the ion, from the electrolyte's
    :meth:`~sumfem.electrochemistry.Electrolyte.migration_velocity`, which
    vanishes in a :class:`~sumfem.electrochemistry.SupportedElectrolyte`.
    For transient transport, see
    :class:`TransientNernstPlanck`, and for discontinuous concentrations,
    :class:`DiscontinuousNernstPlanck` and :class:`FiniteVolumeNernstPlanck`.

    Args:
        name: Name of the model.
        ion: The ion, one of the electrolyte's with a field.
        electrolyte: The electrolyte of the ion.
        potential: The electrolyte potential :math:`\phi`.
        regions: The regions filled with electrolyte, without overlap. The
            model acts in their cells. Defaults to the whole domain.
        velocity: The superficial velocity :math:`\mathbf{u}`. Defaults to
            zero, without advection.

    Raises:
        ValueError: If the ion is not in the electrolyte.
        TypeError: If the ion follows from electroneutrality.
        ComponentError: Without regions, or for the whole domain among
            other regions.

    Example:
        The transport of an ion through the pores of an electrode and free
        channels. Each :class:`~sumfem.electrochemistry.Region` holds the
        cell markers and the porosity of its cells, e.g. the pores of a
        :class:`~sumfem.models.PorousMedium`, see
        :meth:`~sumfem.electrochemistry.Region.from_medium`::

            pores = Region(("Electrode",), porosity=0.94)
            channels = Region(("Channels",))
            transport = NernstPlanck(
                "V2_transport", ion, electrolyte, phi, (pores, channels)
            )
    """

    _ion: Ion
    """The transported ion."""

    _electrolyte: Electrolyte
    """The electrolyte of the ion."""

    _potential: Field
    """The electrolyte potential."""

    _regions: tuple[Region, ...]
    """The regions filled with electrolyte."""

    _diffusivity: ufl.core.expr.Expr
    """The effective diffusivity, piecewise by region."""

    _velocity: ufl.core.expr.Expr
    """The superficial velocity, zero without advection."""

    def __init__(
        self,
        name: str,
        ion: Ion,
        electrolyte: Electrolyte,
        potential: Field,
        regions: typing.Sequence[Region] = (Region(),),
        velocity: ufl.core.expr.Expr | None = None,
    ):
        super().__init__(name)
        check_transported(ion, electrolyte)
        self._ion = ion
        self._electrolyte = electrolyte
        self._potential = potential
        self._regions = tuple(regions)
        self._diffusivity = _create_effective_diffusivity(
            ion, electrolyte, self._regions, cover=False
        )
        self._velocity = (
            ufl.zero(potential.domain.geometric_dimension)
            if velocity is None
            else as_expr(velocity)
        )

    @property
    def ion(self) -> Ion:
        """The transported ion."""
        return self._ion

    @property
    def regions(self) -> tuple[Region, ...]:
        """The regions filled with electrolyte."""
        return self._regions

    def diffusivity(self) -> ufl.core.expr.Expr:
        r"""The effective diffusivity :math:`D_\text{eff}`, piecewise by region."""
        return self._diffusivity

    def flux(self) -> ufl.core.expr.Expr:
        r"""The molar flux :math:`\mathbf{N}` of :eq:`nernst-planck-flux`."""
        e, s = self._electrolyte, self._ion
        c = s.field
        D = self._diffusivity
        migration = e.migration_velocity(s.name, D, self._potential)
        return -D * ufl.grad(c) + (migration + self._velocity) * c

    def residual(self) -> ufl.Form:
        r"""The weak form of the transport.

        With the test function :math:`w` of the concentration and the cells
        :math:`\Omega_m` of the regions,

        .. math::
           :label: nernst-planck-weak

           \begin{aligned}
             R(w) &= -\int_{\Omega_m} \mathbf{N} \cdot \nabla w \,\mathrm{d}x.
           \end{aligned}

        The boundary term of the integration by parts is left to boundary
        conditions and models, e.g. an :class:`~sumfem.models.Outflow`.

        Returns:
            The form over the cells of the regions.
        """
        c = self._ion.field
        # A region without markers is the whole domain, and then the only one
        if any(not region.markers for region in self._regions):
            dx = c.domain.dx()
        else:
            dx = c.domain.dx(*(m for region in self._regions for m in region.markers))
        return -ufl.inner(self.flux(), ufl.grad(c.v)) * dx


def _create_effective_diffusivity(
    ion: Ion,
    electrolyte: Electrolyte,
    regions: typing.Sequence[Region],
    cover: bool = True,
) -> ufl.core.expr.Expr:
    r"""Create the effective diffusivity of an ion, piecewise over the regions.

    Args:
        ion: The ion.
        electrolyte: The electrolyte of the ion.
        regions: The regions filled with electrolyte.
        cover: Whether the regions must cover the domain, as facet terms
            need the diffusivity in every cell.

    Returns:
        :math:`D_\text{eff} = f D`, with the correction factor :math:`f` of each region.
    """
    transport = ion.field.domain.piecewise(
        {region.markers: region.transport for region in regions}, cover=cover
    )
    return as_expr(transport * electrolyte.diffusivity(ion.name))


def _create_drift(
    ion: Ion,
    electrolyte: Electrolyte,
    potential: Field,
    diffusivity: ufl.core.expr.Expr,
    velocity: ufl.core.expr.Expr | None,
) -> ufl.core.expr.Expr:
    r"""Create the drift :math:`\boldsymbol{\beta}` of :eq:`nernst-planck-drift`.

    Args:
        ion: The ion.
        electrolyte: The electrolyte of the ion.
        potential: The electrolyte potential.
        diffusivity: The effective diffusivity.
        velocity: The superficial velocity, or ``None`` without flow.

    Returns:
        The drift.
    """
    drift = electrolyte.migration_velocity(ion.name, diffusivity, potential)
    return drift if velocity is None else drift + as_expr(velocity)


def _create_drift_models(
    name: str,
    ion: Ion,
    drift: ufl.core.expr.Expr,
    velocity: ufl.core.expr.Expr | None,
    inlet: tuple[str, ...],
    inlet_value: ufl.core.expr.Expr | None,
) -> ResidualSum | None:
    """Create the models of the drift of an ion on the facets.

    Args:
        name: Prefix of the models' names.
        ion: The ion, with a field of discontinuous elements.
        drift: The drift of the ion.
        velocity: The superficial velocity, or ``None`` without flow.
        inlet: Facet markers of the inlet. Empty for none.
        inlet_value: The concentration at the inlet, needed with an inlet.

    Returns:
        The sum of the upwind flux of the drift, with an inlet the upwind flux
        through it, and with a flow the correction of the divergence. ``None``
        for a drift that vanishes, e.g. without flow in a
        :class:`~sumfem.electrochemistry.SupportedElectrolyte`.
    """
    if isinstance(drift, ufl.constantvalue.Zero):
        return None
    c = ion.field
    models: list[Residual] = [UpwindFlux(f"{name}_drift", c, drift)]
    if inlet:
        assert inlet_value is not None
        b = ufl.dot(drift, ufl.FacetNormal(c.domain))
        omega = upwind_weight(b)
        upwind = b * (omega * c + (1 - omega) * inlet_value)
        models.append(BoundaryFlux(f"{name}_inflow", c, -upwind, inlet))
    if velocity is not None:
        models.append(DivergenceCorrection(f"{name}_divergence", c, velocity))
    return ResidualSum(models)


def _check_inlet(
    name: str,
    ion: Ion,
    inlet: tuple[str, ...],
    inlet_value: ufl.core.expr.Expr | float | None,
) -> ufl.core.expr.Expr | None:
    """Check that an inlet has a value, and return it as an expression.

    Args:
        name: Name of the model, for the error message.
        ion: The ion.
        inlet: Facet markers of the inlet. Empty for none.
        inlet_value: The concentration at the inlet.

    Returns:
        The concentration at the inlet, or ``None`` without one.

    Raises:
        ValueError: If an inlet has no value.
    """
    if inlet and inlet_value is None:
        raise ValueError(f"The inlet of {name!r} needs a value of {ion.name!r}.")
    return None if inlet_value is None else as_expr(inlet_value)


class DiscontinuousNernstPlanck(ResidualSum, IonTransport):
    r"""Nernst-Planck transport of one ion of discontinuous concentration.

    A discontinuous concentration :math:`c` needs terms on the facets besides
    the terms of :class:`NernstPlanck` in the cells, as :math:`c` jumps
    across the interior facets. The inlet value enters the same way, in an
    integral over the inlet facets: the degrees of freedom of :math:`c`
    belong to the cells, so a value on them would act on the whole cell, not
    on its facet. The facet terms split the flux :eq:`nernst-planck-flux`
    into diffusion and drift:

    .. math::
       :label: nernst-planck-drift

       \begin{aligned}
         \mathbf{N} &= -D_\text{eff} \nabla c + \boldsymbol{\beta} c, \\
         \boldsymbol{\beta} &= \mathbf{u}
           - \frac{z F}{R T} D_\text{eff} \nabla \phi.
       \end{aligned}

    The effective diffusivity :math:`D_\text{eff} = f D` is the diffusivity
    :math:`D` times the correction factor :math:`f`,
    :attr:`~sumfem.electrochemistry.Region.transport`, which takes the value
    of each region in its cells, by :meth:`~sumfem.symbolic.Domain.piecewise`.
    The migration term of :math:`\boldsymbol{\beta}` comes from the
    electrolyte's
    :meth:`~sumfem.electrochemistry.Electrolyte.migration_velocity`, and
    vanishes in a :class:`~sumfem.electrochemistry.SupportedElectrolyte`.
    At an inlet of value :math:`g`, the drift carries :math:`g` where it
    enters and :math:`c` where it leaves, e.g. for an ion that migration
    drives out.
    With the outward normal :math:`\mathbf{n}`, the normal drift :math:`b =
    \boldsymbol{\beta} \cdot \mathbf{n}` and the upwind weight
    :math:`\omega_\uparrow` :eq:`upwind-weight` of the inside, the flux out
    through the inlet is

    .. math::
       :label: nernst-planck-inflow

       \begin{aligned}
         b\, \hat{c} &= b \left( \omega_\uparrow c
           + (1 - \omega_\uparrow)\, g \right).
       \end{aligned}

    The model sums the terms of the method of `Ern, Stephansen and Zunino
    (2009) <https://doi.org/10.1093/imanum/drm050>`_:

    - ``"<name>_cells"``: the terms in the cells, a :class:`NernstPlanck`;
    - ``"<name>_drift"``: the upwind flux of the drift,
      :class:`~sumfem.models.UpwindFlux`, in conservative form, as the drift of
      migration has divergence, unless the drift vanishes;
    - ``"<name>_diffusion"``: the weighted interior penalty of the diffusion,
      :class:`~sumfem.models.WeightedInteriorPenalty`;
    - with an inlet, ``"<name>_inlet"``: the inlet value of the diffusion,
      :class:`~sumfem.models.NitscheDirichlet`, and ``"<name>_inflow"``: the
      upwind flux of the drift through the inlet, a
      :class:`~sumfem.models.BoundaryFlux` of :eq:`nernst-planck-inflow`;
    - with a flow, ``"<name>_divergence"``: the correction of the divergence of
      the discrete flow, :class:`~sumfem.models.DivergenceCorrection`, which
      keeps a uniform concentration uniform.

    The model refuses a continuous concentration. Its interior facet terms
    vanish, but the cell term of the correction, :math:`-(c\, \nabla \cdot
    \mathbf{u}, w)`, does not, and turns the conservative advection of
    :class:`NernstPlanck` into the convective one.

    Two terms are left to other models:

    - the outflow through an outlet, an :class:`~sumfem.models.Outflow`;
    - the facet terms of the charge of the electrolyte, an
      :class:`~sumfem.models.InteriorSymmetry` of the potential with the
      charge of diffusion
      :meth:`~sumfem.electrochemistry.Electrolyte.diffusion_charge` as its
      quantity, which sums the ions' symmetry terms weighted by :math:`z_k F`.

    Args:
        name: Name of the sum, and prefix of its summands' names.
        ion: The ion, one of the electrolyte's, with a field of discontinuous
            elements of degree one or higher.
        electrolyte: The electrolyte of the ion.
        potential: The electrolyte potential :math:`\phi`.
        regions: The regions filled with electrolyte, which cover the domain.
        penalty: The penalty constant of the interior penalty and of Nitsche's
            terms.
        velocity: The superficial velocity :math:`\mathbf{u}`. Defaults to
            zero, without advection.
        inlet: Facet markers of the inlet. Empty for none.
        inlet_value: The concentration at the inlet, needed with an inlet.

    Raises:
        ValueError: If the ion is not in the electrolyte, or an inlet has no
            value.
        TypeError: If the ion follows from electroneutrality.
        ComponentError: If the field of the ion is continuous, or of degree
            zero, or there are no regions.
    """

    _ion: Ion
    """The transported ion."""

    _regions: tuple[Region, ...]
    """The regions filled with electrolyte."""

    _diffusivity: ufl.core.expr.Expr
    """The effective diffusivity, piecewise by region."""

    _drift: ufl.core.expr.Expr
    """The drift of the ion."""

    def __init__(
        self,
        name: str,
        ion: Ion,
        electrolyte: Electrolyte,
        potential: Field,
        regions: typing.Sequence[Region],
        penalty: ufl.core.expr.Expr | float,
        velocity: ufl.core.expr.Expr | None = None,
        inlet: tuple[str, ...] = (),
        inlet_value: ufl.core.expr.Expr | float | None = None,
    ):
        check_transported(ion, electrolyte)
        check_discontinuous(
            ion.field, f"The concentration of {ion.name!r}", min_degree=1
        )
        value = _check_inlet(name, ion, inlet, inlet_value)
        diffusivity = _create_effective_diffusivity(ion, electrolyte, regions)
        drift = _create_drift(ion, electrolyte, potential, diffusivity, velocity)
        c = ion.field
        cells = NernstPlanck(
            f"{name}_cells", ion, electrolyte, potential, regions, velocity
        )
        diffusion: list[Residual] = [
            WeightedInteriorPenalty(f"{name}_diffusion", c, diffusivity, penalty)
        ]
        if inlet:
            assert value is not None
            diffusion.append(
                NitscheDirichlet(
                    f"{name}_inlet", c, diffusivity, value, penalty, markers=inlet
                )
            )
        facets = _create_drift_models(name, ion, drift, velocity, inlet, value)
        drifts = [] if facets is None else [facets]
        super().__init__([cells, *diffusion, *drifts], name=name)
        self._ion = ion
        self._regions = tuple(regions)
        self._diffusivity = diffusivity
        self._drift = drift

    @property
    def ion(self) -> Ion:
        """The transported ion."""
        return self._ion

    @property
    def regions(self) -> tuple[Region, ...]:
        """The regions filled with electrolyte."""
        return self._regions

    def diffusivity(self) -> ufl.core.expr.Expr:
        r"""The effective diffusivity :math:`D_\text{eff}`, piecewise by region."""
        return self._diffusivity

    def drift(self) -> ufl.core.expr.Expr:
        r"""The drift :math:`\boldsymbol{\beta}` of :eq:`nernst-planck-drift`."""
        return self._drift

    def flux(self) -> ufl.core.expr.Expr:
        r"""The molar flux :math:`\mathbf{N}` of :eq:`nernst-planck-drift`."""
        c = self._ion.field
        return -self._diffusivity * ufl.grad(c) + self._drift * c


class FiniteVolumeNernstPlanck(ResidualSum, IonTransport):
    r"""Nernst-Planck transport of one ion of piecewise constant concentration.

    Transport acts on the facets alone, as the terms of :class:`NernstPlanck`
    in the cells vanish for a piecewise constant concentration :math:`c`.
    The drift :math:`\boldsymbol{\beta}` of :eq:`nernst-planck-drift` takes
    the upwind flux, and the diffusion takes two-point fluxes. On
    non-orthogonal meshes, a correction adds the rest of the diffusive flux,
    with a gradient :math:`\mathbf{G}` of :math:`c` fitted by least squares,
    an unknown of its own. The model sums:

    - ``"<name>_drift"``: the upwind flux of the drift,
      :class:`~sumfem.models.UpwindFlux`, unless the drift vanishes;
    - ``"<name>_diffusion"``: the two-point fluxes,
      :class:`~sumfem.models.TwoPointFlux`, and ``"<name>_correction"``: their
      correction, :class:`~sumfem.models.NonOrthogonalCorrection`;
    - ``"<name>_gradient"``: the normal equations of the fit of
      :math:`\mathbf{G}`, the variation in :math:`\mathbf{G}` of the sum of
      :class:`~sumfem.models.LeastSquaresMisfit`,
      :class:`~sumfem.models.LeastSquaresDirichletMisfit` of the inlet value
      and :class:`~sumfem.models.LeastSquaresNeumannMisfit` on the outlets
      and the closed boundaries;
    - with an inlet, ``"<name>_inlet"``: the two-point flux to the inlet
      value, :class:`~sumfem.models.TwoPointDirichlet`, and
      ``"<name>_inlet_correction"``: its correction,
      :class:`~sumfem.models.NonOrthogonalDirichletCorrection`, and
      ``"<name>_inflow"``: the upwind flux of the drift through the inlet,
      :eq:`nernst-planck-inflow`;
    - with a flow, ``"<name>_divergence"``: the correction of the divergence of
      the discrete flow, :class:`~sumfem.models.DivergenceCorrection`.

    The fit takes the normal derivative of :math:`c` on a boundary from the
    boundary's flux, with the fitted gradient in place of :math:`\nabla c`,
    see :class:`~sumfem.models.LeastSquaresNeumannMisfit`:

    .. math::
       :label: fv-nernst-planck-boundary-flux

       \begin{aligned}
         \mathbf{N} \cdot \mathbf{n} &= -D_\text{eff}\, \mathbf{n} \cdot \mathbf{G}
           + (\boldsymbol{\beta} \cdot \mathbf{n})\, c.
       \end{aligned}

    An outlet stops only the diffusive part of this flux, so the drift, e.g.
    the flow out, still crosses it. A closed boundary, e.g. the current
    collector, a wall or a membrane that the ion does not cross, stops the
    whole flux, so the diffusion carries back whatever the drift carries
    across. The fit therefore imposes

    .. math::
       :label: fv-nernst-planck-closed

       \begin{aligned}
         -D_\text{eff}\, \mathbf{n} \cdot \mathbf{G} &= 0
           && \text{on an outlet}, \\
         -D_\text{eff}\, \mathbf{n} \cdot \mathbf{G}
           + (\boldsymbol{\beta} \cdot \mathbf{n})\, c &= 0
           && \text{on a closed boundary}.
       \end{aligned}

    Where the drift does not cross the boundary, e.g. on a wall, the two
    conditions coincide. The closed condition needs cells that resolve the
    boundary layer it describes: a layer far thinner than the cells, e.g. while
    a current sets in at a membrane, gives the fit a normal derivative that the
    cell values do not support. Boundary facets that are neither inlet, outlet
    nor closed, e.g. a membrane that a flux of the ion crosses, have no
    condition in the fit.

    Two terms are left to other models:

    - the outflow through an outlet, an :class:`~sumfem.models.Outflow`;
    - the current of diffusion in the electrolyte, which takes the fitted
      gradients of the ions, the argument ``gradients`` of
      :class:`~sumfem.electrochemistry.ElectrolyteConduction`.

    Args:
        name: Name of the sum, and prefix of its summands' names.
        ion: The ion, one of the electrolyte's, with a field of piecewise
            constants on simplices.
        electrolyte: The electrolyte of the ion.
        potential: The electrolyte potential :math:`\phi`.
        regions: The regions filled with electrolyte, which cover the domain.
        gradient: The gradient :math:`\mathbf{G}` of the concentration,
            piecewise constant: a field of vectors, or the fields of its
            components. The check of units takes scalar quantities only, so it
            needs the components.
        centroids: The centroids of the cells, e.g.
            :attr:`~sumfem.symbolic.Domain.centroids`.
        velocity: The superficial velocity :math:`\mathbf{u}`. Defaults to
            zero, without advection.
        inlet: Facet markers of the inlet. Empty for none.
        inlet_value: The concentration at the inlet, needed with an inlet.
        outlets: Facet markers of the outlets, which the drift leaves without
            diffusion. Empty for none.
        closed: Facet markers of the closed boundaries, without flux. Empty
            for none.

    Raises:
        ValueError: If the ion is not in the electrolyte, an inlet has no
            value, or a facet marker is closed and also an inlet or an
            outlet.
        TypeError: If the ion follows from electroneutrality.
        ComponentError: If the field of the ion is continuous, or of degree
            one or higher, on cells other than simplices, or without
            regions.
    """

    _ion: Ion
    """The transported ion."""

    _regions: tuple[Region, ...]
    """The regions filled with electrolyte."""

    _diffusivity: ufl.core.expr.Expr
    """The effective diffusivity, piecewise by region."""

    _drift: ufl.core.expr.Expr
    """The drift of the ion."""

    _gradient: ufl.core.expr.Expr
    """The least-squares gradient of the concentration."""

    def __init__(
        self,
        name: str,
        ion: Ion,
        electrolyte: Electrolyte,
        potential: Field,
        regions: typing.Sequence[Region],
        gradient: Field | typing.Sequence[Field],
        centroids: ufl.core.expr.Expr,
        velocity: ufl.core.expr.Expr | None = None,
        inlet: tuple[str, ...] = (),
        inlet_value: ufl.core.expr.Expr | float | None = None,
        outlets: tuple[str, ...] = (),
        closed: tuple[str, ...] = (),
    ):
        check_transported(ion, electrolyte)
        overlap = set(closed) & (set(inlet) | set(outlets))
        if overlap:
            raise ValueError(
                f"The facet markers {sorted(overlap)} of {name!r} are closed, "
                "and also an inlet or an outlet."
            )
        check_discontinuous(
            ion.field, f"The concentration of {ion.name!r}", max_degree=0
        )
        # The two-point fluxes need affine cells
        cell = ion.field.domain.ufl_cell()
        if not cell.is_simplex:
            raise ComponentError(
                f"The concentration of {ion.name!r} needs simplices, "
                f"got {cell.cellname} cells."
            )
        value = _check_inlet(name, ion, inlet, inlet_value)
        diffusivity = _create_effective_diffusivity(ion, electrolyte, regions)
        drift = _create_drift(ion, electrolyte, potential, diffusivity, velocity)
        components = [gradient] if isinstance(gradient, Field) else list(gradient)
        c = ion.field
        G = gradient if isinstance(gradient, Field) else ufl.as_vector(components)
        misfit: Functional = LeastSquaresMisfit(f"{name}_fit", G, c, centroids)
        diffusion: list[Residual] = [
            TwoPointFlux(f"{name}_diffusion", c, diffusivity),
            NonOrthogonalCorrection(f"{name}_correction", c, G, diffusivity, centroids),
        ]
        if inlet:
            assert value is not None
            diffusion += [
                TwoPointDirichlet(f"{name}_inlet", c, diffusivity, value, inlet),
                NonOrthogonalDirichletCorrection(
                    f"{name}_inlet_correction", c, G, diffusivity, centroids, inlet
                ),
            ]
            misfit += LeastSquaresDirichletMisfit(
                f"{name}_fit_inlet", G, c, centroids, value, inlet
            )
        if outlets:
            misfit += LeastSquaresNeumannMisfit(f"{name}_fit_outlets", G, outlets)
        if closed:
            normal = ufl.dot(drift, ufl.FacetNormal(c.domain))
            misfit += LeastSquaresNeumannMisfit(
                f"{name}_fit_closed", G, closed, derivative=normal * c / diffusivity
            )
        facets = _create_drift_models(name, ion, drift, velocity, inlet, value)
        drifts = [] if facets is None else [facets]
        fit = misfit.to_residual(components, name=f"{name}_gradient")
        super().__init__([*diffusion, fit, *drifts], name=name)
        self._ion = ion
        self._regions = tuple(regions)
        self._diffusivity = diffusivity
        self._drift = drift
        self._gradient = G

    @property
    def ion(self) -> Ion:
        """The transported ion."""
        return self._ion

    @property
    def regions(self) -> tuple[Region, ...]:
        """The regions filled with electrolyte."""
        return self._regions

    def diffusivity(self) -> ufl.core.expr.Expr:
        r"""The effective diffusivity :math:`D_\text{eff}`, piecewise by region."""
        return self._diffusivity

    def drift(self) -> ufl.core.expr.Expr:
        r"""The drift :math:`\boldsymbol{\beta}` of :eq:`nernst-planck-drift`."""
        return self._drift

    def flux(self) -> ufl.core.expr.Expr:
        r"""The molar flux :math:`\mathbf{N}` of :eq:`nernst-planck-drift`.

        The least-squares gradient :math:`\mathbf{G}` takes the place of
        :math:`\nabla c`, which vanishes in each cell.
        """
        c = self._ion.field
        return -self._diffusivity * self._gradient + self._drift * c


class HybridNernstPlanck(ResidualSum, IonTransport):
    r"""Nernst-Planck transport of one ion by hybrid finite volumes.

    The concentration :math:`c` is piecewise constant, with an unknown
    :math:`\lambda` on each facet, of the Crouzeix-Raviart element of degree
    one. The diffusion is that of :eq:`fv-hybrid-diffusion`, with the
    effective diffusivity :math:`D_\text{eff}`, and the drift
    :math:`\boldsymbol{\beta}` of :eq:`nernst-planck-drift` takes the upwind
    flux of :math:`c`. The model sums:

    - ``"<name>_diffusion"``: the hybrid diffusion,
      :class:`~sumfem.models.HybridDiffusion`;
    - ``"<name>_drift"``: the upwind flux of the drift,
      :class:`~sumfem.models.UpwindFlux`, unless the drift vanishes;
    - with an inlet, ``"<name>_inflow"``: the upwind flux of the drift through
      the inlet, :eq:`nernst-planck-inflow`;
    - with a flow, ``"<name>_divergence"``: the correction of the divergence of
      the discrete flow, :class:`~sumfem.models.DivergenceCorrection`.

    The boundary has no flux of diffusion, unless a model gives one to
    :math:`\lambda`, e.g. a :class:`~sumfem.models.BoundaryFlux`. Two terms
    are left to other models:

    - the inlet value of the diffusion, a
      :class:`~sumfem.symbolic.DirichletBC` of :math:`\lambda`, and the
      outflow through an outlet, an :class:`~sumfem.models.Outflow`;
    - the current of diffusion in the electrolyte, which takes the gradients
      :math:`\nabla \lambda` of the ions, the argument ``gradients`` of
      :class:`~sumfem.electrochemistry.ElectrolyteConduction`.

    Args:
        name: Name of the sum, and prefix of its summands' names.
        ion: The ion, one of the electrolyte's, with a field of piecewise
            constants on simplices.
        electrolyte: The electrolyte of the ion.
        potential: The electrolyte potential :math:`\phi`.
        regions: The regions filled with electrolyte, which cover the domain.
        facet_field: The facet unknowns :math:`\lambda` of the concentration,
            of the Crouzeix-Raviart element of degree one.
        velocity: The superficial velocity :math:`\mathbf{u}`. Defaults to
            zero, without advection.
        inlet: Facet markers of the inlet. Empty for none.
        inlet_value: The concentration at the inlet, needed with an inlet.
        stabilization: The stabilization :math:`\alpha` of
            :eq:`fv-hybrid-stabilization`.

    Raises:
        ValueError: If the ion is not in the electrolyte, or an inlet has no
            value.
        TypeError: If the ion follows from electroneutrality.
        ComponentError: If the field of the ion is not piecewise constant on
            simplices, the facet field not Crouzeix-Raviart of degree one, or
            there are no regions.
    """

    _ion: Ion
    """The transported ion."""

    _regions: tuple[Region, ...]
    """The regions filled with electrolyte."""

    _facet_field: Field
    """The facet unknowns of the concentration."""

    _diffusivity: ufl.core.expr.Expr
    """The effective diffusivity, piecewise by region."""

    _drift: ufl.core.expr.Expr
    """The drift of the ion."""

    def __init__(
        self,
        name: str,
        ion: Ion,
        electrolyte: Electrolyte,
        potential: Field,
        regions: typing.Sequence[Region],
        facet_field: Field,
        velocity: ufl.core.expr.Expr | None = None,
        inlet: tuple[str, ...] = (),
        inlet_value: ufl.core.expr.Expr | float | None = None,
        stabilization: ufl.core.expr.Expr | float = 1.0,
    ):
        check_transported(ion, electrolyte)
        # The cell gradient of the facet unknowns is exact on simplices
        cell = ion.field.domain.ufl_cell()
        if not cell.is_simplex:
            raise ComponentError(
                f"The concentration of {ion.name!r} needs simplices, "
                f"got {cell.cellname} cells."
            )
        value = _check_inlet(name, ion, inlet, inlet_value)
        diffusivity = _create_effective_diffusivity(ion, electrolyte, regions)
        drift = _create_drift(ion, electrolyte, potential, diffusivity, velocity)
        diffusion = HybridDiffusion(
            f"{name}_diffusion", ion.field, facet_field, diffusivity, stabilization
        )
        facets = _create_drift_models(name, ion, drift, velocity, inlet, value)
        drifts = [] if facets is None else [facets]
        super().__init__([diffusion, *drifts], name=name)
        self._ion = ion
        self._regions = tuple(regions)
        self._facet_field = facet_field
        self._diffusivity = diffusivity
        self._drift = drift

    @property
    def ion(self) -> Ion:
        """The transported ion."""
        return self._ion

    @property
    def regions(self) -> tuple[Region, ...]:
        """The regions filled with electrolyte."""
        return self._regions

    def diffusivity(self) -> ufl.core.expr.Expr:
        r"""The effective diffusivity :math:`D_\text{eff}`, piecewise by region."""
        return self._diffusivity

    def drift(self) -> ufl.core.expr.Expr:
        r"""The drift :math:`\boldsymbol{\beta}` of :eq:`nernst-planck-drift`."""
        return self._drift

    def flux(self) -> ufl.core.expr.Expr:
        r"""The molar flux :math:`\mathbf{N}` of :eq:`nernst-planck-drift`.

        The gradient :math:`\nabla \lambda` of the facet unknowns takes the
        place of :math:`\nabla c`, which vanishes in each cell.
        """
        c = self._ion.field
        return -self._diffusivity * ufl.grad(self._facet_field) + self._drift * c


class TransientNernstPlanck(ResidualSum):
    r"""Storage and transport of one ion.

    The conservation law of the ion in a region of porosity
    :math:`\varepsilon` is

    .. math::
       :label: nernst-planck-balance

       \begin{aligned}
         \varepsilon \frac{\partial c}{\partial t} + \nabla \cdot \mathbf{N}
           &= 0,
       \end{aligned}

    with the flux :math:`\mathbf{N}` of :eq:`nernst-planck-flux`. The model
    adds the storage to any :class:`IonTransport`. It sums:

    - ``"<name>_storage"``: the storage in each region of the transport, an
      :class:`~sumfem.models.Accumulation` weighted with the region's
      :attr:`~sumfem.electrochemistry.Region.storage`, named
      ``"<name>_storage_<markers>"`` for several regions;
    - the transport, under its own name.

    Sources, e.g. of an
    :class:`~sumfem.electrochemistry.ElectrodeReaction`, are models of their
    own.

    Args:
        name: Name of the sum, and prefix of the storage's names.
        transport: The transport of the ion.

    Example:
        The balance of an ion of degree one in two regions::

            transport = DiscontinuousNernstPlanck(
                "V2_transport", ion, electrolyte, phi, regions, penalty=10.0
            )
            balance = TransientNernstPlanck("V2", transport)
    """

    _transport: IonTransport
    """The transport of the ion."""

    def __init__(self, name: str, transport: IonTransport):
        regions = transport.regions
        storage = [
            Accumulation(
                "_".join((f"{name}_storage", *region.markers))
                if len(regions) > 1
                else f"{name}_storage",
                transport.ion.field,
                weight=region.storage,
                markers=region.markers,
            )
            for region in regions
        ]
        super().__init__([*storage, transport], name=name)
        self._transport = transport

    @property
    def ion(self) -> Ion:
        """The transported ion."""
        return self._transport.ion

    @property
    def transport(self) -> IonTransport:
        """The transport of the ion."""
        return self._transport

    def flux(self) -> ufl.core.expr.Expr:
        r"""The molar flux :math:`\mathbf{N}` of the transport."""
        return self._transport.flux()
