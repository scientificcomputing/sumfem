"""Charge conservation in the electrolyte."""

from __future__ import annotations

import typing

import ufl

from sumfem.symbolic import Field, Residual

from ..materials import Electrolyte, Region

__all__ = ["ElectrolyteConduction"]


class ElectrolyteConduction(Residual):
    r"""Charge conservation in the electrolyte, :math:`\nabla \cdot \mathbf{i}_l = 0`.

    The current density :math:`\mathbf{i}_l` is that of
    :eq:`electrolyte-current`, from
    :meth:`~sumfem.electrochemistry.Electrolyte.current_density`, with the
    correction factor :math:`f` of the region. Sources, e.g. of an
    :class:`~sumfem.electrochemistry.ElectrodeReaction`, are models of their
    own.

    Args:
        name: Name of the model.
        potential: The electrolyte potential :math:`\phi`.
        electrolyte: The electrolyte.
        region: The region filled with electrolyte.
        gradients: Gradients of the concentrations of the transported ions, by
            name, in place of their own, see
            :meth:`~sumfem.electrochemistry.Electrolyte.concentration_gradient`,
            e.g. the least-squares gradients :eq:`fv-least-squares-misfit` of
            piecewise constant concentrations.
    """

    _potential: Field
    """The electrolyte potential."""

    _electrolyte: Electrolyte
    """The electrolyte."""

    _region: Region
    """The region filled with electrolyte."""

    _gradients: typing.Mapping[str, ufl.core.expr.Expr] | None
    """Gradients of the concentrations in place of their own, if any."""

    def __init__(
        self,
        name: str,
        potential: Field,
        electrolyte: Electrolyte,
        region: Region = Region(),
        gradients: typing.Mapping[str, ufl.core.expr.Expr] | None = None,
    ):
        super().__init__(name)
        self._potential = potential
        self._electrolyte = electrolyte
        self._region = region
        self._gradients = None if gradients is None else dict(gradients)

    def current_density(self) -> ufl.core.expr.Expr:
        """The current density of the electrolyte in the region."""
        return self._electrolyte.current_density(
            self._potential, self._region.transport, self._gradients
        )

    def residual(self) -> ufl.Form:
        r"""The weak form of charge conservation.

        The concentrations may jump across facets, and with them the current
        :math:`\mathbf{i}_l`, so the weak form is derived cell by cell. With
        the test function :math:`v` of the potential, a cell :math:`K`
        conserves charge, without sources, with the current
        :math:`\hat{\mathbf{i}}` through its facets:

        .. math::
           :label: electrolyte-conduction-cell

           \begin{aligned}
             -\int_K \mathbf{i}_l \cdot \nabla v \,\mathrm{d}x
               + \int_{\partial K} \hat{\mathbf{i}} \cdot \mathbf{n}_K\, v
               \,\mathrm{d}s &= 0.
           \end{aligned}

        The current that leaves a cell through a facet enters its neighbour,
        so :math:`\hat{\mathbf{i}}` is single-valued. Summed over the cells,
        the terms of an interior facet :math:`F` pair up into
        :math:`\int_F \hat{\mathbf{i}} \cdot \mathbf{n}\, [\![v]\!]
        \,\mathrm{d}s`. The potential is continuous, so :math:`[\![v]\!] = 0`
        and these terms vanish, whatever :math:`\hat{\mathbf{i}}` is. Boundary
        conditions and models, e.g. a :class:`~sumfem.models.BoundaryFlux`,
        give the terms of the boundary facets. With the cells
        :math:`\Omega_m` of the region,

        .. math::
           :label: electrolyte-conduction

           \begin{aligned}
             R(v) &= -\int_{\Omega_m} \mathbf{i}_l \cdot \nabla v \,\mathrm{d}x.
           \end{aligned}

        Integrating by parts in each cell shows what :math:`R` imposes.
        With the jump :math:`[\![\mathbf{i}_l]\!] \cdot \mathbf{n}` of the
        normal current across an interior facet, and without the boundary
        terms,

        .. math::
           :label: electrolyte-conduction-jumps

           \begin{aligned}
             R(v) &= \sum_K \int_K (\nabla \cdot \mathbf{i}_l)\, v \,\mathrm{d}x
               - \sum_F \int_F [\![\mathbf{i}_l]\!] \cdot \mathbf{n}\, v
               \,\mathrm{d}s.
           \end{aligned}

        :math:`R` therefore imposes two conditions together, both weakly:
        charge conservation in the cells, and the continuity of the normal
        current across the facets, a natural condition.

        Piecewise constant concentrations have no gradient in the cells.
        They enter the current through given gradients, the argument
        ``gradients``.

        Returns:
            The form over the cells of the region.
        """
        phi = self._potential
        dx = phi.domain.dx(*self._region.markers)
        return ufl.inner(-self.current_density(), ufl.grad(phi.v)) * dx
