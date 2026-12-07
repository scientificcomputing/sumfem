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
    transport correction :math:`t` of the region. Sources, e.g. of an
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

        With the test function :math:`v` of the potential and the cells
        :math:`\Omega_m` of the region,

        .. math::
           :label: electrolyte-conduction

           \begin{aligned}
             R(v) &= -\int_{\Omega_m} \mathbf{i}_l \cdot \nabla v \,\mathrm{d}x.
           \end{aligned}

        The potential is continuous, so :math:`v` has no jumps, and facet
        fluxes of the ions cannot enter :math:`R`. Piecewise constant
        concentrations therefore enter through given gradients.

        Returns:
            The form over the cells of the region.
        """
        phi = self._potential
        dx = phi.domain.dx(*self._region.markers)
        return ufl.inner(-self.current_density(), ufl.grad(phi.v)) * dx
