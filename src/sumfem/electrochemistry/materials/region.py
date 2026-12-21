"""The regions of a cell filled with electrolyte.

A :class:`Region` is a part of a cell filled with electrolyte, the pores of a
porous medium or a free channel, with the porosity that weights storage and
corrects transport.
"""

from __future__ import annotations

import dataclasses

import ufl

from sumfem.models import BRUGGEMAN_EXPONENT, PorousMedium, bruggeman

__all__ = ["Region"]


@dataclasses.dataclass(frozen=True)
class Region:
    """Cells filled with electrolyte: free electrolyte, or the pores of a medium.

    Attributes:
        markers: Cell markers of the region. Empty for the whole domain.
        porosity: Porosity of a porous medium. Defaults to one, for free
            electrolyte.
        bruggeman_exponent: Exponent of the Bruggeman correction of
            transport in the pores.
    """

    markers: tuple[str, ...] = ()
    porosity: ufl.core.expr.Expr | float = 1.0
    bruggeman_exponent: float = BRUGGEMAN_EXPONENT

    @property
    def storage(self) -> ufl.core.expr.Expr | float:
        """Volume fraction of electrolyte, the porosity."""
        return self.porosity

    @property
    def transport(self) -> ufl.core.expr.Expr | float:
        r"""Correction factor :math:`f` of the diffusivities, :math:`\varepsilon^b`.

        Bruggeman's correction, one in free electrolyte, with porosity one.
        A measured tortuosity :math:`\tau` gives the factor of the pores
        instead as

        .. math::
           :label: region-tortuosity-factor

           f = \frac{\varepsilon}{\tau}.

        For a uniform porosity, the exponent

        .. math::
           :label: region-tortuosity-exponent

           b = \frac{\ln(\varepsilon / \tau)}{\ln \varepsilon}

        makes :math:`\varepsilon^b` equal to :eq:`region-tortuosity-factor`.
        """
        return bruggeman(1.0, self.porosity, self.bruggeman_exponent)

    @classmethod
    def from_medium(cls, medium: PorousMedium) -> Region:
        """Create the region of the pores of a porous medium.

        Args:
            medium: The porous medium, with its markers, porosity and
                Bruggeman exponent.

        Returns:
            The region.
        """
        return cls(medium.markers, medium.porosity, medium.bruggeman_exponent)
