"""What the cells are made of: ions, electrolytes, couples and electrodes.

These describe materials and their properties, as parameters and the expressions of them
that the models share, and hold no equations of their own.

- Electrolytes: :class:`~sumfem.electrochemistry.Electrolyte`, a dilute solution of
  :class:`~sumfem.electrochemistry.Ion`, and
  :class:`~sumfem.electrochemistry.SupportedElectrolyte`, one whose supporting
  electrolyte carries the current, with
  :func:`~sumfem.electrochemistry.check_transported` for the ions with a field, and
  :func:`~sumfem.electrochemistry.check_balance` and
  :func:`~sumfem.electrochemistry.complete_by_electroneutrality` for the ion without
  one.
- Redox couples: :class:`~sumfem.electrochemistry.RedoxCouple`, the reaction of a
  half-cell.
- Porous electrodes: :class:`~sumfem.electrochemistry.PorousMedium`, with the
  fibrous :class:`~sumfem.electrochemistry.PorousElectrode`, and the
  :class:`~sumfem.electrochemistry.Region` of a cell filled with electrolyte.

The materials import nothing from the models.
"""

from .couple import RedoxCouple
from .electrode import PorousElectrode, PorousMedium, Region
from .electrolyte import (
    Electrolyte,
    Ion,
    SupportedElectrolyte,
    check_balance,
    check_transported,
    complete_by_electroneutrality,
)

__all__ = [
    "Electrolyte",
    "Ion",
    "PorousElectrode",
    "PorousMedium",
    "RedoxCouple",
    "Region",
    "SupportedElectrolyte",
    "check_balance",
    "check_transported",
    "complete_by_electroneutrality",
]
