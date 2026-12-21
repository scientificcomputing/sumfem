"""What the cells are made of: ions, electrolytes, and the regions they fill.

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
- Regions: :class:`~sumfem.electrochemistry.Region`, a part of a cell filled with
  electrolyte, e.g. the pores of a :class:`~sumfem.models.PorousMedium`.

The materials import nothing from the electrochemistry models.
"""

from .electrolyte import (
    Electrolyte,
    Ion,
    SupportedElectrolyte,
    check_balance,
    check_transported,
    complete_by_electroneutrality,
)
from .region import Region

__all__ = [
    "Electrolyte",
    "Ion",
    "Region",
    "SupportedElectrolyte",
    "check_balance",
    "check_transported",
    "complete_by_electroneutrality",
]
