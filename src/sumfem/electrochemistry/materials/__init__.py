"""What the cells are made of: ions, electrolytes, couples and electrodes.

These describe materials and their properties, as parameters and the
expressions of them that the models share, and hold no equations of their
own.

- Electrolytes: :class:`Electrolyte`, a dilute solution of :class:`Ion`,
  with :func:`check_transported` for the ions with a field, and
  :func:`check_balance` and :func:`complete_by_electroneutrality` for the
  ion without one.
- Redox couples: :class:`RedoxCouple`, the reaction of a half-cell.
- Porous electrodes: :class:`PorousElectrode`, and the :class:`Region` of
  a cell filled with electrolyte.

The materials import nothing from the models or the cells.
"""

from .couple import RedoxCouple
from .electrode import PorousElectrode, Region
from .electrolyte import (
    Electrolyte,
    Ion,
    check_balance,
    check_transported,
    complete_by_electroneutrality,
)

__all__ = [
    "Electrolyte",
    "Ion",
    "PorousElectrode",
    "RedoxCouple",
    "Region",
    "check_balance",
    "check_transported",
    "complete_by_electroneutrality",
]
