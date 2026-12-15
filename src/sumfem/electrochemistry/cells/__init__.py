"""Cells of a redox flow battery, assembled from the materials and models.

- Half-cells, negative or positive, of any redox couple and electrolyte: the abstract
  :class:`~sumfem.electrochemistry.HalfCell` holds their model. Its subclasses
  discretize the concentrations: :class:`~sumfem.electrochemistry.RedoxHalfCell` by
  continuous elements, :class:`~sumfem.electrochemistry.FiniteVolumeHalfCell` by
  piecewise constants, :class:`~sumfem.electrochemistry.HybridFiniteVolumeHalfCell` by
  piecewise constants with facet unknowns, and
  :class:`~sumfem.electrochemistry.DiscontinuousHalfCell` by discontinuous elements.
- Full cells: :class:`~sumfem.electrochemistry.FullCell`, two half-cells, each a
  :class:`~sumfem.electrochemistry.HalfCellSpec`, and a membrane between them, a
  :class:`~sumfem.electrochemistry.MembraneSpec`, with the flow of the electrolytes from
  their tanks, a :class:`~sumfem.electrochemistry.FlowSpec`.
"""

from .full_cell import FullCell
from .half_cell import (
    DiscontinuousHalfCell,
    FiniteVolumeHalfCell,
    HalfCell,
    HybridFiniteVolumeHalfCell,
    RedoxHalfCell,
)
from .specs import FlowSpec, HalfCellSpec, MembraneSpec

__all__ = [
    "DiscontinuousHalfCell",
    "FiniteVolumeHalfCell",
    "FlowSpec",
    "FullCell",
    "HalfCell",
    "HybridFiniteVolumeHalfCell",
    "HalfCellSpec",
    "MembraneSpec",
    "RedoxHalfCell",
]
