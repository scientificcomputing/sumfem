"""Solving the discrete counterparts of :mod:`sumfem.discrete`.

- :class:`Solver`: Newton's method for one discrete
  :class:`~sumfem.discrete.System`, with its Dirichlet conditions, and
  :class:`CondensingSolver`, which first eliminates unknowns whose equations
  are local to blocks.
- Time-stepping schemes, which discretize time derivatives: :class:`BDF`,
  and the :class:`Theta` method with :class:`CrankNicolson` and
  :class:`ForwardEuler`, subclasses of :class:`TimeScheme`.
- :class:`Simulation`: steps a model in time with a scheme, and
  :class:`AdaptiveSimulation` with steps adapted to Newton's iterations by
  an :class:`AdaptiveTimeStep`; :class:`Output` sets what they write.
"""

from .simulation import AdaptiveSimulation, Output, Simulation
from .solver import CondensingSolver, Solver
from .time_stepping import (
    BDF,
    AdaptiveTimeStep,
    CrankNicolson,
    ForwardEuler,
    Theta,
    TimeScheme,
)

__all__ = [
    "AdaptiveSimulation",
    "AdaptiveTimeStep",
    "BDF",
    "CondensingSolver",
    "CrankNicolson",
    "ForwardEuler",
    "Output",
    "Simulation",
    "Solver",
    "Theta",
    "TimeScheme",
]
