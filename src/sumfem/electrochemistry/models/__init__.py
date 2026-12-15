r"""The equations of electrochemistry: residuals of the materials' fields.

- Charge and transport in the electrolyte:
  :class:`~sumfem.electrochemistry.ElectrolyteConduction` and
  :class:`~sumfem.electrochemistry.NernstPlanck`, with storage
  :class:`~sumfem.electrochemistry.TransientNernstPlanck`, and the transport of
  discontinuous concentrations,
  :class:`~sumfem.electrochemistry.FiniteVolumeNernstPlanck` of piecewise constants,
  :class:`~sumfem.electrochemistry.HybridNernstPlanck` of piecewise constants with facet
  unknowns, and :class:`~sumfem.electrochemistry.DiscontinuousNernstPlanck` of higher
  degrees.
- Kinetics: :class:`~sumfem.electrochemistry.ExchangeCurrentButlerVolmer`,
  :class:`~sumfem.electrochemistry.ButlerVolmer` and
  :class:`~sumfem.electrochemistry.NernstButlerVolmer`, on
  :class:`~sumfem.electrochemistry.ElectrodeReaction`, with the Butler-Volmer equation
  :func:`~sumfem.models.butler_volmer`, and the mass transfer of the last two,
  :class:`~sumfem.electrochemistry.FiberCorrelation`,
  :class:`~sumfem.electrochemistry.PistonVelocity` and
  :class:`~sumfem.electrochemistry.PowerLawMassTransfer`, on
  :class:`~sumfem.electrochemistry.MassTransfer`.
- Membranes: :class:`~sumfem.electrochemistry.ProtonExchangeMembrane`, with the flow of
  water of :class:`~sumfem.electrochemistry.SchloeglFlow`, whose current the protons of
  an electrode carry through its face,
  :class:`~sumfem.electrochemistry.MembraneProtonFlux`.
- The flow of the electrolyte through the electrodes: any
  :class:`~sumfem.electrochemistry.ElectrodeFlow`, e.g.
  :class:`~sumfem.electrochemistry.DarcyFlow`, created from a
  :class:`~sumfem.electrochemistry.FlowSetup`.

The models import from the materials, and nothing from the cells.
"""

from .charge import ElectrolyteConduction
from .electrode_flow import DarcyFlow, ElectrodeFlow, FlowSetup
from .kinetics import (
    ButlerVolmer,
    ElectrodeReaction,
    ExchangeCurrentButlerVolmer,
    FiberCorrelation,
    MassTransfer,
    NernstButlerVolmer,
    PistonVelocity,
    PowerLawMassTransfer,
)
from .membrane import MembraneProtonFlux, ProtonExchangeMembrane, SchloeglFlow
from .transport import (
    DiscontinuousNernstPlanck,
    FiniteVolumeNernstPlanck,
    HybridNernstPlanck,
    IonTransport,
    NernstPlanck,
    TransientNernstPlanck,
)

__all__ = [
    "ButlerVolmer",
    "DarcyFlow",
    "ElectrodeFlow",
    "ElectrodeReaction",
    "ElectrolyteConduction",
    "ExchangeCurrentButlerVolmer",
    "FlowSetup",
    "FiberCorrelation",
    "MassTransfer",
    "NernstButlerVolmer",
    "MembraneProtonFlux",
    "NernstPlanck",
    "DiscontinuousNernstPlanck",
    "FiniteVolumeNernstPlanck",
    "HybridNernstPlanck",
    "PistonVelocity",
    "PowerLawMassTransfer",
    "ProtonExchangeMembrane",
    "SchloeglFlow",
    "IonTransport",
    "TransientNernstPlanck",
]
