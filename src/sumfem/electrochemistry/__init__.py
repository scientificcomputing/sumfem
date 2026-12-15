r"""Models of electrochemistry, built on :mod:`sumfem.models`.

The package has three layers, each importing only from those before it:

- :mod:`~sumfem.electrochemistry.materials`, what the cells are made of:
  :class:`Electrolyte` and :class:`SupportedElectrolyte` of :class:`Ion`,
  :class:`RedoxCouple`, :class:`PorousElectrode` and :class:`Region`.
- :mod:`~sumfem.electrochemistry.models`, the equations: charge and
  transport, :class:`ElectrolyteConduction`, :class:`NernstPlanck` and
  :class:`TransientNernstPlanck`, with the transport of discontinuous
  concentrations, :class:`FiniteVolumeNernstPlanck`,
  :class:`HybridNernstPlanck` and :class:`DiscontinuousNernstPlanck`; kinetics,
  :class:`ButlerVolmer` and its variants on :class:`ElectrodeReaction`, such
  as :class:`NernstButlerVolmer`, with a :class:`MassTransfer`; membranes,
  :class:`ProtonExchangeMembrane`, :class:`SchloeglFlow` and
  :class:`MembraneProtonFlux`; and the flow through the electrodes,
  :class:`ElectrodeFlow` and :class:`DarcyFlow`.
- :mod:`~sumfem.electrochemistry.cells`, assembled from them:
  :class:`HalfCell`, :class:`RedoxHalfCell`, :class:`FiniteVolumeHalfCell`,
  :class:`HybridFiniteVolumeHalfCell`, :class:`DiscontinuousHalfCell` and
  :class:`FullCell`, with the
  specifications :class:`HalfCellSpec`, :class:`MembraneSpec` and
  :class:`FlowSpec`.

Every name is also imported from here.

The package imports from the core of :mod:`sumfem`, and never the other
way around.
"""

from .cells import (
    DiscontinuousHalfCell,
    FiniteVolumeHalfCell,
    FlowSpec,
    FullCell,
    HalfCell,
    HalfCellSpec,
    HybridFiniteVolumeHalfCell,
    MembraneSpec,
    RedoxHalfCell,
)
from .materials import (
    Electrolyte,
    Ion,
    PorousElectrode,
    RedoxCouple,
    Region,
    SupportedElectrolyte,
    check_balance,
    check_transported,
    complete_by_electroneutrality,
)
from .models import (
    ButlerVolmer,
    DarcyFlow,
    DiscontinuousNernstPlanck,
    ElectrodeFlow,
    ElectrodeReaction,
    ElectrolyteConduction,
    ExchangeCurrentButlerVolmer,
    FiberCorrelation,
    FiniteVolumeNernstPlanck,
    FlowSetup,
    HybridNernstPlanck,
    IonTransport,
    MassTransfer,
    MembraneProtonFlux,
    NernstButlerVolmer,
    NernstPlanck,
    PistonVelocity,
    PowerLawMassTransfer,
    ProtonExchangeMembrane,
    SchloeglFlow,
    TransientNernstPlanck,
)

__all__ = [
    "Electrolyte",
    "Ion",
    "check_balance",
    "check_transported",
    "complete_by_electroneutrality",
    "PorousElectrode",
    "Region",
    "SupportedElectrolyte",
    "ElectrolyteConduction",
    "NernstPlanck",
    "DiscontinuousNernstPlanck",
    "FiniteVolumeNernstPlanck",
    "HybridNernstPlanck",
    "IonTransport",
    "TransientNernstPlanck",
    "ProtonExchangeMembrane",
    "SchloeglFlow",
    "MembraneProtonFlux",
    "RedoxCouple",
    "HalfCell",
    "RedoxHalfCell",
    "FiniteVolumeHalfCell",
    "HybridFiniteVolumeHalfCell",
    "DiscontinuousHalfCell",
    "FullCell",
    "HalfCellSpec",
    "MembraneSpec",
    "FlowSpec",
    "ElectrodeFlow",
    "DarcyFlow",
    "FlowSetup",
    "ButlerVolmer",
    "ElectrodeReaction",
    "ExchangeCurrentButlerVolmer",
    "NernstButlerVolmer",
    "MassTransfer",
    "FiberCorrelation",
    "PistonVelocity",
    "PowerLawMassTransfer",
]
