r"""Models of electrochemistry, built on :mod:`sumfem.models`.

The package has two layers, the models importing only from the materials:

- :mod:`~sumfem.electrochemistry.materials`, what cells are made of:
  :class:`Electrolyte` and :class:`SupportedElectrolyte` of :class:`Ion`,
  :class:`RedoxCouple`, :class:`PorousMedium` with the fibrous
  :class:`PorousElectrode`, and :class:`Region`.
- :mod:`~sumfem.electrochemistry.models`, the equations: charge and
  transport, :class:`ElectrolyteConduction`, :class:`NernstPlanck` and
  :class:`TransientNernstPlanck`, with the transport of discontinuous
  concentrations, :class:`FiniteVolumeNernstPlanck`,
  :class:`HybridNernstPlanck` and :class:`DiscontinuousNernstPlanck`; kinetics,
  :class:`ButlerVolmer` and its variants on :class:`ElectrodeReaction`, such
  as :class:`NernstButlerVolmer`, with a :class:`MassTransfer`; membranes,
  :class:`ProtonExchangeMembrane`, :class:`SchloeglFlow` and
  :class:`MembraneProtonFlux`.

Every name is also imported from here.

The package imports from the core of :mod:`sumfem`, and never the other
way around.
"""

from .materials import (
    Electrolyte,
    Ion,
    PorousElectrode,
    PorousMedium,
    RedoxCouple,
    Region,
    SupportedElectrolyte,
    check_balance,
    check_transported,
    complete_by_electroneutrality,
)
from .models import (
    ButlerVolmer,
    DiscontinuousNernstPlanck,
    ElectrodeReaction,
    ElectrolyteConduction,
    ExchangeCurrentButlerVolmer,
    FiberCorrelation,
    FiniteVolumeNernstPlanck,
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
    "PorousMedium",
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
    "ButlerVolmer",
    "ElectrodeReaction",
    "ExchangeCurrentButlerVolmer",
    "NernstButlerVolmer",
    "MassTransfer",
    "FiberCorrelation",
    "PistonVelocity",
    "PowerLawMassTransfer",
]
