"""Models built on :mod:`sumfem`, to be summed and extended.

- Accumulation, diffusion, advection and sources: :class:`Accumulation`,
  :class:`Diffusion`, :class:`ConvectiveAdvection` and
  :class:`ConservativeAdvection`, :class:`Source` and :class:`Poisson`, and
  Ohmic :class:`Conduction`.
- Boundaries: :class:`BoundaryFlux`, :class:`Outflow`, constraints with
  Lagrange multipliers, :class:`BoundaryConstraint` and
  :class:`DirichletMultiplier`, and conditions by least squares,
  :class:`BoundaryMisfit`.
- Facets of discontinuous fields: the weighted interior penalty of diffusion,
  :class:`WeightedInteriorPenalty`, the sum of :class:`InteriorPenalty`,
  :class:`InteriorConsistency` and :class:`InteriorSymmetry` with a
  :func:`weighted_average`, and on the boundary :class:`NitscheDirichlet`, the
  sum of :class:`NitschePenalty`, :class:`NitscheConsistency` and
  :class:`NitscheSymmetry`, of any viscous flux, e.g. the stress of
  :class:`Stokes`, with the :func:`adjoint_flux` of the flux;
  upwinding of advection in convective form,
  :class:`InteriorUpwinding` with :class:`InflowBoundary`, or conservative
  form, :class:`UpwindFlux`, with :class:`DivergenceCorrection` for a discrete
  flow that is not free of divergence; the fluxes through the interior facets
  are each an :class:`InteriorFlux`.
- Finite volumes of piecewise constants: :class:`TwoPointFlux` and
  :class:`TwoPointDirichlet`, with :func:`centroid_to_facet_distance` and
  :func:`transmissibility`, corrected by :class:`NonOrthogonalCorrection`
  and :class:`NonOrthogonalDirichletCorrection` with the gradient of
  :class:`LeastSquaresMisfit`, :class:`LeastSquaresDirichletMisfit` and
  :class:`LeastSquaresNeumannMisfit`; or hybrid finite volumes with one
  unknown per facet, :class:`HybridDiffusion`, the sum of a
  :class:`Diffusion` of the facet unknowns and :class:`HybridStabilization`.
- Interfaces between subdomains: :class:`InterfaceLagrangeMultiplier`, a condition
  across an interface with a Lagrange multiplier for the flux, or penalized,
  by an exchange flux, :class:`InterfacePenalty`, or by an energy,
  :class:`InterfacePenaltyEnergy`.
- Reactions between species in volumes, on surfaces and across membranes
  between two volumes: :class:`Reaction` by mass action and
  :class:`RateReaction` at any rate, with :func:`mass_action`,
  :func:`arrhenius` and :func:`butler_volmer`.
- Flow: :class:`Darcy` through a porous medium, and :class:`Stokes` flow
  with the momentum terms :class:`Convection`, :class:`DarcyDrag` and
  :class:`ForchheimerDrag` and grad-div stabilization, :class:`GradDiv`,
  summed into :class:`NavierStokes`, :class:`Brinkman` and
  :class:`BrinkmanForchheimer`.
- Porous media: :class:`PorousMedium`, with the fibrous :class:`FibrousMedium`,
  and their effective properties, the Bruggeman, Kozeny-Carman and Ergun
  relations.

Models of electrochemistry are in :mod:`sumfem.electrochemistry`.
"""

from .advection import Advection, ConservativeAdvection, ConvectiveAdvection
from .boundary import (
    BoundaryConstraint,
    BoundaryFlux,
    BoundaryMisfit,
    DirichletMultiplier,
    Outflow,
)
from .charge import Conduction
from .dg import (
    DivergenceCorrection,
    InflowBoundary,
    InteriorConsistency,
    InteriorFlux,
    InteriorPenalty,
    InteriorSymmetry,
    InteriorUpwinding,
    NitscheConsistency,
    NitscheDirichlet,
    NitschePenalty,
    NitscheSymmetry,
    NormalVelocityJump,
    UpwindFlux,
    WeightedInteriorPenalty,
)
from .diffusion import Accumulation, Diffusion, Poisson, Source
from .finite_volume import (
    HybridDiffusion,
    HybridStabilization,
    LeastSquaresDirichletMisfit,
    LeastSquaresMisfit,
    LeastSquaresNeumannMisfit,
    NonOrthogonalCorrection,
    NonOrthogonalDirichletCorrection,
    TwoPointDirichlet,
    TwoPointFlux,
    centroid_to_facet_distance,
    transmissibility,
)
from .flow import (
    Brinkman,
    BrinkmanForchheimer,
    Convection,
    Darcy,
    DarcyDrag,
    ForchheimerDrag,
    GradDiv,
    NavierStokes,
    Stokes,
)
from .interface import (
    InterfaceLagrangeMultiplier,
    InterfacePenalty,
    InterfacePenaltyEnergy,
)
from .operators import (
    ViscousFlux,
    adjoint_flux,
    apply_coefficient,
    diffusivity_weight,
    facet_size,
    normal_projection,
    restricted,
    tangential_projection,
    upwind_weight,
    weighted_average,
)
from .porous import (
    BRUGGEMAN_EXPONENT,
    FibrousMedium,
    PorousMedium,
    bruggeman,
    ergun_coefficient,
    kozeny_carman,
    kozeny_carman_permeability,
)
from .reactions import RateReaction, Reaction, arrhenius, butler_volmer, mass_action

__all__ = [
    "mass_action",
    "arrhenius",
    "butler_volmer",
    "RateReaction",
    "Reaction",
    "Accumulation",
    "Advection",
    "ConservativeAdvection",
    "ConvectiveAdvection",
    "BoundaryConstraint",
    "BoundaryFlux",
    "BoundaryMisfit",
    "Conduction",
    "Diffusion",
    "InterfaceLagrangeMultiplier",
    "InterfacePenalty",
    "InterfacePenaltyEnergy",
    "Brinkman",
    "BrinkmanForchheimer",
    "Darcy",
    "NavierStokes",
    "Stokes",
    "Convection",
    "DarcyDrag",
    "ForchheimerDrag",
    "GradDiv",
    "DirichletMultiplier",
    "Outflow",
    "DivergenceCorrection",
    "InflowBoundary",
    "InteriorFlux",
    "InteriorUpwinding",
    "HybridDiffusion",
    "HybridStabilization",
    "LeastSquaresDirichletMisfit",
    "LeastSquaresMisfit",
    "LeastSquaresNeumannMisfit",
    "NitscheDirichlet",
    "NitschePenalty",
    "NitscheConsistency",
    "NitscheSymmetry",
    "NonOrthogonalCorrection",
    "NonOrthogonalDirichletCorrection",
    "NormalVelocityJump",
    "TwoPointDirichlet",
    "TwoPointFlux",
    "UpwindFlux",
    "WeightedInteriorPenalty",
    "InteriorPenalty",
    "InteriorConsistency",
    "InteriorSymmetry",
    "diffusivity_weight",
    "adjoint_flux",
    "ViscousFlux",
    "upwind_weight",
    "weighted_average",
    "centroid_to_facet_distance",
    "transmissibility",
    "Poisson",
    "Source",
    "apply_coefficient",
    "facet_size",
    "normal_projection",
    "restricted",
    "tangential_projection",
    "BRUGGEMAN_EXPONENT",
    "FibrousMedium",
    "PorousMedium",
    "bruggeman",
    "ergun_coefficient",
    "kozeny_carman",
    "kozeny_carman_permeability",
]
