# Models

```{eval-rst}
.. automodule:: sumfem.models
```

## Accumulation, diffusion, advection and sources

```{eval-rst}
.. autoclass:: Accumulation
   :members:

.. autoclass:: Diffusion
   :members:

.. autoclass:: Advection
   :members:

.. autoclass:: ConvectiveAdvection
   :members:

.. autoclass:: ConservativeAdvection
   :members:

.. autoclass:: Source
   :members:

.. autoclass:: Poisson
   :members:

.. autoclass:: Conduction
   :members:
```

## Boundaries

```{eval-rst}
.. autoclass:: BoundaryFlux
   :members:

.. autoclass:: Outflow
   :members:

.. autoclass:: BoundaryConstraint
   :members:

.. autoclass:: DirichletMultiplier
   :members:

.. autoclass:: BoundaryMisfit
   :members:
```

## Facets of discontinuous fields

```{eval-rst}
.. autoclass:: WeightedInteriorPenalty
   :members:

.. autoclass:: InteriorPenalty
   :members:

.. autoclass:: InteriorConsistency
   :members:

.. autoclass:: InteriorSymmetry
   :members:

.. autoclass:: NitscheDirichlet
   :members:

.. autoclass:: NitschePenalty
   :members:

.. autoclass:: NitscheConsistency
   :members:

.. autoclass:: NitscheSymmetry
   :members:

.. autoclass:: InteriorUpwinding
   :members:

.. autoclass:: InflowBoundary
   :members:

.. autoclass:: InteriorFlux
   :members:

.. autoclass:: UpwindFlux
   :members:

.. autoclass:: NormalVelocityJump
   :members:

.. autoclass:: DivergenceCorrection
   :members:
```

## Finite volumes of piecewise constants

```{eval-rst}
.. autofunction:: centroid_to_facet_distance

.. autofunction:: transmissibility

.. autoclass:: TwoPointFlux
   :members:

.. autoclass:: TwoPointDirichlet
   :members:

.. autoclass:: NonOrthogonalCorrection
   :members:

.. autoclass:: NonOrthogonalDirichletCorrection
   :members:

.. autoclass:: LeastSquaresMisfit
   :members:

.. autoclass:: LeastSquaresDirichletMisfit
   :members:

.. autoclass:: LeastSquaresNeumannMisfit
   :members:

.. autoclass:: HybridDiffusion
   :members:

.. autoclass:: HybridStabilization
   :members:
```

## Interfaces

```{eval-rst}
.. autoclass:: InterfaceLagrangeMultiplier
   :members:

.. autoclass:: InterfacePenalty
   :members:

.. autoclass:: InterfacePenaltyEnergy
   :members:
```

## Flow

```{eval-rst}
.. autoclass:: Darcy
   :members:

.. autoclass:: Stokes
   :members:

.. autoclass:: Convection
   :members:

.. autoclass:: DarcyDrag
   :members:

.. autoclass:: ForchheimerDrag
   :members:

.. autoclass:: GradDiv
   :members:

.. autoclass:: NavierStokes
   :members:

.. autoclass:: Brinkman
   :members:

.. autoclass:: BrinkmanForchheimer
   :members:
```

## Reactions

```{eval-rst}
.. autoclass:: Reaction
   :members:

.. autoclass:: RateReaction
   :members:

.. autofunction:: mass_action

.. autofunction:: arrhenius

.. autofunction:: butler_volmer
```

## Porous media

```{eval-rst}
.. autoclass:: PorousMedium
   :members:

.. autoclass:: FibrousMedium
   :members:
   :show-inheritance:

.. autodata:: sumfem.models.porous.BRUGGEMAN_EXPONENT

.. autofunction:: bruggeman

.. autofunction:: kozeny_carman

.. autofunction:: kozeny_carman_permeability

.. autofunction:: ergun_coefficient
```

## Operators

```{eval-rst}
.. autofunction:: adjoint_flux

.. autofunction:: apply_coefficient

.. autofunction:: diffusivity_weight

.. autofunction:: facet_size

.. autofunction:: normal_projection

.. autofunction:: restricted

.. autofunction:: tangential_projection

.. autofunction:: upwind_weight

.. autofunction:: weighted_average

.. autodata:: ViscousFlux
```
