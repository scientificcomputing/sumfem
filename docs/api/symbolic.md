# The symbolic layer

```{eval-rst}
.. automodule:: sumfem.symbolic
```

## Domains and coordinate systems

```{eval-rst}
.. autoclass:: Domain
   :members:

.. autoclass:: Subdomain
   :members:

.. autoclass:: CoordinateSystem
   :members:

.. autoclass:: Cartesian
   :members:

.. autoclass:: Cylindrical
   :members:

.. autoclass:: Spherical
   :members:

.. autoclass:: Weighted
   :members:

.. autofunction:: apply_coordinates
```

## Fields, parameters and known coefficients

```{eval-rst}
.. autoclass:: Field
   :members:

.. autoclass:: Parameter
   :members:

.. autoclass:: KnownCoefficient
   :members:

.. autoclass:: Indicator
   :members:

.. autoclass:: CellCentroid
   :members:

.. autofunction:: sumfem.symbolic.domains.interpolation_in_forms

.. autofunction:: as_expr

.. autofunction:: value_at_defaults
```

## Components

```{eval-rst}
.. autoclass:: Component
   :members:

.. autofunction:: input_or_parameter

.. autofunction:: expression_or_parameter

.. autodata:: ExpressionOrValue

.. autodata:: ExpressionOrDefault

.. autoclass:: Residual
   :members:

.. autoclass:: ResidualSum
   :members:

.. autoclass:: Jacobian
   :members:

.. autoclass:: JacobianSum
   :members:

.. autoclass:: Functional
   :members:

.. autoclass:: FunctionalSum
   :members:
```

## Models from plain UFL

```{eval-rst}

.. autoclass:: UFLResidual
   :members:
```

## Systems and sequences

```{eval-rst}
.. autoclass:: System
   :members:

.. autofunction:: build_system

.. autofunction:: sumfem.symbolic.system.with_residual_degrees

.. autodata:: sumfem.symbolic.system.RESIDUAL_DEGREE

.. autoclass:: Sequential
   :members:
```

## Time

```{eval-rst}
.. autoclass:: Clock
   :members:

.. autofunction:: Dt
```

## Boundary conditions

```{eval-rst}
.. autoclass:: DirichletBC
   :members:
```

## Transfers

```{eval-rst}
.. autoclass:: Transfer
   :members:

.. autoclass:: Assignment
   :members:

.. autoclass:: Interpolation
   :members:

.. currentmodule:: sumfem.symbolic.transfer

.. autodata:: Transferable

.. currentmodule:: sumfem.symbolic
```

## Units and dimensional analysis

```{eval-rst}
.. autofunction:: check_units

.. autofunction:: equation_dimensions

.. autofunction:: equation_scales

.. autofunction:: pi_groups

.. autoclass:: PiGroup
   :members:

.. autoexception:: UnitError

.. currentmodule:: sumfem.symbolic.constants

.. autodata:: BOLTZMANN

.. currentmodule:: sumfem.symbolic.constants

.. autodata:: FARADAY

.. currentmodule:: sumfem.symbolic.constants

.. autodata:: GAS_CONSTANT

.. currentmodule:: sumfem.symbolic

.. autofunction:: boltzmann_constant

.. currentmodule:: sumfem.symbolic.si

.. autodata:: CONCENTRATION

.. autodata:: DENSITY

.. autodata:: DIFFUSIVITY

.. autodata:: PERMEABILITY

.. autodata:: VISCOSITY

.. currentmodule:: sumfem.symbolic
```

## Errors

```{eval-rst}
.. autoexception:: ComponentError

.. autoexception:: SystemBuildError
```
