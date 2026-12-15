# Electrochemistry

```{eval-rst}
.. automodule:: sumfem.electrochemistry
```

## Materials

```{eval-rst}
.. automodule:: sumfem.electrochemistry.materials

.. currentmodule:: sumfem.electrochemistry
```

### Electrolytes

```{eval-rst}
.. autoclass:: Electrolyte
   :members:

.. autoclass:: Ion
   :members:

.. autoclass:: SupportedElectrolyte
   :members:

.. autofunction:: check_balance

.. autofunction:: check_transported

.. autofunction:: complete_by_electroneutrality
```

### Redox couples

```{eval-rst}
.. autoclass:: RedoxCouple
   :members:
```

### Porous electrodes

```{eval-rst}
.. autoclass:: PorousElectrode
   :members:

.. autoclass:: Region
   :members:
```

## Models

```{eval-rst}
.. automodule:: sumfem.electrochemistry.models

.. currentmodule:: sumfem.electrochemistry
```

### Charge and transport

```{eval-rst}
.. autoclass:: ElectrolyteConduction
   :members:

.. autoclass:: IonTransport
   :members:

.. autoclass:: NernstPlanck
   :members:

.. autoclass:: TransientNernstPlanck
   :members:
```

### Discontinuous concentrations

```{eval-rst}
.. autoclass:: FiniteVolumeNernstPlanck
   :members:

.. autoclass:: HybridNernstPlanck
   :members:

.. autoclass:: DiscontinuousNernstPlanck
   :members:
```

### Kinetics

```{eval-rst}
.. autoclass:: ElectrodeReaction
   :members:

.. autoclass:: ExchangeCurrentButlerVolmer
   :members:

.. autoclass:: ButlerVolmer
   :members:

.. autoclass:: NernstButlerVolmer
   :members:

.. autoclass:: MassTransfer
   :members:

.. autoclass:: FiberCorrelation
   :members:

.. autoclass:: PistonVelocity
   :members:

.. autoclass:: PowerLawMassTransfer
   :members:
```

### Membranes

```{eval-rst}
.. autoclass:: ProtonExchangeMembrane
   :members:

.. autoclass:: SchloeglFlow
   :members:

.. autoclass:: MembraneProtonFlux
   :members:
```

### Flow through the electrodes

```{eval-rst}
.. autoclass:: ElectrodeFlow
   :members:

.. autoclass:: DarcyFlow
   :members:

.. autoclass:: FlowSetup
   :members:
```

## Cells

```{eval-rst}
.. automodule:: sumfem.electrochemistry.cells

.. currentmodule:: sumfem.electrochemistry
```

### Half-cells

```{eval-rst}
.. autoclass:: HalfCell
   :members:

.. autoclass:: RedoxHalfCell
   :members:
   :show-inheritance:

.. autoclass:: FiniteVolumeHalfCell
   :members:
   :show-inheritance:

.. autoclass:: HybridFiniteVolumeHalfCell
   :members:
   :show-inheritance:

.. autoclass:: DiscontinuousHalfCell
   :members:
   :private-members: _create_charge_facets
   :show-inheritance:
```

### Full cells

```{eval-rst}
.. autoclass:: FullCell
   :members:

.. autoclass:: HalfCellSpec
   :members:

.. autoclass:: MembraneSpec
   :members:

.. autoclass:: FlowSpec
   :members:
   :exclude-members: model
```
