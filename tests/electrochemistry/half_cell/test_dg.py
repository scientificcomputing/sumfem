"""The half-cells with discontinuous concentrations."""

import dolfinx.mesh
import numpy as np
import pytest
import sympy.physics.units as syu
import ufl

from sumfem.discrete import DomainMaps, discretize
from sumfem.electrochemistry import (
    DiscontinuousHalfCell,
    FiberCorrelation,
    FiniteVolumeHalfCell,
    HybridFiniteVolumeHalfCell,
    RedoxHalfCell,
)
from sumfem.error_handling import ComponentError
from sumfem.post_processing import function_range
from sumfem.solvers import BDF, Simulation
from sumfem.symbolic import Clock, Domain, Field, build_system

CURRENT = -50.0
"""A charging current density, in A/m^2."""

OPTIONS = {"snes_atol": 1e-8, "snes_rtol": 1e-12, "snes_stol": 1e-14}
"""Newton's tolerances, tight enough for balances to many digits."""

TRIANGLE = dolfinx.mesh.CellType.triangle
"""The cells of the rectangles: piecewise constants need simplices."""


def run_charge(reference, marked, steps, current=CURRENT, **options):
    """Charge a half-cell for some steps from rest.

    Args:
        reference: The fixtures of the examples.
        marked: The marked mesh.
        steps: The number of steps, each of a tenth of a second.
        current: The current density.
        options: More arguments of the half-cell.

    Returns:
        The cell, its discretization, and its voltage and state of charge
        after each step.
    """
    domain = Domain.from_mesh("cell", marked.mesh)
    cell = reference.half_cell(domain, **options)
    if isinstance(cell, RedoxHalfCell):
        conditions = cell.inlet_conditions("Membrane")
    elif isinstance(cell, HybridFiniteVolumeHalfCell):
        conditions = cell.inlet_conditions()
    else:
        conditions = []
    disc = discretize(
        [cell.model, *conditions],
        DomainMaps({domain: marked}),
        max_quadrature_degree=reference.QUADRATURE_DEGREE,
    )
    cell.initialize(disc)
    simulation = Simulation(
        disc,
        cell.model,
        conditions,
        clock=Clock(domain, dt=0.1),
        scheme=BDF(1),
        petsc_options=OPTIONS,
    )
    disc.set({cell.current: current})
    history = []
    simulation.run(
        num_steps=steps,
        callback=lambda t, step: history.append(
            (cell.voltage(disc), cell.state_of_charge(disc))
        ),
    )
    return cell, disc, np.array(history)


def test_a_galvanostatic_cell_holds_the_membrane_potential_on_average(reference):
    """The gauge keeps the mean electrolyte potential on the membrane at zero
    while the cell charges, so that the voltage is the mean solid potential on
    the current collector. The cell's own means agree."""
    marked = reference.rectangle(cell_type=TRIANGLE)
    cell, disc, history = run_charge(reference, marked, 2, cls=FiniteVolumeHalfCell)
    domain = cell.phi_l.domain

    def mean(field, marker):
        area = disc.assemble_scalar(1.0 * domain.ds(marker))
        return disc.assemble_scalar(field * domain.ds(marker)) / area

    assert abs(mean(cell.phi_l, "Membrane")) < 1e-12
    assert history[-1, 0] == pytest.approx(
        mean(cell.phi_s, "CurrentCollector"), abs=1e-12
    )
    assert cell.membrane_potential(disc) == pytest.approx(
        mean(cell.phi_l, "Membrane"), abs=1e-14
    )
    assert cell.collector_potential(disc) == pytest.approx(
        mean(cell.phi_s, "CurrentCollector"), rel=1e-14
    )


def fit_markers(cell, ion: str) -> set[int]:
    """Return the ids of the facet markers of the boundary integrals of an ion's fit.

    Args:
        cell: A finite volume half-cell named "cell".
        ion: The name of the ion.

    Returns:
        The ids of the facet markers.
    """
    components = {c.name: c for c in cell.model.components}
    fit = components[f"cell_{ion}_transport_gradient"]
    ids: set[int] = set()
    for integral in fit.form.integrals():
        if integral.integral_type() == "exterior_facet":
            ids.update(np.atleast_1d(integral.subdomain_id()).tolist())
    return ids


def test_the_membrane_is_a_wall_of_the_fit_of_ions_that_do_not_cross_it(reference):
    """Ions neither cross the membrane nor, in a supported electrolyte,
    migrate, so they have no flux of diffusion there, and the fit of their
    gradients takes the membrane as a wall. Protons that cross the membrane,
    and the ions of a dilute electrolyte, which migrate, have no condition
    there."""
    domain = Domain("cell", "tetrahedron")
    membrane = set(domain.marker_ids(["Membrane"], "facet"))
    walls = set(domain.marker_ids(["Walls"], "facet"))
    supported = reference.half_cell(
        domain,
        cls=FiniteVolumeHalfCell,
        walls=("Walls",),
        ions=reference.IONS[:4],
        conductivity=500.0 * syu.siemens / syu.m,
        proton_flux=True,
    )
    dilute = reference.half_cell(domain, cls=FiniteVolumeHalfCell, walls=("Walls",))
    assert membrane | walls <= fit_markers(supported, "V2")
    assert walls <= fit_markers(supported, "H")
    assert not membrane & fit_markers(supported, "H")
    assert walls <= fit_markers(dilute, "V2")
    assert not membrane & fit_markers(dilute, "V2")


def test_the_options_of_discontinuous_concentrations(reference):
    """The cells check their options and name their models.

    - Finite volumes have piecewise constants and a gradient per
      concentration, named after it, and need simplices.
    - The discontinuous cell has elements of degree one or higher, and the
      symmetry terms of the charge.
    - Both take inlet values through facet integrals, and refuse an outlet
      without an inlet, a proton flux through the inlet, and fields of
      another element.
    """
    line = Domain("cell", "interval")
    with pytest.raises(ValueError, match="degree of one or higher"):
        reference.half_cell(line, cls=DiscontinuousHalfCell, concentration_degree=0)
    with pytest.raises(ComponentError, match="simplices"):
        reference.half_cell(Domain("cell", "quadrilateral"), cls=FiniteVolumeHalfCell)
    with pytest.raises(ValueError, match="on the inlet"):
        reference.half_cell(
            line, cls=FiniteVolumeHalfCell, inlet=("Membrane",), walls=("Membrane",)
        )
    with pytest.raises(ValueError, match="two conditions"):
        reference.half_cell(
            line, cls=FiniteVolumeHalfCell, inlet=("Membrane",), proton_flux=True
        )
    for cls, element in (
        (FiniteVolumeHalfCell, ("DG", 1)),
        (DiscontinuousHalfCell, ("DG", 0)),
    ):
        with pytest.raises(ComponentError, match="discontinuous element"):
            reference.half_cell(
                line, cls=cls, concentrations={"V2": Field("c_V2", line, element)}
            )
    cell = reference.half_cell(line, cls=FiniteVolumeHalfCell, inlet=("Membrane",))
    assert cell.concentrations["V2"].ufl_element().embedded_superdegree == 0
    assert set(cell.gradients) == set(cell.concentrations)
    assert cell.gradients["V2"].name == "grad_c_V2"
    assert cell.gradients["V2"].ufl_shape == (1,)
    names = {c.name for c in cell.model.components}
    terms = ("drift", "diffusion", "correction", "gradient", "inlet", "inflow")
    assert {f"cell_V2_transport_{term}" for term in terms} <= names
    rectangle = Domain("cell", "triangle")
    velocity = ufl.as_vector((0.0, 1e-7))
    for cls in (FiniteVolumeHalfCell, DiscontinuousHalfCell):
        with pytest.raises(ValueError, match="need an inlet"):
            reference.half_cell(
                rectangle,
                cls=cls,
                velocity=velocity,
                mass_transfer=FiberCorrelation(),
                outlet=("Outlet",),
            )
    cell = reference.half_cell(
        rectangle,
        cls=DiscontinuousHalfCell,
        velocity=velocity,
        mass_transfer=FiberCorrelation(),
        outlet=("Outlet",),
        inlet=("Inlet",),
    )
    assert cell.concentrations["V2"].ufl_element().embedded_superdegree == 1
    names = {c.name for c in cell.model.components}
    assert {"cell_electrolyte_facets", "cell_electrolyte_inlet"} <= names


def test_the_options_of_the_hybrid_cell(reference):
    """The hybrid cell has piecewise constants with Crouzeix-Raviart facet
    unknowns, named after them, needs simplices and an inlet with an outlet,
    fixes the facet unknowns on the inlet, and passes the protons' flux
    through the membrane to their facet unknowns."""
    cls = HybridFiniteVolumeHalfCell
    with pytest.raises(ComponentError, match="simplices"):
        reference.half_cell(Domain("cell", "quadrilateral"), cls=cls)
    rectangle = Domain("cell", "triangle")
    velocity = ufl.as_vector((0.0, 1e-7))
    with pytest.raises(ValueError, match="need an inlet"):
        reference.half_cell(
            rectangle,
            cls=cls,
            velocity=velocity,
            mass_transfer=FiberCorrelation(),
            outlet=("Outlet",),
        )
    cell = reference.half_cell(
        rectangle,
        cls=cls,
        velocity=velocity,
        mass_transfer=FiberCorrelation(),
        outlet=("Outlet",),
        inlet=("Inlet",),
        proton_flux=True,
    )
    facets = cell.facet_concentrations
    assert set(facets) == set(cell.concentrations)
    assert facets["V2"].name == "c_V2_facets"
    assert facets["V2"].ufl_element().family_name == "CR"
    conditions = cell.inlet_conditions()
    assert {bc.field for bc in conditions} == set(facets.values())
    names = {c.name for c in cell.model.components}
    terms = ("drift", "diffusion_facets", "diffusion_stabilization", "inflow")
    assert {f"cell_V2_transport_{term}" for term in terms} <= names
    proton_flux = next(c for c in cell.model.components if c.name == "cell_proton_flux")
    assert facets["H"] in proton_flux.fields
    assert reference.half_cell(rectangle, cls=cls).inlet_conditions() == []


@pytest.mark.parametrize(
    "cls", [FiniteVolumeHalfCell, HybridFiniteVolumeHalfCell, DiscontinuousHalfCell]
)
def test_the_units_of_a_discontinuous_cell_with_flow(reference, cls):
    """A cell with a flow, an inlet and an outlet has consistent units, also
    with the time derivatives of backward Euler, and builds with its equations
    scaled."""
    rectangle = Domain("cell", "triangle")
    velocity = Field(
        "u", rectangle, ("Lagrange", 1, (2,)), unit=syu.m / syu.second, scale=1e-4
    )
    cell = reference.half_cell(
        rectangle,
        cls=cls,
        velocity=velocity,
        mass_transfer=FiberCorrelation(),
        outlet=("Outlet",),
        inlet=("Inlet",),
    )
    build_system(cell.model, check_units=True)
    substitutions = BDF(1).substitutions(cell.model)
    build_system(cell.model, substitutions=substitutions, check_units=True)
    build_system(cell.model, factorize_equations=True)


@pytest.mark.parametrize(
    "cls", [FiniteVolumeHalfCell, HybridFiniteVolumeHalfCell, DiscontinuousHalfCell]
)
def test_a_closed_discontinuous_cell_conserves_vanadium(reference, cls):
    """Without flow or inlet, the reaction turns as much V3+ into V2+ as the
    charge passed over Faraday's constant."""
    marked = reference.rectangle(cell_type=TRIANGLE)
    cell, disc, _ = run_charge(reference, marked, steps=2, cls=cls)
    domain = cell.phi_s.domain
    porosity = cell.electrode.porosity
    amount = {
        ion: disc.assemble_scalar(porosity * cell.concentrations[ion] * domain.dx())
        for ion in ("V2", "V3")
    }
    reservoir = {ion: cell.reservoir_concentration(ion) for ion in ("V2", "V3")}
    volume = disc.assemble_scalar(porosity * domain.dx())
    membrane = disc.assemble_scalar(1.0 * domain.ds("Membrane"))
    F = float(disc.value(cell.electrolyte.F))
    passed = -CURRENT * membrane * 0.2 / F
    made = amount["V2"] - reservoir["V2"] * volume
    total = amount["V2"] + amount["V3"] - (reservoir["V2"] + reservoir["V3"]) * volume
    assert made == pytest.approx(passed, rel=1e-8)
    assert abs(total) < 1e-10 * amount["V2"]


@pytest.mark.parametrize(
    "cls", [FiniteVolumeHalfCell, HybridFiniteVolumeHalfCell, DiscontinuousHalfCell]
)
def test_a_uniform_state_stays_uniform_in_a_flow_with_divergence(reference, cls):
    """At rest, the reservoir's concentrations stay uniform in a flow with
    divergence, as the discrete flows of the demos have."""
    marked = reference.rectangle(cell_type=TRIANGLE)
    domain = Domain.from_mesh("cell", marked.mesh)
    x = ufl.SpatialCoordinate(domain)
    velocity = ufl.as_vector((0.0, 1e-4 * (1.0 + x[1] / reference.H)))
    cell, disc, _ = run_charge(
        reference,
        marked,
        steps=2,
        current=0.0,
        velocity=velocity,
        mass_transfer=FiberCorrelation(),
        outlet=("Outlet",),
        cls=cls,
        inlet=("Inlet",),
    )
    for ion, c in cell.concentrations.items():
        low, high = function_range(disc.function(c))
        reservoir = cell.reservoir_concentration(ion)
        assert low == pytest.approx(reservoir, rel=1e-9)
        assert high == pytest.approx(reservoir, rel=1e-9)


@pytest.mark.parametrize("cls", [FiniteVolumeHalfCell, DiscontinuousHalfCell])
def test_a_discontinuous_1d_cell_approaches_the_continuous_one(reference, cls):
    """With the reservoir concentrations at the membrane as facet integrals,
    against Dirichlet conditions for continuous concentrations:

    - the difference in the state of charge falls at first order;
    - the voltages agree to within a microvolt on every mesh.
    """
    differences = []
    for cells in (10, 20, 40):
        marked = reference.interval(num_cells=cells)
        _, _, continuous = run_charge(reference, marked, steps=3)
        _, _, discontinuous = run_charge(
            reference, marked, steps=3, cls=cls, inlet=("Membrane",)
        )
        differences.append(np.abs(continuous - discontinuous).max(axis=0))
    voltage, charge = np.array(differences).T
    assert np.log2(charge[:-1] / charge[1:]).min() > 1 - 0.15
    assert voltage.max() < 1e-6
