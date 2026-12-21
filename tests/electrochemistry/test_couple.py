"""Redox couples check their reactions against the ions of an electrolyte."""

import pytest

from sumfem.electrochemistry import Ion, RedoxCouple

VANADIUM = (Ion("V2", 2, 2.4e-10), Ion("V3", 3, 2.4e-10))
"""The ions of the negative couple of a vanadium battery."""

POSITIVE = (
    Ion("VO", 2, 3.9e-10),
    Ion("VO2", 1, 3.9e-10),
    Ion("H", 1, 9.312e-9),
    Ion("H2O", 0, 2.3e-9),
)
"""The ions of the positive couple of a vanadium battery, with its protons
and water."""


def test_a_reaction_conserves_charge():
    """V2+ -> V3+ + e- conserves charge, and V2+ -> V3+ + 2 e- does not."""
    RedoxCouple("V2", "V3", 1e-7, -0.255, True).check(VANADIUM)
    with pytest.raises(ValueError, match="does not conserve charge"):
        RedoxCouple("V2", "V3", 1e-7, -0.255, True, electrons=2).check(VANADIUM)


def test_a_reaction_needs_its_protons_and_water():
    """VO2+ + H2O -> VO2+ + 2 H+ + e- conserves charge only with its protons,
    and needs the water among the ions."""
    reaction = {"reactants": {"VO": 1, "H2O": 1}, "products": {"VO2": 1, "H": 2}}
    RedoxCouple("VO", "VO2", 3e-9, 1.004, False, **reaction).check(POSITIVE)
    with pytest.raises(ValueError, match="does not conserve charge"):
        RedoxCouple("VO", "VO2", 3e-9, 1.004, False).check(POSITIVE)
    with pytest.raises(ValueError, match="has no ions"):
        RedoxCouple("VO", "VO2", 3e-9, 1.004, False, **reaction).check(POSITIVE[:3])


def test_the_reactants_hold_the_reduced_ion():
    with pytest.raises(ValueError, match="must hold the reduced ion"):
        RedoxCouple("V2", "V3", 1e-7, -0.255, True, reactants={"V3": 1})
