"""Porous media and their resistance to flow."""

import pytest
import sympy.physics.units as syu

from sumfem.models import FibrousMedium, PorousMedium
from sumfem.symbolic import Domain, Parameter, value_at_defaults


def test_the_resistance_to_flow_is_given_or_follows_from_the_fibers():
    """A porous medium uses its permeability and Forchheimer coefficient as
    given; a fibrous medium derives them from Kozeny and Carman's and Ergun's
    relations."""
    domain = Domain("medium", "triangle")
    permeability = Parameter("k", domain, default=1e-10, unit=syu.m**2)
    rock = PorousMedium(
        "rock", domain, porosity=0.2, permeability=permeability, forchheimer=2e4
    )
    assert rock.permeability is permeability
    assert rock.domain is domain
    assert float(value_at_defaults(rock.forchheimer)) == pytest.approx(2e4)
    porosity, diameter, constant, length = 0.9, 1e-5, 5.55, 1e-4
    felt = FibrousMedium(
        "felt",
        domain,
        porosity=porosity,
        fiber_diameter=diameter * syu.m,
        kozeny_carman_constant=constant,
        pore_length=length * syu.m,
    )
    kozeny_carman = diameter**2 * porosity**3 / (constant * (1 - porosity) ** 2)
    ergun = 1.75 * (1 - porosity) / (length * porosity**3)
    assert float(value_at_defaults(felt.permeability)) == pytest.approx(kozeny_carman)
    assert float(value_at_defaults(felt.forchheimer)) == pytest.approx(ergun)
