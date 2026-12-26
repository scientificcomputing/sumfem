"""Specification of finite elements for fields and known coefficients."""

import basix.ufl
import ufl
from ufl.finiteelement import AbstractFiniteElement

from ..error_handling import ComponentError
from .domains import Domain

__all__ = ["ElementSpec", "as_element", "check_discontinuous"]

ElementSpec = AbstractFiniteElement | str | tuple
"""An element given either as a Basix/UFL element, or as a tuple
``(family, degree)`` or ``(family, degree, shape)``. The family ``"Real"``
gives a Real element, for which the degree is ignored."""


def as_element(spec: ElementSpec, domain: Domain) -> AbstractFiniteElement:
    """Convert an element specification to an element on a domain's cell.

    Args:
        spec: An element, see :data:`ElementSpec`.
        domain: The :class:`~sumfem.symbolic.domains.Domain` the element is
            used on.
    """
    cell_type = domain.ufl_coordinate_element().cell_type
    if isinstance(spec, AbstractFiniteElement):
        el_cell = getattr(spec, "cell_type", None)
        if el_cell is not None and el_cell != cell_type:
            raise ComponentError(
                f"Element is defined on {el_cell.name}, "
                f"but domain {domain.name!r} has cells of type {cell_type.name}."
            )
        return spec
    if isinstance(spec, str):
        spec = (spec,)
    if not isinstance(spec, tuple) or not (1 <= len(spec) <= 3):
        raise TypeError(
            "Element must be a UFL element or a tuple (family, degree[, shape]), "
            f"got {spec!r}."
        )
    family = spec[0]
    degree = spec[1] if len(spec) > 1 else None
    shape = tuple(spec[2]) if len(spec) > 2 else ()
    if family.lower() == "real":
        return basix.ufl.real_element(cell_type, shape)
    if degree is None:
        raise TypeError(f"Element {spec!r} needs a degree.")
    # Without a shape, so that vector-valued families such as RT stay unblocked
    return basix.ufl.element(family, cell_type, degree, shape=shape or None)


def check_discontinuous(
    coefficient: ufl.Coefficient,
    what: str,
    min_degree: int = 0,
    max_degree: int | None = None,
) -> None:
    """Check that a coefficient has a discontinuous element of a given degree.

    The facet terms of discontinuous Galerkin and finite volume methods need
    a field without continuity between the cells, and often a degree: a
    two-point flux needs degree zero, and an interior penalty degree one or
    higher, whose consistency terms need a gradient in each cell.

    The degree is the highest polynomial degree of the element's functions,
    e.g. one for the lowest-order Raviart-Thomas element. An element is
    discontinuous only if Basix marks it so, e.g. ``("DG", 1)`` or
    ``basix.ufl.element("RT", cell, 1, discontinuous=True)``. Elements with
    continuous normal or tangential components, e.g. Raviart-Thomas and
    Nédélec, fail the check.

    Args:
        coefficient: The coefficient, e.g. a field given to a model.
        what: What the coefficient is, for the error message.
        min_degree: The lowest degree allowed.
        max_degree: The highest degree allowed. ``None`` for no bound.

    Raises:
        ComponentError: If the element is continuous, or of another degree.

    Example:
        The concentration of a finite volume scheme, piecewise constant::

            check_discontinuous(c, "The concentration", max_degree=0)
    """
    element = coefficient.ufl_element()
    # Only Basix elements say whether they are discontinuous
    discontinuous = getattr(element, "discontinuous", False)
    degree = element.embedded_superdegree
    # An element without a degree, such as a non-polynomial one, has none in range
    in_range = (
        degree is not None
        and degree >= min_degree
        and (max_degree is None or degree <= max_degree)
    )
    if discontinuous and in_range:
        return
    if max_degree is None:
        degrees = f"{min_degree} or higher"
    elif max_degree == min_degree:
        degrees = f"{min_degree}"
    else:
        degrees = f"{min_degree} to {max_degree}"
    raise ComponentError(
        f"{what} needs a discontinuous element of degree {degrees}, got {element}."
    )
