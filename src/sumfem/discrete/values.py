"""Assigning values to DOLFINx functions."""

from __future__ import annotations

from collections.abc import Callable

import dolfinx.fem
import numpy as np
import numpy.typing as npt

__all__ = ["Evaluation", "Value", "assign", "interpolate_expression"]

Value = (
    float
    | npt.ArrayLike
    | dolfinx.fem.Function
    | dolfinx.fem.Expression
    | Callable[[npt.NDArray[np.floating]], npt.ArrayLike]
)
"""A value for a function: a number, a constant array, another function, a
compiled expression, or a callable of the coordinates ``x``, of shape
``(3, num_points)``."""


def interpolate_expression(
    function: dolfinx.fem.Function, expression: dolfinx.fem.Expression
) -> None:
    """Interpolate a compiled expression into a function on all its cells.

    The expression is evaluated on the cells of the function's mesh, so its
    coefficients may live on other meshes that its entity maps reach, e.g. a
    parameter of the parent mesh in an expression on a submesh.
    ``dolfinx.fem.Function.interpolate`` requires the coefficients of an
    expression to share one mesh, see
    https://github.com/FEniCS/dolfinx/pull/4752

    Args:
        function: The function to set.
        expression: The expression, compiled at the interpolation points of
            the function's element.
    """
    mesh = function.function_space.mesh
    cell_map = mesh.topology.index_map(mesh.topology.dim)
    cells = np.arange(cell_map.size_local + cell_map.num_ghosts, dtype=np.int32)
    size = expression.value_size
    values = expression.eval(mesh, cells).reshape(cells.size, -1, size)
    function._cpp_object.interpolate_f(
        np.ascontiguousarray(values.transpose(2, 0, 1).reshape(size, -1)), cells
    )


def assign(function: dolfinx.fem.Function, value: Value, factor: float = 1.0) -> None:
    """Set the values of a function.

    Args:
        function: The function to set.
        value: See :data:`Value`. A number sets every component. A constant
            array sets each component, and must have the function's value
            shape.
        factor: Factor applied after assigning, e.g. to convert the value to
            SI base units.

    Raises:
        ValueError: If a constant array has the wrong shape.
    """
    if isinstance(value, dolfinx.fem.Expression):
        interpolate_expression(function, value)
    elif isinstance(value, dolfinx.fem.Function) or callable(value):
        function.interpolate(value)
    else:
        array = np.asarray(value, dtype=function.x.array.dtype)
        shape = function.ufl_shape
        bs = function.function_space.dofmap.index_map_bs
        if array.ndim == 0:
            function.x.array[:] = array
        elif array.shape != shape:
            raise ValueError(
                f"Value for {function.name!r} has shape {array.shape}, "
                f"expected {shape}."
            )
        elif bs == array.size:
            # One value per component at every degree of freedom. Ghost
            # entries are set too, so no scatter is needed.
            function.x.array[:] = np.tile(array.ravel(), function.x.array.size // bs)
        else:
            function.interpolate(
                lambda x: np.broadcast_to(
                    array.reshape(-1, 1), (array.size, x.shape[1])
                )
            )
    if factor != 1.0:
        function.x.array[:] *= factor


class Evaluation:
    """A compiled expression kept to be evaluated into a function again.

    The values of the expression's inputs may change between evaluations,
    e.g. the time in a boundary value, or the temperature in an update of a
    liquid fraction.

    Args:
        function: The function written into.
        expression: The expression, compiled at the function's
            interpolation points.
    """

    _function: dolfinx.fem.Function
    """The function written into."""

    _expression: dolfinx.fem.Expression
    """The compiled expression."""

    def __init__(
        self, function: dolfinx.fem.Function, expression: dolfinx.fem.Expression
    ):
        self._function = function
        self._expression = expression

    @property
    def function(self) -> dolfinx.fem.Function:
        """The function written into."""
        return self._function

    @property
    def expression(self) -> dolfinx.fem.Expression:
        """The compiled expression."""
        return self._expression

    def __call__(self) -> None:
        """Evaluate the expression with the current inputs into the function."""
        interpolate_expression(self._function, self._expression)
        self._function.x.scatter_forward()
