"""Helpers for writing the expressions of models."""

from __future__ import annotations

import collections.abc

import ufl
from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering
from ufl.algorithms.apply_derivatives import apply_derivatives

from sumfem.symbolic import as_expr

__all__ = [
    "ViscousFlux",
    "adjoint_flux",
    "apply_coefficient",
    "diffusivity_weight",
    "facet_size",
    "normal_outer",
    "normal_projection",
    "restricted",
    "tangential_projection",
    "upwind_weight",
    "weighted_average",
]


ViscousFlux = collections.abc.Callable[
    [ufl.core.expr.Expr, ufl.core.expr.Expr], ufl.core.expr.Expr
]
"""A viscous flux ``F(u, grad_u)`` of an equation ``-div(F(u, grad(u))) = f``."""


def apply_coefficient(
    coefficient: ufl.core.expr.Expr, vector: ufl.core.expr.Expr
) -> ufl.core.expr.Expr:
    """A scalar or matrix coefficient applied to a vector.

    Args:
        coefficient: A scalar, such as an isotropic diffusivity, or a matrix,
            such as an anisotropic one.
        vector: The vector, such as a gradient or a facet normal.

    Raises:
        ValueError: If the coefficient is neither a scalar nor a matrix.
    """
    rank = len(coefficient.ufl_shape)
    if rank == 0:
        return coefficient * vector
    if rank == 2:
        return ufl.dot(coefficient, vector)
    raise ValueError(
        "A coefficient must be a scalar or a matrix, "
        f"got shape {coefficient.ufl_shape}."
    )


def facet_size(domain: ufl.Mesh) -> ufl.core.expr.Expr:
    r"""The volume of a cell over the area of its facet, a size normal to it.

    With the Jacobian :math:`J` of the cell :math:`K`, the Jacobian
    :math:`J_F` of its facet :math:`F` and the reference cell :math:`\hat K`
    and facet :math:`\hat F`,

    .. math::
       :label: facet-size

       \begin{aligned}
         h_F &= \frac{|K|}{|F|}
           = \frac{|\det J|\, |\hat K|}{|\det J_F|\, |\hat F|}.
       \end{aligned}

    The ratio is exact on affine cells. On other cells, e.g. quadrilaterals,
    where FFCx evaluates neither ``CellVolume`` nor ``FacetArea``, it is the
    local ratio at each point. On intervals a facet is a point, of area one.

    Args:
        domain: The mesh.

    Returns:
        The size, an expression of the facets.
    """
    volume = abs(
        ufl.JacobianDeterminant(domain) * ufl.geometry.ReferenceCellVolume(domain)
    )
    if domain.topological_dimension == 1:
        return volume
    area = abs(
        ufl.geometry.FacetJacobianDeterminant(domain)
        * ufl.geometry.ReferenceFacetVolume(domain)
    )
    return volume / area


def adjoint_flux(
    flux: ViscousFlux,
    quantity: ufl.core.expr.Expr,
    test: ufl.core.expr.Expr,
    value: ufl.core.expr.Expr | None = None,
) -> ufl.core.expr.Expr:
    r"""The adjoint flux of a viscous flux at the gradient of a test function.

    With the homogeneity tensor of `Houston and Sime (2018)
    <https://doi.org/10.1137/17M1129751>`_,

    .. math::
       :label: homogeneity-tensor

       \begin{aligned}
         \mathbb{G}(v, \nabla q) &:= \frac{\partial \mathbf{F}(v, \mathbf{X})}
           {\partial \mathbf{X}} \bigg|_{\mathbf{X} = \nabla q},
       \end{aligned}

    the adjoint flux is the flux of the adjoint
    :math:`-\nabla \cdot (\mathbb{G}^\top \nabla w)` of the linearized
    diffusion. It is computed without forming the tensor:

    .. math::
       :label: adjoint-flux

       \begin{aligned}
         \mathbb{G}(v, \nabla q)^\top \nabla w
           &= \frac{\partial}{\partial \mathbf{X}}
             \left( \mathbf{F}(v, \mathbf{X}) : \nabla w \right)
             \bigg|_{\mathbf{X} = \nabla q}.
       \end{aligned}

    For a flux :math:`\mathbb{G} \nabla u` with a symmetric tensor, it is
    :math:`\mathbb{G} \nabla w`, e.g. :math:`\kappa \nabla w`.

    Args:
        flux: The viscous flux :math:`\mathbf{F}`.
        quantity: The quantity :math:`q` whose gradient the derivative is
            taken at.
        test: The test function :math:`w`.
        value: The first argument :math:`v` of the flux, e.g. a boundary
            value. Defaults to the quantity.

    Returns:
        The adjoint flux, an expression of the cells.
    """
    first = quantity if value is None else value
    X = ufl.variable(ufl.grad(quantity))
    tested = ufl.inner(flux(first, X), ufl.grad(test))
    # Differentiation needs the algebra in index notation
    return apply_derivatives(ufl.diff(apply_algebra_lowering(tested), X))


def normal_outer(w: ufl.core.expr.Expr, n: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    """``w (x) n``, which is ``w n`` for a scalar ``w``."""
    return w * n if w.ufl_shape == () else ufl.outer(w, n)


def normal_projection(
    vector: ufl.core.expr.Expr, normal: ufl.core.expr.Expr
) -> ufl.core.expr.Expr:
    """The normal component ``(n (x) n) w = (w . n) n`` of a vector ``w``."""
    return ufl.dot(vector, normal) * normal


def tangential_projection(
    vector: ufl.core.expr.Expr, normal: ufl.core.expr.Expr
) -> ufl.core.expr.Expr:
    """The tangential component ``(I - n (x) n) w`` of a vector ``w``."""
    return vector - normal_projection(vector, normal)


def restricted(expr: ufl.core.expr.Expr, side: str) -> ufl.core.expr.Expr:
    """An expression restricted to a side of interior facets.

    UFL restricts only expressions of the mesh, so a constant is returned as
    it is.

    Args:
        expr: The expression, of the cells.
        side: The side, ``"+"`` or ``"-"``.

    Returns:
        The value of the expression on that side.
    """
    if ufl.domain.extract_domains(expr):
        return expr(side)
    return expr


def weighted_average(
    quantity: ufl.core.expr.Expr, weight: ufl.core.expr.Expr | float = 0.5
) -> ufl.core.expr.Expr:
    r"""The weighted average of a quantity on an interior facet.

    With the weight :math:`\omega` of the ``"+"`` side :math:`K^+` of a facet,

    .. math::
       :label: dg-weighted-average

       \begin{aligned}
         \{q\}_\omega &= \omega\, q^+ + (1 - \omega)\, q^-,
       \end{aligned}

    the ordinary average for :math:`\omega = 1/2`. The weights of the two
    sides sum to one, so that the average of a continuous quantity is the
    quantity itself.

    Args:
        quantity: The quantity :math:`q`, an expression of the cells.
        weight: The weight :math:`\omega` of the ``"+"`` side, an expression
            of the interior facets.

    Returns:
        The weighted average, an expression of the interior facets.
    """
    omega = as_expr(weight)
    return omega * restricted(quantity, "+") + (1 - omega) * restricted(quantity, "-")


def diffusivity_weight(diffusivity: ufl.core.expr.Expr | float) -> ufl.core.expr.Expr:
    r"""The weight of the ``"+"`` side of a facet, from the other side's diffusivity.

    With the diffusivities :math:`\kappa^\pm` of the two sides of an interior
    facet, the weight of `Burman and Zunino (2006)
    <https://doi.org/10.1137/050634736>`_ is

    .. math::
       :label: diffusivity-weight

       \begin{aligned}
         \omega &= \frac{\kappa^-}{\kappa^+ + \kappa^-}.
       \end{aligned}

    With this weight, the average :eq:`dg-weighted-average` leans to the side
    of the smaller diffusivity. Where the diffusivity is continuous, the
    weight is one half, and the average is the ordinary one.

    Args:
        diffusivity: The scalar diffusivity :math:`\kappa`, an expression of
            the cells.

    Returns:
        The weight of the ``"+"`` side, an expression of the interior facets.
    """
    kappa = as_expr(diffusivity)
    kappa_p, kappa_m = restricted(kappa, "+"), restricted(kappa, "-")
    return kappa_m / (kappa_p + kappa_m)


def upwind_weight(normal_velocity: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    r"""The weight of the side of a facet that the flow comes from.

    With the normal velocity :math:`b = \boldsymbol{\beta} \cdot \mathbf{n}`
    along the normal out of a side,

    .. math::
       :label: upwind-weight

       \begin{aligned}
         \omega_\uparrow &= \frac{1 + \operatorname{sign} b}{2}.
       \end{aligned}

    The weight is one where the flow leaves that side, which is then
    upstream, zero where the flow enters it, and one half where the flow is
    tangential. In :eq:`dg-weighted-average`, :math:`\{u\}_{\omega_\uparrow}`
    is the upstream value of :math:`u`, and
    :math:`\{w\}_{1 - \omega_\uparrow}` the downstream value of :math:`w`.

    Args:
        normal_velocity: The normal velocity :math:`b`, along the normal out
            of the ``"+"`` side on interior facets, or out of the domain on
            the boundary.

    Returns:
        The weight of that side.
    """
    return (1 + ufl.sign(normal_velocity)) / 2
