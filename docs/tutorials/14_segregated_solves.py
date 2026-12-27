# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.13.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# # Segregated solves
#
# This tutorial illustrates how to:
#
# - Select the equations of some fields from a model with
#   {py:meth}`equations_for <sumfem.symbolic.Residual.equations_for>`
# - Solve the selections in turn, each with the other fields fixed, in a
#   loop of our own
# - Compare this segregated solve with Newton's method on the coupled model
#
# A segregated solve splits a coupled problem into smaller problems, one for
# each field or group of fields, and solves them in turn until they agree.
# For nonlinear equations, this loop is the nonlinear block Gauss–Seidel
# method {cite}`OrtegaRheinboldt2000`. Many multiphysics codes couple their
# physics this way {cite}`Keyes2013` (Section 1.2, Algorithm 1). Each stage
# is smaller than the coupled system, but the stronger the coupling, the more
# iterations the loop needs.
#
# ## Two temperatures of a metal film
#
# A laser heats a thin metal film on a substrate. The laser deposits its
# energy in the electrons, which pass it on to the lattice. Electrons and
# lattice therefore have two temperatures, $T_e$ and $T_l$, coupled through
# the exchange of energy between them: the two-temperature model
# {cite}`Anisimov1974` (Eq. 2). We solve for its steady state. In steady
# state, the absorbed laser power must leave the metal, so the lattice loses
# heat to its surroundings, here the substrate, as in the steady
# two-temperature model of {cite}`DubiSivan2019`. The energy balance
# of the electrons in the film $\Omega$ is
#
# $$
#   -\nabla \cdot \left( \kappa_e \nabla T_e \right) + g (T_e - T_l) = S,
# $$ (segregated-strong-first)
#
# with the coupling constant $g$ and the absorbed laser power $S$. Below a
# critical temperature, the electron conductivity grows with the electron
# temperature and falls with the lattice temperature {cite}`Bonn2000`,
#
# $$
#   \kappa_e = \kappa_0 \frac{T_e}{T_l},
# $$ (segregated-conductivity)
#
# which makes the balance nonlinear. Heat diffuses much faster through the
# electrons than through the lattice, so the balance of the lattice has no
# conduction term {cite}`Bonn2000`:
#
# $$
#   -g (T_e - T_l) + h (T_l - T_0) = 0,
# $$ (segregated-strong-second)
#
# with the heat transfer coefficient $h$ to the substrate and the substrate
# temperature $T_0$. The edges of the film are insulated:
#
# $$
#   \mathbf{n} \cdot \nabla T_e = 0 \quad \text{on } \partial\Omega.
# $$ (segregated-insulated)
#
# We multiply each balance by a test function, and integrate the conduction
# term of the electrons by parts. By {eq}`segregated-insulated`, it leaves
# no boundary term. The weak form of the equation of $T_e$, with the test
# function $v_e$, is
#
# $$
#   F_e(T_e, T_l; v_e) = \int_\Omega \kappa_e \nabla T_e \cdot \nabla v_e
#   + g (T_e - T_l) v_e - S v_e \,\mathrm{d}x,
# $$ (segregated-first)
#
# and that of $T_l$, with the test function $v_l$, is
#
# $$
#   F_l(T_e, T_l; v_l) = \int_\Omega - g (T_e - T_l) v_l
#   + h (T_l - T_0) v_l \,\mathrm{d}x.
# $$ (segregated-second)
#
# We discretize both temperatures with the same finite element basis
# functions $\psi_j$ and collect their coefficients in the vectors
# $\mathbf{T}_e$ and $\mathbf{T}_l$:
#
# $$
#   \begin{aligned}
#     T_e &= \sum_j (\mathbf{T}_e)_j \, \psi_j, \\
#     T_l &= \sum_j (\mathbf{T}_l)_j \, \psi_j.
#   \end{aligned}
# $$ (segregated-expansion)
#
# Testing {eq}`segregated-first` and {eq}`segregated-second` with each basis
# function gives the residual vectors
#
# $$
#   \begin{aligned}
#     \left( \mathbf{F}_e(\mathbf{T}_e, \mathbf{T}_l) \right)_i
#     &:= F_e(T_e, T_l; \psi_i), \\
#     \left( \mathbf{F}_l(\mathbf{T}_e, \mathbf{T}_l) \right)_i
#     &:= F_l(T_e, T_l; \psi_i).
#   \end{aligned}
# $$ (segregated-residual-vectors)
#
# The conduction and the exchange lead to the stiffness matrix and the mass
# matrix of the basis:
#
# $$
#   \begin{aligned}
#     K_{ij} &:= \int_\Omega \nabla \psi_j \cdot \nabla \psi_i \,\mathrm{d}x, \\
#     M_{ij} &:= \int_\Omega \psi_j \, \psi_i \,\mathrm{d}x.
#   \end{aligned}
# $$ (segregated-stiffness-mass)

# +
from mpi4py import MPI

import dolfinx.mesh
import numpy as np
import ufl

from sumfem import discrete, solvers, symbolic
from sumfem.models import Diffusion, RateReaction, Source

# -

# The film is the unit square, and the temperatures are linear Lagrange
# fields on it. We scale the temperatures by the substrate temperature and
# choose all coefficients of order one, so the model is dimensionless. The
# coupling constant $g$ is a parameter, so that we can change it on the
# discretization later. The laser spot sits in the centre of the film.

domain = symbolic.Domain("film", "triangle")
T_e = symbolic.Field("T_e", domain, ("Lagrange", 1))
T_l = symbolic.Field("T_l", domain, ("Lagrange", 1))
g = symbolic.Parameter("g", domain, default=1.0)
kappa_0 = 1.0
h, T_0 = 1.0, 1.0
x = ufl.SpatialCoordinate(domain)
S = 5.0 * ufl.exp(-20.0 * ((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2))

# The model sums one component per term: the conduction in the electrons,
# the exchange as a
# {py:class}`RateReaction <sumfem.models.RateReaction>` that moves energy from
# the electrons to the lattice, the loss to the substrate, and the laser.

model = (
    Diffusion("electron_conduction", T_e, kappa_0 * T_e / T_l)
    + RateReaction("exchange", {T_e: 1}, {T_l: 1}, rate=g * (T_e - T_l))
    + RateReaction("substrate", {T_l: 1}, {}, rate=h * (T_l - T_0))
    + Source("laser", T_e, S)
)

# ## The equations of one field
#
# The model writes the equations of both fields. Its residual is the sum of
# these equations:
#
# $$
#   F(T_e, T_l; v_e, v_l) = F_e(T_e, T_l; v_e) + F_l(T_e, T_l; v_l).
# $$ (segregated-sum)
#
# The method {py:meth}`equations_for <sumfem.symbolic.Residual.equations_for>`
# keeps the terms in the test functions of the given fields. For the field
# $T_e$, the selection is the model with $v_l = 0$:
#
# $$
#   F(T_e, T_l; v_e, 0) = F_e(T_e, T_l; v_e).
# $$ (segregated-selection)

first = model.equations_for([T_e])
second = model.equations_for([T_l])
print("First stage:", [m.name for m in first.components])
print("Second stage:", [m.name for m in second.components])

# The first stage keeps the summands with a term in the equation of $T_e$.
# Because the exchange has terms in both equations, it appears in both
# stages. Each stage writes the equation of one field and uses the other:

print("Equations of the first stage:", [field.name for field in first.equations])
print("Fields of the first stage:", [field.name for field in first.fields])

# A system solves for the fields its component writes equations for, and
# takes the other fields as data. The system of the first stage therefore
# solves for $T_e$ with $T_l$ fixed.
#
# To select the terms, sumfem uses UFL's
# {py:class}`form splitter <ufl.algorithms.FormSplitter>`, the class behind
# {py:func}`ufl.extract_blocks`, which sets the test functions of the other
# fields to zero. A hand-written Jacobian or preconditioner of a summand keeps
# only its blocks in the selected fields.
#
# ## Newton's method on the coupled model
#
# One discretization holds the model and both stages, so that they share
# the functions of $T_e$ and $T_l$. The mesh is a uniform grid of the film.

mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 32, 32)
maps = discrete.DomainMaps({domain: discrete.MeshData(mesh)})
disc = discrete.discretize([model, first, second], maps)

# Newton's method solves the coupled model as the reference. Each Newton
# step solves a linear system with the Jacobian of the residual vectors
# {eq}`segregated-residual-vectors` for the updates of both coefficient
# vectors:
#
# $$
#   \begin{bmatrix} J_{ee} & J_{el} \\ J_{le} & J_{ll} \end{bmatrix}
#   \begin{bmatrix} \Delta \mathbf{T}_e \\ \Delta \mathbf{T}_l \end{bmatrix}
#   = -\begin{bmatrix} \mathbf{F}_e \\ \mathbf{F}_l \end{bmatrix}.
# $$ (segregated-newton)
#
# The blocks are the derivatives of the residual vectors:
#
# $$
#   \begin{aligned}
#     J_{ee} &:= \frac{\partial \mathbf{F}_e}{\partial \mathbf{T}_e}, &
#     J_{el} &:= \frac{\partial \mathbf{F}_e}{\partial \mathbf{T}_l}, \\
#     J_{le} &:= \frac{\partial \mathbf{F}_l}{\partial \mathbf{T}_e}, &
#     J_{ll} &:= \frac{\partial \mathbf{F}_l}{\partial \mathbf{T}_l}.
#   \end{aligned}
# $$ (segregated-jacobian-blocks)
#
# The entry $(i, j)$ of each block is the derivative of the weak form in the
# direction $\psi_j$, tested with $\psi_i$. By the chain rule, the
# derivatives of {eq}`segregated-first` contain the derivatives of the
# conductivity:
#
# $$
#   \begin{aligned}
#     \frac{\partial F_e}{\partial T_e}[\delta T_e; v_e]
#     &= \int_\Omega \kappa_e \nabla \delta T_e \cdot \nabla v_e
#       + \frac{\partial \kappa_e}{\partial T_e} \delta T_e
#         \nabla T_e \cdot \nabla v_e
#       + g \, \delta T_e \, v_e \,\mathrm{d}x, \\
#     \frac{\partial F_e}{\partial T_l}[\delta T_l; v_e]
#     &= \int_\Omega \frac{\partial \kappa_e}{\partial T_l} \delta T_l
#         \nabla T_e \cdot \nabla v_e
#       - g \, \delta T_l \, v_e \,\mathrm{d}x.
#   \end{aligned}
# $$ (segregated-jacobian-first)
#
# The weak form {eq}`segregated-second` is linear, so its derivatives do not
# depend on the temperatures:
#
# $$
#   \begin{aligned}
#     \frac{\partial F_l}{\partial T_e}[\delta T_e; v_l]
#     &= -\int_\Omega g \, \delta T_e \, v_l \,\mathrm{d}x, \\
#     \frac{\partial F_l}{\partial T_l}[\delta T_l; v_l]
#     &= \int_\Omega (g + h) \, \delta T_l \, v_l \,\mathrm{d}x.
#   \end{aligned}
# $$ (segregated-jacobian-second)
#
# Newton's method starts from the substrate temperature, because the
# conductivity of the electrons, {eq}`segregated-conductivity`, needs a
# lattice temperature above zero. For the comparison, we keep a copy of its
# solution and its number of iterations.

for field in (T_e, T_l):
    disc.function(field).x.array[:] = T_0
coupled_solver = solvers.Solver(disc[model])
coupled_solver.solve()
coupled = {field: disc.function(field).x.array.copy() for field in (T_e, T_l)}
print("Newton iterations of the coupled model:", coupled_solver.iterations)

# ## The segregated solve
#
# The segregated solve starts from the substrate temperature,
# $T_e^0 = T_l^0 = T_0$. Each iteration solves the first stage for $T_e$ with
# the previous $T_l$, and then the second stage for $T_l$ with the new $T_e$:
#
# $$
# \begin{aligned}
#   F_e(T_e^{n+1}, T_l^n; v_e) &= 0, \\
#   F_l(T_e^{n+1}, T_l^{n+1}; v_l) &= 0.
# \end{aligned}
# $$ (segregated-gauss-seidel)
#
# This iteration is the nonlinear block Gauss–Seidel method. Each stage has a
# {py:class}`Solver <sumfem.solvers.Solver>` of its own, which solves the
# nonlinear equation of its field with Newton's method. The Newton steps of
# the first stage use only the block $J_{ee}$ of
# {eq}`segregated-jacobian-blocks`, and those of the second stage only
# $J_{ll}$. The coupling blocks $J_{el}$ and $J_{le}$ act only through the
# loop. The loop stops when the change of the coefficient vectors, in the
# Euclidean norm, is below a tolerance relative to their norm. To measure how
# fast the loop converges, we divide the change of an iteration by that of
# the iteration before: the contraction. This ratio is taken halfway
# through the loop, because in the last iterations the stages no longer take
# a Newton step.


# +
def solve_segregated(stages, fields, tolerance=1e-10, max_iterations=500):
    """Solve the stages in turn until the fields no longer change.

    Args:
        stages: The solver of each stage, in the order to solve them.
        fields: The fields the stages solve for.
        tolerance: The change at convergence, relative to the fields.
        max_iterations: The most iterations.

    Returns:
        The number of iterations, and the change of each.

    Raises:
        RuntimeError: If the fields still change after the last iteration.
    """
    changes = []
    for iteration in range(1, max_iterations + 1):
        previous = [disc.function(field).x.petsc_vec.copy() for field in fields]
        for stage in stages:
            stage.solve()
        change, size = 0.0, 0.0
        for field, difference in zip(fields, previous):
            current = disc.function(field).x.petsc_vec
            difference.axpy(-1.0, current)
            change += difference.norm() ** 2
            size += current.norm() ** 2
        changes.append(np.sqrt(change))
        if changes[-1] < tolerance * np.sqrt(size):
            return iteration, changes
    raise RuntimeError(f"No convergence in {max_iterations} iterations.")


# -

# Each stage gets one solver, which the loop reuses.

stage_solvers = [solvers.Solver(disc[first]), solvers.Solver(disc[second])]
for field in (T_e, T_l):
    disc.function(field).x.array[:] = T_0
iterations, changes = solve_segregated(stage_solvers, (T_e, T_l))
print("Segregated iterations:", iterations)
middle = len(changes) // 2
print("Contraction per iteration:", changes[middle] / changes[middle - 1])

# The segregated solve reaches the solution of Newton's method on the coupled
# model:

difference = max(
    np.max(np.abs(disc.function(field).x.array - coupled[field]), initial=0.0)
    for field in (T_e, T_l)
)
print(
    "Largest difference to the coupled solve:",
    disc.comm.allreduce(difference, op=MPI.MAX),
)

# ## Convergence under stronger coupling
#
# The exchange couples the equations. For the mean temperatures $\bar T_e$
# and $\bar T_l$ over the film, each iteration of the segregated solve
# multiplies the change of the previous iteration by the contraction
#
# $$
#   \rho := \frac{g}{g + h},
# $$ (segregated-contraction)
#
# with the coupling constant $g$ of the exchange and the heat transfer
# coefficient $h$ to the substrate, from {eq}`segregated-strong-second`.
# Because the edges are insulated, conduction does not change the means. The
# exchange and the loss to the substrate alone therefore decide how fast the
# means converge. For a constant conductivity, the rest of the change
# shrinks faster, because conduction damps it, so $\rho$ then also sets the
# rate of the whole loop. A coupling much stronger than the loss brings the
# contraction close to one, and the loop then needs many iterations.
#
# ```{dropdown} Derivation of the contraction
# We denote the mean of a function $f$ over the film by
#
# $$
#   \bar f := \frac{1}{|\Omega|} \int_\Omega f \,\mathrm{d}x.
# $$ (segregated-mean)
#
# The constant $v_e = 1$ lies in every Lagrange space, so it is a test
# function of the discretization. Its gradient vanishes, so the conduction
# term of {eq}`segregated-first` drops out, whatever the conductivity. The
# first stage of {eq}`segregated-gauss-seidel` with $v_e = 1$, divided by
# $|\Omega|$, therefore relates the mean of the new $T_e$ to that of the
# previous $T_l$:
#
# $$
#   g (\bar T_e^{n+1} - \bar T_l^n) = \bar S.
# $$ (segregated-mean-first)
#
# The second stage with $v_l = 1$ relates the means of the new $T_e$ and the
# new $T_l$:
#
# $$
#   -g \bar T_e^{n+1} + (g + h) \bar T_l^{n+1} = h T_0.
# $$ (segregated-mean-second)
#
# These balances involve only the means, so they hold exactly, even though
# the conductivity is nonlinear. For $n \geq 1$, we write
# {eq}`segregated-mean-first` for the iterations $n$ and $n + 1$ and
# subtract the first from the second. The change of the mean of $T_e$ is
# then the change of the mean of $T_l$ one iteration earlier:
#
# $$
#   \bar T_e^{n+1} - \bar T_e^n = \bar T_l^n - \bar T_l^{n-1}.
# $$ (segregated-mean-change-first)
#
# In the same way, we write {eq}`segregated-mean-second` for the iterations
# $n$ and $n + 1$ and subtract the first from the second:
#
# $$
#   -g \left( \bar T_e^{n+1} - \bar T_e^n \right)
#   + (g + h) \left( \bar T_l^{n+1} - \bar T_l^n \right) = 0.
# $$ (segregated-mean-change-second)
#
# We solve {eq}`segregated-mean-change-second` for the change of the mean
# of $T_l$, and insert {eq}`segregated-mean-change-first` for the change of
# the mean of $T_e$:
#
# $$
#   \begin{aligned}
#     \bar T_l^{n+1} - \bar T_l^n
#     &= \frac{g}{g + h} \left( \bar T_e^{n+1} - \bar T_e^n \right) \\
#     &= \frac{g}{g + h} \left( \bar T_l^n - \bar T_l^{n-1} \right).
#   \end{aligned}
# $$ (segregated-mean-change)
#
# Both changes therefore shrink by {eq}`segregated-contraction` in each
# iteration. These balances hold for any conductivity, but they say nothing
# about the rest of the fields, and the loop measures the change of the
# whole fields.
#
# To find the rate of the whole fields, we write the stages
# {eq}`segregated-gauss-seidel` with the residual vectors
# {eq}`segregated-residual-vectors`:
#
# $$
#   \begin{aligned}
#     \mathbf{F}_e(\mathbf{T}_e^{n+1}, \mathbf{T}_l^n) &= \mathbf{0}, \\
#     \mathbf{F}_l(\mathbf{T}_e^{n+1}, \mathbf{T}_l^{n+1}) &= \mathbf{0}.
#   \end{aligned}
# $$ (segregated-nonlinear-stages)
#
# The solution $(\mathbf{T}_e^*, \mathbf{T}_l^*)$ of the coupled model
# satisfies
#
# $$
#   \begin{aligned}
#     \mathbf{F}_e(\mathbf{T}_e^*, \mathbf{T}_l^*) &= \mathbf{0}, \\
#     \mathbf{F}_l(\mathbf{T}_e^*, \mathbf{T}_l^*) &= \mathbf{0}.
#   \end{aligned}
# $$ (segregated-solution)
#
# We write each iterate as the solution plus its error:
#
# $$
#   \begin{aligned}
#     \mathbf{T}_e^n &= \mathbf{T}_e^* + \mathbf{e}_e^n, \\
#     \mathbf{T}_l^n &= \mathbf{T}_l^* + \mathbf{e}_l^n.
#   \end{aligned}
# $$ (segregated-errors)
#
# The blocks {eq}`segregated-jacobian-blocks` of the Jacobian at the
# solution are fixed matrices:
#
# $$
#   \begin{aligned}
#     A_{ee} &:= J_{ee}(\mathbf{T}_e^*, \mathbf{T}_l^*), &
#     A_{el} &:= J_{el}(\mathbf{T}_e^*, \mathbf{T}_l^*), \\
#     A_{le} &:= J_{le}(\mathbf{T}_e^*, \mathbf{T}_l^*), &
#     A_{ll} &:= J_{ll}(\mathbf{T}_e^*, \mathbf{T}_l^*).
#   \end{aligned}
# $$ (segregated-blocks-at-solution)
#
# We insert {eq}`segregated-errors` into the first equation of
# {eq}`segregated-nonlinear-stages` and expand it in a Taylor series about
# the solution, in the direction $(\mathbf{e}_e^{n+1}, \mathbf{e}_l^n)$. By
# {eq}`segregated-solution`, the term of order zero vanishes:
#
# $$
#   \begin{aligned}
#     \mathbf{0}
#     &= \mathbf{F}_e(\mathbf{T}_e^* + \mathbf{e}_e^{n+1},
#       \mathbf{T}_l^* + \mathbf{e}_l^n) \\
#     &= \mathbf{F}_e(\mathbf{T}_e^*, \mathbf{T}_l^*)
#       + A_{ee} \mathbf{e}_e^{n+1} + A_{el} \mathbf{e}_l^n
#       + \mathcal{O}\left( \lVert \mathbf{e} \rVert^2 \right) \\
#     &= A_{ee} \mathbf{e}_e^{n+1} + A_{el} \mathbf{e}_l^n
#       + \mathcal{O}\left( \lVert \mathbf{e} \rVert^2 \right).
#   \end{aligned}
# $$ (segregated-taylor-first)
#
# In the same way, we insert {eq}`segregated-errors` into the second
# equation of {eq}`segregated-nonlinear-stages` and expand it about the
# solution, in the direction $(\mathbf{e}_e^{n+1}, \mathbf{e}_l^{n+1})$:
#
# $$
#   \begin{aligned}
#     \mathbf{0}
#     &= \mathbf{F}_l(\mathbf{T}_e^* + \mathbf{e}_e^{n+1},
#       \mathbf{T}_l^* + \mathbf{e}_l^{n+1}) \\
#     &= A_{le} \mathbf{e}_e^{n+1} + A_{ll} \mathbf{e}_l^{n+1}
#       + \mathcal{O}\left( \lVert \mathbf{e} \rVert^2 \right).
#   \end{aligned}
# $$ (segregated-taylor-second)
#
# Near the solution, the errors are small, and we drop the terms of second
# order. For a constant conductivity, both stages are linear, and these
# terms vanish. The second relation, {eq}`segregated-taylor-second`, then
# gives the error of $\mathbf{T}_l$ in terms of the error of $\mathbf{T}_e$
# in the same iteration:
#
# $$
#   \mathbf{e}_l^{n+1} = -A_{ll}^{-1} A_{le} \mathbf{e}_e^{n+1}.
# $$ (segregated-error-l)
#
# We insert {eq}`segregated-error-l` into the first relation,
# {eq}`segregated-taylor-first`, for the next iteration, $n + 2$:
#
# $$
#   \begin{aligned}
#     A_{ee} \mathbf{e}_e^{n+2}
#     &= -A_{el} \mathbf{e}_l^{n+1} \\
#     &= A_{el} A_{ll}^{-1} A_{le} \mathbf{e}_e^{n+1}.
#   \end{aligned}
# $$ (segregated-error-e)
#
# We multiply {eq}`segregated-error-e` from the left by $A_{ee}^{-1}$. Each
# iteration then multiplies the error of $\mathbf{T}_e$ by a matrix $C$:
#
# $$
#   \begin{aligned}
#     \mathbf{e}_e^{n+2} &= C \mathbf{e}_e^{n+1}, \\
#     C &:= A_{ee}^{-1} A_{el} A_{ll}^{-1} A_{le}.
#   \end{aligned}
# $$ (segregated-coupling-product)
#
# {cite}`Keyes2013` (Section 3.1.2) call $C$ the product of the coupling
# blocks of a linear system. The matrix in {eq}`segregated-error-l` does not
# depend on $n$, so the error of $\mathbf{T}_l$ follows the error of
# $\mathbf{T}_e$ and shrinks at least as fast.
#
# The loop measures changes, which are differences of errors. By
# {eq}`segregated-coupling-product`, they contract by the same matrix:
#
# $$
#   \begin{aligned}
#     \boldsymbol{\delta}_e^{n+2}
#     &:= \mathbf{T}_e^{n+2} - \mathbf{T}_e^{n+1}
#       = \mathbf{e}_e^{n+2} - \mathbf{e}_e^{n+1} \\
#     &= C \left( \mathbf{e}_e^{n+1} - \mathbf{e}_e^n \right)
#       = C \boldsymbol{\delta}_e^{n+1}.
#   \end{aligned}
# $$ (segregated-change-contraction)
#
# To keep the analysis short, we take a constant conductivity
# $\kappa_e = \kappa_0$, so that the derivatives of the conductivity in
# {eq}`segregated-jacobian-first` vanish. The remaining integrals are
# multiples of the stiffness matrix $K$ and the mass matrix $M$ of
# {eq}`segregated-stiffness-mass`, so the blocks
# {eq}`segregated-blocks-at-solution` are
#
# $$
#   \begin{aligned}
#     A_{ee} &= \kappa_0 K + g M, & A_{el} &= -g M, \\
#     A_{le} &= -g M, & A_{ll} &= (g + h) M.
#   \end{aligned}
# $$ (segregated-blocks)
#
# We insert these blocks into {eq}`segregated-coupling-product`:
#
# $$
#   \begin{aligned}
#     C &= \left( \kappa_0 K + g M \right)^{-1} (-g M)
#       \left( (g + h) M \right)^{-1} (-g M) \\
#     &= \frac{g^2}{g + h} \left( \kappa_0 K + g M \right)^{-1} M.
#   \end{aligned}
# $$ (segregated-coupling-product-model)
#
# To find how fast $C$ shrinks the error, we look for its eigenvectors
# $\varphi_k$ and eigenvalues $\mu_k$:
#
# $$
#   C \varphi_k = \mu_k \varphi_k.
# $$ (segregated-eigen-coupling)
#
# We insert {eq}`segregated-coupling-product-model` and multiply from the
# left by $\kappa_0 K + g M$:
#
# $$
#   \frac{g^2}{g + h} M \varphi_k
#   = \mu_k \left( \kappa_0 K + g M \right) \varphi_k.
# $$ (segregated-eigen-coupling-expanded)
#
# The matrix $C$ is a product of invertible matrices, so $\mu_k \neq 0$. We
# collect the terms with $K$ on the right and divide by $\kappa_0 \mu_k$.
# The eigenvectors of $C$ are then the eigenvectors of the discrete
# conduction with insulated edges:
#
# $$
#   \begin{aligned}
#     K \varphi_k &= \lambda_k M \varphi_k, \\
#     \lambda_k &:= \frac{g}{\kappa_0 \mu_k}
#       \left( \frac{g}{g + h} - \mu_k \right).
#   \end{aligned}
# $$ (segregated-eigenvectors)
#
# Because $K$ and $M$ are symmetric and $M$ is positive definite, the
# eigenvalues $\lambda_k$ are real, and the eigenvectors form a basis. We
# expand the error of $\mathbf{T}_e$ after the first iteration in this
# basis, with the coefficients $c_k$, and apply
# {eq}`segregated-coupling-product` $m$ times:
#
# $$
#   \mathbf{e}_e^{m+1} = C^m \mathbf{e}_e^1
#   = \sum_k c_k \, \mu_k^m \, \varphi_k.
# $$ (segregated-error-modes)
#
# We solve the definition of $\lambda_k$ in {eq}`segregated-eigenvectors`
# for $\mu_k$ and write it with the contraction
# {eq}`segregated-contraction` of the means:
#
# $$
#   \mu_k = \frac{g}{g + h} \, \frac{g}{g + \kappa_0 \lambda_k}
#   = \rho \, \frac{g}{g + \kappa_0 \lambda_k}.
# $$ (segregated-mode-contraction)
#
# The stiffness matrix $K$ is symmetric positive semidefinite, and on the
# connected mesh only the constant vector lies in its kernel. Only the
# constant vector therefore has $\lambda_0 = 0$, and all other eigenvalues
# $\lambda_k$ are positive. The second factor of
# {eq}`segregated-mode-contraction` is therefore one for the constant vector
# and smaller than one for all other eigenvectors. In
# {eq}`segregated-error-modes`, the part of the error along the constant
# vector shrinks by $\rho^m$, and all other parts shrink faster. After a few
# iterations, the error therefore shrinks by $\rho$ in each iteration.
#
# With the blocks {eq}`segregated-blocks`, {eq}`segregated-error-l` makes
# the error of $\mathbf{T}_l$ a fixed multiple of that of $\mathbf{T}_e$.
# Their differences, the changes, keep this ratio:
#
# $$
#   \boldsymbol{\delta}_l^{n+1}
#   = \frac{g}{g + h} \boldsymbol{\delta}_e^{n+1}.
# $$ (segregated-change-ratio)
#
# Both changes therefore shrink at the same rate. For the nonlinear
# conductivity, the measurement below tests the prediction.
# ```
#
# To test this prediction, we solve again from the substrate temperature for
# several coupling constants and compare the measured contraction with
# {eq}`segregated-contraction`.

for coupling in (0.1, 1.0, 10.0):
    disc.set({g: coupling})
    for field in (T_e, T_l):
        disc.function(field).x.array[:] = T_0
    iterations, changes = solve_segregated(stage_solvers, (T_e, T_l))
    middle = len(changes) // 2
    measured = changes[middle] / changes[middle - 1]
    predicted = coupling / (coupling + h)
    print(
        f"g = {coupling:4.1f}: {iterations:3d} iterations, "
        f"contraction {measured:.4f}, predicted {predicted:.4f}"
    )

# A segregated solve therefore pays off when the coupling is weak, or when
# the stages cost much less than the coupled system. Reactive transport codes
# see the same limit: their sequential iteration may need prohibitively many
# iterations when the species are tightly coupled to the immobile phase,
# for example by strong sorption {cite}`Keyes2013` (Section 2.1.7). For a
# strong coupling, Newton's method on the coupled model needs far fewer
# iterations, and a field split in its linear solver can lower the cost of
# each one.

# ## The segregated solve as PETSc options
#
# PETSc provides block Gauss–Seidel as a field-split preconditioner, so we
# can also choose it through PETSc options. The multiplicative split solves
# the blocks of {eq}`segregated-newton` in turn:
#
# $$
# \begin{aligned}
#   J_{ee} \Delta \mathbf{T}_e &= -\mathbf{F}_e, \\
#   J_{ll} \Delta \mathbf{T}_l &= -\mathbf{F}_l - J_{le} \Delta \mathbf{T}_e.
# \end{aligned}
# $$ (segregated-field-split)
#
# Without a Krylov method, each Newton step of the coupled model is then one
# pass of {eq}`segregated-field-split` instead of a solve with the whole
# Jacobian. Each pass linearizes the stages of
# {eq}`segregated-gauss-seidel`. The splits name the unknowns of each block,
# and each block gets its own LU factorization. Newton's method stops on the
# relative change, `snes_stol`, which is the test of our loop:

# +
gauss_seidel = {
    "pc_type": "fieldsplit",
    "pc_fieldsplit_type": "multiplicative",
    "snes_rtol": 0.0,
    "snes_atol": 0.0,
    "snes_stol": 1e-10,
    "snes_max_it": 500,
    f"fieldsplit_{T_e.name}_ksp_type": "preonly",
    f"fieldsplit_{T_e.name}_pc_type": "lu",
    f"fieldsplit_{T_e.name}_pc_factor_mat_solver_type": "mumps",
    f"fieldsplit_{T_l.name}_ksp_type": "preonly",
    f"fieldsplit_{T_l.name}_pc_type": "lu",
    f"fieldsplit_{T_l.name}_pc_factor_mat_solver_type": "mumps",
}
splits = {field.name: [field] for field in (T_e, T_l)}
split_solver = solvers.Solver(
    disc[model], petsc_options=gauss_seidel, field_splits=splits
)

disc.set({g: 1.0})
for field in (T_e, T_l):
    disc.function(field).x.array[:] = T_0
split_solver.solve()
print("Newton steps with one pass each:", split_solver.iterations)
# -

# With GMRES as the Krylov method, the same splits precondition the whole
# Jacobian, and Newton's method needs as many steps as on the coupled model:

# +
krylov_solver = solvers.Solver(
    disc[model],
    petsc_options={**gauss_seidel, "ksp_type": "gmres"},
    field_splits=splits,
)
for field in (T_e, T_l):
    disc.function(field).x.array[:] = T_0
krylov_solver.solve()
print("Newton steps with GMRES:", krylov_solver.iterations)
# -

# The options therefore give a segregated solve without the stages and the
# loop. The stages remain useful where PETSc cannot express the iteration.

# ## References
#
# ```{bibliography}
# :filter: docname in docnames
# ```
