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

# # Meshes and their markers
#
# This page illustrates how to:
#
# - Create a {py:class}`sumfem.discrete.MeshData`, a mesh with named markers,
#   from locator functions, from existing mesh tags, and from a Gmsh model
# - Look up the entities of a marker
# - Build an expression with a value on each region of marked cells
#
# A model refers to parts of its domain by marker names, e.g. a Dirichlet
# condition on `"Boundary"` or an integral `domain.ds("Inlet")`. A
# {py:class}`MeshData <sumfem.discrete.MeshData>` stores a
# {py:class}`dolfinx.mesh.Mesh` with its
# {py:class}`MeshTags <dolfinx.mesh.MeshTags>`, and for each entity dimension
# the tag values of each marker name. Below, each way of creating one marks the
# boundary of the rectangle $[0, W] \times [0, H]$ `"Boundary"`.

# +
from mpi4py import MPI

import dolfinx.io.gmsh
import dolfinx.mesh
import gmsh
import numpy as np
import ufl

from sumfem import discrete, models, solvers, symbolic
from sumfem.post_processing import error

# -

# ## From locator functions
#
# {py:meth}`from_locators <sumfem.discrete.MeshData.from_locators>` takes, for
# each entity dimension and marker name, a function of the coordinates as
# {py:func}`dolfinx.mesh.locate_entities` takes. With `boundary=True`, the
# facets are only looked for on the boundary. Here the cells of the left and
# the right half are marked too:

width, height = 2.0, 1.5
rectangle = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[0.0, 0.0], [width, height]], [16, 12]
)
tdim = rectangle.topology.dim
from_locators = discrete.MeshData.from_locators(
    rectangle,
    {
        tdim: {
            "LeftHalf": lambda x: x[0] <= width / 2 + 1e-10,
            "RightHalf": lambda x: x[0] >= width / 2 - 1e-10,
        },
        tdim - 1: {"Boundary": lambda x: np.full(x.shape[1], True)},
    },
    boundary=True,
)

# Each marker name stands for tag values in the mesh tags, which
# `from_locators` chooses itself: a model only uses the names. What a name
# marks is looked up with {py:meth}`entities <sumfem.discrete.MeshData.entities>`,
# which gives the local indices of its entities. Here we print how many there
# are on this process:


# +
def print_markers(mesh_data):
    """The name, entity dimension and number of local entities of each marker."""
    for dim, names in sorted(mesh_data.markers.items()):
        for name in names:
            count = mesh_data.entities(dim, name).size
            print(f"{name!r}: {count} entities of dimension {dim}")


# -

# For the markers made from the locators:

print_markers(from_locators)

# ## From existing mesh tags
#
# Mesh tags made with DOLFINx, or read from a file, come with tag values of
# their own, here `boundary_tag` on every boundary facet.
# {py:meth}`from_meshtags <sumfem.discrete.MeshData.from_meshtags>` names them:
# for each mesh tags, the tag values of each marker name, here `"Boundary"` for
# `boundary_tag`. The dimension of a marker is that of its mesh tags, and a
# marker may stand for several values, e.g. `{"Walls": (2, 3)}`.

boundary_tag = 1
rectangle.topology.create_connectivity(tdim - 1, tdim)
boundary_facets = dolfinx.mesh.exterior_facet_indices(rectangle.topology)
facet_tags = dolfinx.mesh.meshtags(
    rectangle, tdim - 1, boundary_facets, np.full_like(boundary_facets, boundary_tag)
)
from_tags = discrete.MeshData.from_meshtags(
    rectangle, {facet_tags: {"Boundary": (boundary_tag,)}}
)

# The tag values differ from those `from_locators` chose, but the name marks
# the same facets of the same mesh:

print_markers(from_tags)
boundary = np.sort(from_locators.entities(tdim - 1, "Boundary"))
assert np.array_equal(boundary, np.sort(from_tags.entities(tdim - 1, "Boundary")))

# ## From a Gmsh model
#
# The physical groups of a mesh made with [Gmsh](https://gmsh.info) become
# markers with the groups' names, with
# {py:meth}`from_gmsh <sumfem.discrete.MeshData.from_gmsh>`.
# {py:func}`dolfinx.io.gmsh.model_to_mesh` turns the Gmsh model, made on one
# process, into a distributed mesh with its tags; a mesh read with
# {py:func}`dolfinx.io.gmsh.read_from_msh` is used the same way.

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
if MPI.COMM_WORLD.rank == 0:
    gmsh.model.add("rectangle")
    surface = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, width, height)
    gmsh.model.occ.synchronize()
    sides = [tag for _, tag in gmsh.model.getBoundary([(2, surface)], oriented=False)]
    gmsh.model.addPhysicalGroup(2, [surface], tag=1, name="Rectangle")
    gmsh.model.addPhysicalGroup(1, sides, tag=2, name="Boundary")
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", width / 16)
    gmsh.model.mesh.generate(2)
gmsh_data = dolfinx.io.gmsh.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2)
gmsh.finalize()
from_gmsh = discrete.MeshData.from_gmsh(gmsh_data)

# The mesh is another one, but its boundary is marked by the same name, so a
# model written with `"Boundary"` is discretized on any of these:

print_markers(from_gmsh)

# ## A value on each region
#
# A quantity that differs between regions of cells, e.g. the diffusivity of
# two materials, can be written as an expression of the markers of the
# regions. {py:meth}`piecewise <sumfem.symbolic.Domain.piecewise>` takes the
# value $K_i$ of each region $D_i$, given by its cell markers, and builds
#
# $$
# \begin{aligned}
#   K(\mathbf{x}) &= \begin{cases}
#     K_i & \text{if } \mathbf{x} \in D_i, \\
#     0 & \text{if } \mathbf{x} \text{ is in no region}.
#   \end{cases}
# \end{aligned}
# $$ (mesh-data-piecewise)
#
# The discretization finds the region of each cell from the markers of the
# mesh.
#
# ```{admonition} Regions must not overlap, and must cover every cell where needed
# :class: note
#
# - Two regions that share a cell would give that cell two values.
# - A cell outside every region gets $K = 0$, which is wrong for a quantity
#   such as a diffusivity.
# - With `cover=True`, the discretization checks that the regions cover every
#   cell exactly once. It raises a `ValueError` otherwise.
# - The key `()`, a region without markers, is the whole domain, as for a
#   measure without markers. It must then be the only region.
# ```
#
# A value $K_i$ is a number or any UFL expression, e.g. a
# {py:class}`Parameter <sumfem.symbolic.Parameter>` that we set after
# discretization, or an expression of a field. Here, $K$ is the diffusivity
# of a liquid on the left half $D_L$ of the rectangle, and of the liquid in a
# porous medium of porosity $\varepsilon$ on the right half $D_R$. We correct
# the right half's diffusivity with
# {py:func}`bruggeman <sumfem.models.bruggeman>`:
#
# $$
# \begin{aligned}
#   K_L &= K_0, \\
#   K_R &= \varepsilon^{3/2} K_0.
# \end{aligned}
# $$ (mesh-data-bruggeman)
#
# The porosity is a parameter, so $K_R$ is an expression. The diffusivity is
# needed in every cell, so we pass `cover=True`:

domain = symbolic.Domain("rectangle", "triangle")
K_0 = 1.0
porosity = symbolic.Parameter("porosity", domain, default=0.4)
K_L, K_R = K_0, models.bruggeman(K_0, porosity)
K = domain.piecewise({"LeftHalf": K_L, "RightHalf": K_R}, cover=True)

# In a model, it is an expression like any other. Unlike the hydrogen transport
# of {doc}`../tutorials/11_lagrange_multipliers`, with a field in each material
# coupled across the interface, $u$ is one field on both halves, and only its
# diffusivity jumps. We illustrate this with the diffusion
# $-\nabla \cdot (K \nabla u) = 0$, with $u$ given on the boundary, and the
# manufactured solution
#
# $$
# \begin{aligned}
#   u(\mathbf{x}) &= \begin{cases}
#     -q x / K_L & \text{if } \mathbf{x} \in D_L, \\
#     1 + q (W - x) / K_R & \text{if } \mathbf{x} \in D_R,
#   \end{cases}
# \end{aligned}
# $$ (mesh-data-two-materials)
#
# where $q$ is the flux $-K\, \partial_x u$, the same through both halves:
#
# $$
# \begin{aligned}
#   q &= -\frac{2 K_L K_R}{W (K_L + K_R)}.
# \end{aligned}
# $$ (mesh-data-flux)


# +
def create_exact_solution(x):
    """Create the exact solution, linear in x on each half.

    Args:
        x: The spatial coordinates.

    Returns:
        The solution as an expression.
    """
    q = -2 * K_L * K_R / (width * (K_L + K_R))
    left = -q * x[0] / K_L
    right = 1 + q * (width - x[0]) / K_R
    return ufl.conditional(ufl.le(x[0], width / 2), left, right)


u = symbolic.Field("u", domain, ("Lagrange", 1))
diffusion = models.Diffusion("diffusion", u, K)
exact = create_exact_solution(ufl.SpatialCoordinate(domain))
bcs = [symbolic.DirichletBC(u, "Boundary", exact)]
# -

# Each half is a union of cells, so the exact solution is linear on each cell,
# and the linear Lagrange solution matches it to round-off. `disc[exact]` is
# the exact solution in the discrete functions, with the value of the
# porosity:

disc = discrete.discretize([diffusion], discrete.DomainMaps({domain: from_locators}))
(solution,) = solvers.Solver(disc[diffusion], bcs).solve()
print(f"L2 error: {error(solution, disc[exact]):.2e}")
assert error(solution, disc[exact]) < 1e-10

# On an interior facet, `K("+")` and `K("-")` are the values in the two cells
# that share it, which a term on interior facets needs, e.g. the weighted
# averages of {py:class}`~sumfem.models.WeightedInteriorPenalty`, with a
# diffusivity that jumps between the halves in
# {doc}`../high_peclet/02_weighted_averages`. The two values differ only on the
# facets between the halves, so the squared jump integrates to the squared
# difference of $K_L$ and $K_R$ times the length of the interface, the height
# $H$ of the rectangle:

jump = disc.assemble_scalar((K("+") - K("-")) ** 2 * domain.dS())
print(f"Integral of the squared jump of K: {jump:.6f}")
K_R_value = models.bruggeman(K_0, disc.value(porosity))
assert np.isclose(jump, (K_L - K_R_value) ** 2 * height)
