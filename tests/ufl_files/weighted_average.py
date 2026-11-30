"""The weighted-average discontinuous Galerkin method of Ern, Stephansen and Zunino.

The method of A. Ern, A. F. Stephansen and P. Zunino, IMA J. Numer. Anal.
29(2), 235-256, 2009, doi:10.1093/imanum/drm050, for

    -div(kappa grad(u)) + beta . grad(u) + mu u = f,   u = g on the boundary,

with a diffusivity ``kappa`` that is constant on each cell and may jump
between cells. On an interior facet, each side's flux is weighted by the
other side's diffusivity, and the jump is penalized with half their harmonic
mean and with the upwinding of the flow. The boundary takes ``u = g`` by
Nitsche's method, and the flow takes ``g`` where it enters. Advection is in
strong form.
"""

import basix.ufl
import ufl

cell = "triangle"
mesh = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(2,)))
V = ufl.FunctionSpace(mesh, basix.ufl.element("DG", cell, 1))
Q0 = ufl.FunctionSpace(mesh, basix.ufl.element("DG", cell, 0))
dx, ds, dS = (ufl.Measure(m, mesh) for m in ("dx", "ds", "dS"))

u, w = ufl.Coefficient(V), ufl.TestFunction(V)

# The diffusivity, constant on each cell, the source and the boundary value
kappa, f, g = ufl.Coefficient(Q0), ufl.Coefficient(V), ufl.Coefficient(V)

# The velocity, the reaction coefficient and the penalty constant
beta = ufl.Constant(mesh, shape=(2,))
mu, alpha = ufl.Constant(mesh), ufl.Constant(mesh)

# The normal, and the size of each cell normal to a facet, up to a factor
n, h = ufl.FacetNormal(mesh), ufl.CellVolume(mesh) / ufl.FacetArea(mesh)

# Each side's flux weighted by the other side's diffusivity, and
# half their harmonic mean
total = kappa("+") + kappa("-")
flux_u = (
    kappa("-") * kappa("+") * ufl.grad(u)("+")
    + kappa("+") * kappa("-") * ufl.grad(u)("-")
) / total
flux_w = (
    kappa("-") * kappa("+") * ufl.grad(w)("+")
    + kappa("+") * kappa("-") * ufl.grad(w)("-")
) / total
harmonic = kappa("+") * kappa("-") / total
upwind = 0.5 * abs(ufl.dot(beta, n))
inflow = 0.5 * (abs(ufl.dot(beta, n)) - ufl.dot(beta, n))

residual = (
    ufl.inner(kappa * ufl.grad(u), ufl.grad(w)) * dx
    + (ufl.dot(beta, ufl.grad(u)) + mu * u - f) * w * dx
    - ufl.inner(flux_u, ufl.jump(w, n)) * dS
    - ufl.inner(ufl.jump(u, n), flux_w) * dS
    + (alpha * harmonic / ufl.avg(h) + upwind("+")) * ufl.jump(u) * ufl.jump(w) * dS
    - ufl.inner(beta * ufl.avg(w), ufl.jump(u, n)) * dS
    - ufl.dot(kappa * ufl.grad(u), n) * w * ds
    - (u - g) * ufl.dot(kappa * ufl.grad(w), n) * ds
    + (alpha * kappa / h + inflow) * (u - g) * w * ds
)
