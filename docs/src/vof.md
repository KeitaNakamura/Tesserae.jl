# Interface geometry and volume-of-fluid kernels

`Tesserae.PLIC` and `Tesserae.VOF` provide local calculations for two- and
three-dimensional Cartesian cells. The [free-surface tutorial](tutorials/fvm_dam_break.md)
uses them to transport water on a MAC grid.

## Plane and box geometry

Use cell-centered coordinates with unit cell widths. Pass the plane normal
and box corners as `Vec` values, using the same floating-point type for all
arguments. The normal must be finite and nonzero but need not have unit length.

```jldoctest
julia> using Tesserae: PLIC, Vec

julia> n = Vec(1.0, 0.0);

julia> PLIC.plane_fraction(n, 0.0)
0.5

julia> PLIC.plane_offset(n, 0.25)
-0.25

julia> PLIC.box_volume(n, 0.0, Vec(-0.25, -0.5), Vec(0.25, 0.5))
0.25
```

If transport roundoff takes `c` outside `[0, 1]`, pass `clamp(c, 0, 1)` to
`PLIC.plane_offset` and keep the stored `c` in the transport balance.

```@docs
Tesserae.PLIC.plane_fraction
Tesserae.PLIC.plane_offset
Tesserae.PLIC.box_volume
```

## Interface reconstruction

Supply one layer of halo values wherever the MYC stencil crosses a boundary.
On a rectangular grid, `normal ./ spacing` gives the physical direction.

```@docs
Tesserae.VOF.myc_normal
```

## Geometric donor flux

Use `VOF.flux!(out, I, velocity, fraction, h/dt)` to compute fluxes on the faces
in `I`. Dividing each face velocity by `h/dt` gives the displacement in cell widths.

For a single face, `VOF.flux(λ, c, normal, axis)` reconstructs the interface
from the upstream volume fraction `c` and normal. If the left half of the cell
is filled, `VOF.flux(-0.25, 0.5, Vec(1.0, 0.0), 1)` returns −0.25.
Reversing the displacement gives zero.

Use the same floating-point type for the displacement and the fractions.

```@docs
Tesserae.VOF.flux
Tesserae.VOF.flux!
```

The scalar kernels can be used in native broadcast and `@stencil` expressions
on CPU and GPU arrays.
