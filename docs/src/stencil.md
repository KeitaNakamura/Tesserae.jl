# Staggered grids and stencil equations

`Tesserae.Stencil` expresses Cartesian finite differences and volume balances
on cell, face, edge and vertex regions.

## Field placement and regions

Use the same property declaration as for [MPM grids](generation.md), with a placement
and the number of halo layers for the new grid.

```jldoctest stencil_grid
julia> using Tesserae, Tesserae.Stencil

julia> mesh = CartesianMesh(0.25, (0, 1), (0, 1));

julia> Prop = @NamedTuple{x::Vec{2, Float64}, v::Float64};

julia> grid = generate_grid(Face(1), Prop, mesh; halo=1);

julia> R = Region(grid);

julia> R == Region(Face(1), mesh; halo=1) == Region(Face(1), (5, 4); halo=1)
true

julia> F = physical(R); I = physical_interior(R);

julia> size(R), size(F), size(I)
((7, 6), (5, 4), (3, 4))
```

`Cell()` places samples at cell centers and `Face(d)` at the centers of faces normal
to direction `d`. In three dimensions, `Edge(d)` selects edges parallel to direction
`d`. For example, `Edge(3)` is the placement for the `xy` shear stress on a MAC grid.
`Vertex()` selects grid vertices.

`Region(grid)` selects all stored samples, including halos. To define the same
region without a grid, pass a mesh or the sample counts before adding halos.
Here, four cells along x have five x-faces. `physical(R)` selects those five
faces and `physical_interior(R)` selects the three between cells.

Use `A[R]` or `view(A, R)` to access values. In the example above,
`view(grid.x, R)` includes the halo coordinates and `view(grid.x, F)` selects
the physical face centers.

`unitoffsets(Val(2))` gives the same directions `ex` and `ey` for all 2D grids.
`F+ey/2` selects the upper endpoint of each face in `F` and `F-ey/2` the lower endpoint.

Use `regionindices(A, R)` to obtain the ranges for a selection. The size of `A`
must match the sample counts at this placement, optionally with symmetric halos.
A shifted selection can extend beyond the axes of `A`.

```jldoctest stencil_grid
julia> ex, ey = unitoffsets(Val(2));

julia> regionindices(grid.v, F)
(1:5, 1:4)

julia> regionindices(grid.v, F-ex)
(0:4, 1:4)
```

```@docs
Tesserae.Stencil.Cell
Tesserae.Stencil.Face
Tesserae.Stencil.Edge
Tesserae.Stencil.Vertex
Tesserae.Stencil.Region
Tesserae.Stencil.physical
Tesserae.Stencil.physical_interior
Tesserae.Stencil.unitoffsets
Tesserae.Stencil.regionindices
```

## Boundary selections

`boundaries(F, d)` returns one `Region` for each wall normal to axis `d`,
lower wall first. For a face region, `boundaries(F)` uses the face normal.
To set the normal velocity to zero on both walls, index the field with
each region in turn.

```julia
for wall in boundaries(F)
    @stencil grid.v[wall] = 0
end
```

Use `halos(R, d)` to select the samples outside the lower and upper walls.
Pass the full region `R = Region(grid)` to include the halo layers.
For a reflection, `halo_pairs(R, d)` pairs each halo with its mirror across
the wall, in the same lower-to-upper order.

For example, prescribe pressure at the left wall by setting the average of
each halo cell and its mirror to `wall_pressure`.

```julia
CellProp = @NamedTuple{x::Vec{2, Float64}, p::Float64}
cells = generate_grid(Cell(), CellProp, mesh; halo=1)
wall_pressure = 0.0
H, I = first(halo_pairs(Region(cells), 1))
@stencil cells.p[H] = 2wall_pressure - cells.p[I]
```

```@docs
Tesserae.boundaries(::Tesserae.Stencil.Region, ::Int)
Tesserae.Stencil.halos
Tesserae.Stencil.halo_pairs
Base.intersect(::Tesserae.Stencil.Region{N}, ::Tesserae.Stencil.Region{N}) where {N}
```

## Stencil updates

`@stencil` applies `@views @.` to the equations in order. Each region must fit
the array it indexes. For example, to read the next cell along x without a
halo, use `intersect(C, C-ex)` to exclude the last cell from the update.

```jldoctest
julia> using Tesserae.Stencil

julia> C = Region(Cell(), (4,)); (ex,) = unitoffsets(Val(1));

julia> u = [1, 2, 3, 4]; out = zeros(Int, size(C));

julia> I = intersect(C, C-ex);

julia> @stencil out[I] = u[I+ex];

julia> Tuple(out)
(2, 3, 4, 0)
```

With a halo on `u`, `@stencil out[C] = u[C+ex]` also updates the last cell
using the first halo value. Without that halo the same equation raises a
`BoundsError`.

For a five-point stencil on a 2D cell region `C`, use
`intersect(C-ex, C+ex, C-ey, C+ey)` to select cells with all four neighbors in `C`.

## Sparse assembly

Pass the full physical region and the allowed offsets to [`create_sparse_matrix`](@ref).
For a grid with halos, use `physical(Region(grid))`. The `@stencil_assemble` block
below adds the contribution of each interior face with coefficient `a[I]` to
the cells on either side.

```julia
C = Region(Cell(), (4,))
(ex,) = unitoffsets(Val(1))
F = Region(Face(1), (5,))
a = fill(1.0, size(F))
A = create_sparse_matrix(C, (0ex, -ex, ex); ndofs=1)
I = physical_interior(F)
L, R = I-ex/2, I+ex/2
@stencil_assemble begin
    A[L, L] += a[I]
    A[L, R] -= a[I]
    A[R, L] -= a[I]
    A[R, R] += a[I]
end
```

`A[L, R]` pairs corresponding samples, so each face contributes to one entry
in that selection. Both regions must lie within the physical grid. An entry
outside the preallocated pattern raises an error.
For a matrix view, use ranges such as `view(B, 1:2:size(B, 1), :)`.
With multiple degrees of freedom, the right-hand side returns a local matrix
(or a vector when one side has one degree of freedom). It is evaluated once
per selected point, then all its components are written to the matrix.
Use `fillzero!(A)` before reassembling with `+=`, and the
[implicit utilities](implicit_utils.md) to select the free degrees of freedom
and extract the system to solve.

```@docs
Tesserae.Stencil.@stencil
Tesserae.Stencil.@stencil_assemble
```
