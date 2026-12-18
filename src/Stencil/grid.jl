# The coordinate component retains placement and physical-domain information.
# Numerical properties remain ordinary StructArray components.
struct StaggeredMesh{N, T, A<:AbstractArray{Vec{N, T}, N}, R<:Region{N}} <: AbstractMesh{N, T, N}
    points::A
    region::R
end

Base.size(mesh::StaggeredMesh) = size(mesh.points)
Base.axes(mesh::StaggeredMesh) = axes(mesh.points)
Base.IndexStyle(::Type{<:StaggeredMesh}) = IndexCartesian()
@inline function Base.getindex(mesh::StaggeredMesh{N}, I::Vararg{Int, N}) where {N}
    @_propagate_inbounds_meta
    mesh.points[I...]
end

Base.copy(mesh::StaggeredMesh) = StaggeredMesh(copy(mesh.points), mesh.region)
spacing(mesh::StaggeredMesh) = spacing(no_offset_view(mesh.points))
spacing_inv(mesh::StaggeredMesh) = spacing_inv(no_offset_view(mesh.points))
volume(mesh::StaggeredMesh{N}) where {N} = prod(mesh.region.cells)*spacing(mesh)^N

function Region(grid::Grid)
    mesh = get_mesh(grid)
    mesh isa StaggeredMesh || throw(ArgumentError("Region(grid) requires a grid created with an explicit sampling placement"))
    mesh.region
end

function Adapt.adapt_structure(to::AbstractDevice, mesh::StaggeredMesh)
    StaggeredMesh(Adapt.adapt(to, mesh.points), mesh.region)
end
# A numerical kernel needs only the points.
Adapt.adapt_structure(to, mesh::StaggeredMesh) = Adapt.adapt(to, mesh.points)
KernelAbstractions.get_backend(mesh::StaggeredMesh) = KernelAbstractions.get_backend(no_offset_view(mesh.points))

# Julia's range coefficients preserve its floating-point rounding without
# converting every coordinate to a rational number.
gridbasis(origin, h) = (origin, h)
function gridbasis(origin::T, h::T) where {T<:AbstractFloat}
    axis = range(origin; step=h, length=1)
    axis.ref, axis.step
end

# Keep the mesh's grid points and compute centers and halos from the same basis.
function coordinate_axis(mesh::CartesianMesh{N, T}, r::Region, d) where {N, T}
    axis = mesh.axes[d]
    aligned = isnodealigned(r.location, d)
    ref, step = gridbasis(first(axis), spacing(mesh))
    start = aligned ? ref : ref+step/2
    T[aligned && i in eachindex(axis) ? axis[i] : start+(i-1)*step for i in r.indices[d]]
end

"""
    generate_grid(location, GridProp, mesh::CartesianMesh; halo=0)
    generate_grid(Array, location, GridProp, mesh::CartesianMesh; halo=0)

Create a grid of `GridProp` values at the given placement on `mesh`. The first
property stores coordinates and must match `eltype(mesh)`. The remaining
properties are initialized to zero.

On an axis with `n` physical samples, `1:n` indexes the physical region and
`1-halo:n+halo` indexes the full field.

```julia
CellProp = @NamedTuple{x::Vec{2, Float64}, p::Float64}
FaceProp = @NamedTuple{x::Vec{2, Float64}, v::Float64}
mesh = CartesianMesh(0.1, (0, 1), (0, 1))
cells = generate_grid(Cell(), CellProp, mesh; halo=1)
faces = [generate_grid(Face(d), FaceProp, mesh; halo=1) for d in 1:2]
C = physical(Region(cells))
F = physical(Region(faces[1]))
```
"""
@inline function generate_grid(location::Location, ::Type{GridProp}, mesh::CartesianMesh; halo::Integer=0) where {GridProp}
    generate_grid(Array, location, GridProp, mesh;halo)
end

Base.@constprop :aggressive function generate_grid(::Type{Array}, location::Location, ::Type{GridProp}, mesh::CartesianMesh{N}; halo::Integer=0) where {GridProp, N}
    region = Region(location, mesh; halo)
    axes = ntuple(d -> coordinate_axis(mesh, region, d), Val(N))
    points = CartesianMesh(axes, spacing(mesh), spacing_inv(mesh); block_size_log2=Val(block_size_log2(mesh)))
    coordinates = StaggeredMesh(iszero(halo) ? points : OffsetArray(points, region.indices...), region)
    generate_grid(Array, GridProp, coordinates)
end
