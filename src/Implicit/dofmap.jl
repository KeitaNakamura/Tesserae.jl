# -----------------------------------------------------------------------------
#  DofMap
# -----------------------------------------------------------------------------

abstract type AbstractDofMap end

# ---- DofMap ----

"""
    DofMap(mask::AbstractArray{Bool})
    DofMap(mask::AbstractArray{<: Vec{ndofs, Bool}})

Create a degree of freedom (DoF) map from a `mask` of size `(ndofs, size(grid)...)`.
`ndofs` represents the number of DoFs stored at each grid location.
The mask and field must cover the same grid points, including any halos used in the system.
A mask whose elements are `Vec{ndofs, Bool}` describes the same layout, so a grid
field can carry it and be written with [`@foreach`](@ref).

```jldoctest
julia> mesh = CartesianMesh(1, (0,2), (0,1));

julia> grid = generate_grid(@NamedTuple{x::Vec{2, Float64}, v::Vec{2, Float64}}, mesh);

julia> grid.v .= reshape(reinterpret(Vec{2, Float64}, 1.0:12.0), 3, 2)
3×2 Matrix{Vec{2, Float64}}:
 [1.0, 2.0]  [7.0, 8.0]
 [3.0, 4.0]  [9.0, 10.0]
 [5.0, 6.0]  [11.0, 12.0]

julia> dofmask = falses(2, size(grid)...);

julia> dofmask[1,1:2,:] .= true; # activate nodes

julia> dofmask[:,3,2] .= true; # activate nodes

julia> reinterpret(reshape, Vec{2, Bool}, dofmask)
3×2 reinterpret(reshape, Vec{2, Bool}, ::BitArray{3}) with eltype Vec{2, Bool}:
 [1, 0]  [1, 0]
 [1, 0]  [1, 0]
 [0, 0]  [1, 1]

julia> free = DofMap(dofmask);

julia> free(grid.v)
6-element view(reinterpret(reshape, Float64, ::Matrix{Vec{2, Float64}}), CartesianIndex{3}[CartesianIndex(1, 1, 1), CartesianIndex(1, 2, 1), CartesianIndex(1, 1, 2), CartesianIndex(1, 2, 2), CartesianIndex(1, 3, 2), CartesianIndex(2, 3, 2)]) with eltype Float64:
  1.0
  3.0
  7.0
  9.0
 11.0
 12.0
```
"""
struct DofMap{M <: AbstractArray{Bool}, I <: AbstractVector{<: CartesianIndex}, J <: AbstractVector{<: CartesianIndex}} <: AbstractDofMap
    # Kept, not just its size: `extract` reduces a device matrix through it, those
    # matrices having no `getindex` for a vector of DoF numbers.
    mask::M
    indices::I # (dof, x, y, z)
    indices4scalar::J # (dof, x, y, z)
end

# ---- BlockDofMap ----

"""
    BlockDofMap(masks::Tuple)

Create a block-major DoF map from one Boolean mask per block. The block order
must match the order passed to `create_block_sparse_matrix`. Indexing the map
returns the `DofMap` for one block.

```julia
free = BlockDofMap((velocity_mask, pressure_mask))
A = extract(blocks, free)
Aup = extract(blocks[1,2], free[1], free[2])
```
"""
struct BlockDofMap{M <: Tuple{Vararg{DofMap}}, I <: AbstractVector{Int}, B <: AbstractVector{Bool}} <: AbstractDofMap
    maps::M
    indices::I
    # The block masks laid end to end, for the same reason `DofMap` keeps its own.
    mask::B
end

# ---- construction ----

function DofMap(mask::AbstractArray{Bool})
    mask = no_offset_view(mask)
    I = findall(mask)
    J = map(i -> CartesianIndex(1, Base.tail(Tuple(i))...), I)
    DofMap(mask, I, J)
end

DofMap(mask::AbstractArray{<: Vec{<: Any, Bool}}) = DofMap(scalar_components(mask))

function BlockDofMap(masks::Tuple{Vararg{AbstractArray{Bool}}})
    isempty(masks) && throw(ArgumentError("at least one block mask is required"))
    maps = map(DofMap, masks)
    offsets = Base.front(cumsum((0, map(full_ndofs, maps)...)))
    BlockDofMap(maps,
                reduce(vcat, map((dofmap, offset) -> dofs(dofmap) .+ offset, maps, offsets)),
                reduce(vcat, map(dof_mask, maps)))
end

"""
    dofmap(mask::AbstractArray{Bool})
    dofmap(mask::AbstractArray{<: Vec{ndofs, Bool}})

Create a `DofMap` from one Boolean mask.
"""
dofmap(mask::AbstractArray{Bool}) = DofMap(mask)
dofmap(mask::AbstractArray{<: Vec{<: Any, Bool}}) = DofMap(mask)

"""
    dofmap(masks::Tuple)

Create a `BlockDofMap` from a tuple containing one Boolean mask per block.
"""
dofmap(masks::Tuple{Vararg{AbstractArray{Bool}}}) = BlockDofMap(masks)

# ---- indexing ----

function check_dof_shape(dofmap::DofMap, A)
    size(A) == Base.tail(size(dofmap.mask)) || throw(DimensionMismatch("field and DoF mask must cover the same grid"))
end

function (dofmap::DofMap)(A::AbstractArray{<: Vec})
    check_dof_shape(dofmap, A)
    A′ = scalar_components(A)
    @boundscheck checkbounds(A′, dofmap.indices)
    @inbounds view(A′, dofmap.indices)
end

function (dofmap::DofMap)(A::AbstractArray{T}) where {T <: Real}
    check_dof_shape(dofmap, A)
    A′ = scalar_components(A)
    @boundscheck checkbounds(A′, dofmap.indices4scalar)
    @inbounds view(A′, dofmap.indices4scalar)
end

Base.length(dofmap::BlockDofMap) = length(dofmap.maps)
Base.getindex(dofmap::BlockDofMap, i::Int) = dofmap.maps[i]

dof_mask(dofmap::DofMap) = vec(dofmap.mask)
dof_mask(dofmap::BlockDofMap) = dofmap.mask

ndofs(dofmap::DofMap) = length(dofmap.indices)
ndofs(dofmap::BlockDofMap) = length(dofmap.indices)
# Indexing `LinearIndices` with a device array walks it elementwise on the host;
# the same lookup mapped over the indices stays where they live.
function dofs(dofmap::DofMap)
    linear = LinearIndices(size(dofmap.mask))
    map(i -> linear[i], dofmap.indices)
end
dofs(dofmap::BlockDofMap) = dofmap.indices

full_ndofs(dofmap::DofMap) = length(dofmap.mask)
full_ndofs(dofmap::BlockDofMap) = sum(full_ndofs, dofmap.maps)

function node_dofs(node, ndofs)
    (ndofs * (node - 1) + 1):(ndofs * node)
end
