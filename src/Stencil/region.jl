"""
    Region(location, dims; halo=0)
    Region(location, mesh::CartesianMesh; halo=0)
    Region(grid)

Select sample indices at `location`. Pass the physical sample counts `dims`
or a mesh from which to compute them. Each halo layer extends both ends of
every axis by one sample. `Region(grid)` includes the grid's halos.
"""
struct Region{N, R<:AbstractRange{Int}}
    location :: Location
    cells    :: NTuple{N, Int}
    indices  :: NTuple{N, R}
    function Region(location::Location, cells::NTuple{N, Int}, indices::NTuple{N, AbstractRange{<:Integer}}) where {N}
        location = canonical(location, N)
        all(>(0), cells) || throw(ArgumentError("the region must span a positive number of cells"))
        all(r -> abs(step(r)) == 1, indices) || throw(ArgumentError("region steps must be +1 or -1"))
        R = indices isa NTuple{N, AbstractUnitRange} ? UnitRange{Int} : StepRange{Int, Int}
        new{N, R}(location, cells, indices)
    end
end

function samplecounts(location::Location, cells::NTuple{N, Int}) where {N}
    ntuple(d -> cells[d]+isnodealigned(location, d), Val(N))
end
samplecounts(r::Region) = samplecounts(r.location, r.cells)

function Region(location::Location, dims::NTuple{N, Int}; halo::Integer=0) where {N}
    width = Int(halo)
    width ≥ 0 || throw(ArgumentError("halo width must be nonnegative"))
    cells = ntuple(d -> dims[d]-isnodealigned(location, d), Val(N))
    indices = map(n -> (1-width):(n+width), dims)
    Region(location, cells, indices)
end

function Region(location::Location, mesh::CartesianMesh; halo::Integer=0)
    cells = map(n -> n-1, size(mesh))
    Region(location, samplecounts(location, cells); halo)
end

function isphysicaldomain(r::Region)
    r.indices == map(Base.OneTo, samplecounts(r))
end

function Base.:(==)(a::Region, b::Region)
    a.location == b.location && a.cells == b.cells && a.indices == b.indices
end
Base.hash(r::Region, h::UInt) = hash((r.location, r.cells, r.indices), h)

function Base.size(r::Region{N}, d::Integer) where {N}
    d ≥ 1 || throw(BoundsError(size(r), d))
    d > N ? 1 : length(r.indices[d])
end
Base.size(r::Region) = map(length, r.indices)
Base.ndims(::Region{N}) where {N} = N

"""
    physical(r::Region)

Keep the samples of `r` inside the physical domain, including its boundary.
"""
physical(r::Region) = _physical(r, true)

"""
    physical_interior(r::Region)

Keep the samples of `r` strictly inside the physical domain.
For cell centers this is equivalent to `physical(r)`.
"""
physical_interior(r::Region) = _physical(r, false)

function _physical(r::Region{N}, include_boundary::Bool) where {N}
    counts = samplecounts(r)
    indices = ntuple(Val(N)) do d
        trim = !include_boundary && isnodealigned(r.location, d)
        intersect(r.indices[d], (1+trim):(counts[d]-trim))
    end
    Region(r.location, r.cells, indices)
end

function faceaxis(r::Region)
    count_ones(r.location.mask) == 1 || throw(ArgumentError("a face region is required"))
    trailing_zeros(r.location.mask)+1
end

function with_axis(r::Region{N}, d, axis) where {N}
    indices = ntuple(j -> j == d ? axis : oftype(axis, r.indices[j]), Val(N))
    Region(r.location, r.cells, indices)
end

"""
    boundaries(r, d)
    boundaries(r)

Select samples on the lower and upper physical walls, retaining singleton
dimensions, placement, transverse selections and order. The placement must have
samples on these walls. A wall absent from the selection gives an empty region.
"""
function boundaries(r::Region{N}, d::Int) where {N}
    1 ≤ d ≤ N || throw(ArgumentError("invalid boundary axis $d"))
    isnodealigned(r.location, d) || throw(ArgumentError("this placement has no samples on these physical walls"))
    map((1, r.cells[d]+1)) do side
        with_axis(r, d, intersect(r.indices[d], side:side))
    end
end

boundaries(r::Region) = boundaries(r, faceaxis(r))

"""
    halos(r, d)

Return the lower and upper halo regions of `r` along axis `d`, including corners.
"""
function halos(r::Region{N}, d::Int) where {N}
    1 ≤ d ≤ N || throw(ArgumentError("invalid halo axis $d"))
    axis = r.indices[d]
    lo, hi = minmax(first(axis), last(axis))
    n = samplecounts(r)[d]
    map((lo:0, n+1:hi)) do side
        with_axis(r, d, intersect(axis, side))
    end
end

"""
    halo_pairs(r, d)

Return a `(halo, mirror)` pair for each side of axis `d`, lower side first.
Each halo sample is paired with its reflection across the physical wall.
"""
function halo_pairs(r::Region{N}, d::Int) where {N}
    map(halos(r, d), (0, r.cells[d])) do halo, wall
        # At the lower wall, index 0 mirrors to 1 for cells and 2 for nodes.
        mirror = 2wall + 1 + isnodealigned(r.location, d)
        halo, with_axis(halo, d, mirror .- halo.indices[d])
    end
end

function shift_region(r::Region{N}, e::GridOffset{N}) where {N}
    indices = ntuple(Val(N)) do d
        phase = !isnodealigned(r.location, d) + e.doubled[d]
        r.indices[d] .+ fld(phase, 2)
    end
    mask = r.location.mask
    for d in 1:N
        isodd(e.doubled[d]) && (mask ⊻= one(UInt) << (d-1))
    end
    Region(Location(mask), r.cells, indices)
end
Base.:+(r::Region, e::GridOffset) = shift_region(r, e)
Base.:+(e::GridOffset{N}, r::Region{N}) where {N} = r+e
Base.:-(r::Region, e::GridOffset) = r + (-e)
Base.broadcastable(r::Region) = Ref(r)

"""
    intersect(a::Region, b::Region, ...)

Return the sample positions shared by all regions, preserving the order and
placement of the first region.
"""
function Base.intersect(a::Region{N}, b::Region{N}) where {N}
    indices = ntuple(Val(N)) do d
        overlap = intersect(a.indices[d], b.indices[d])
        aligned = isnodealigned(a.location, d) == isnodealigned(b.location, d)
        aligned ? overlap : oftype(overlap, a.indices[d][1:0])
    end
    Region(a.location, a.cells, indices)
end

Base.intersect(a::Region{N}, b::Region{N}, c::Region{N}, rest::Region{N}...) where {N} =
    foldl(intersect, (a, b, c, rest...))
