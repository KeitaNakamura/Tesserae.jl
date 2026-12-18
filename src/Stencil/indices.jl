const RegionSelection{N} = Union{Region{N}, AbstractVector{<:Region{N}}}

function placement_name(r::Region{N}) where {N}
    location = r.location
    count = count_ones(location.mask)
    count == 0 && return "Cell()"
    count == 1 && return "Face($(faceaxis(r)))"
    count == N && return "Vertex()"
    count == N-1 && return "Edge($(findfirst(d -> !isnodealigned(location, d), 1:N)))"
    "grid-line axes $(findall(d -> isnodealigned(location, d), 1:N))"
end

"""
    regionindices(A, R)

Return the tuple of index ranges used by `A[R]`, preserving the order of `R`.
`R` can be a region or a vector of one or two parallel planes such as `boundaries(F)`.
"""
function regionindices(A::AbstractArray{T, N}, r::Region{N}) where {T, N}
    counts = samplecounts(r.location, r.cells)
    ntuple(Val(N)) do d
        ax = axes(A, d)
        n = counts[d]
        length(ax) == n && return r.indices[d] .+ (first(ax)-1)
        halo = 1-first(ax)
        halo > 0 && last(ax) == n+halo && return r.indices[d]
        throw(DimensionMismatch("axis $d requires $n samples at $(placement_name(r)), got $(length(ax))"))
    end
end

# Parallel planes form one ordinary Cartesian selection, like A[[1,end],:,:].
# A step range keeps the selector small and usable by native GPU broadcasts.
function regionindices(A::AbstractArray{T, N}, regions::AbstractVector{<:Region{N}}) where {T, N}
    1 ≤ length(regions) ≤ 2 || throw(ArgumentError("select one or two parallel Region planes"))
    a = first(regions)
    left = map(IndexRange, regionindices(A, a))
    length(regions) == 1 && return left
    b = last(regions)
    a.cells == b.cells && a.location == b.location || throw(ArgumentError("combined Regions must share a domain and placement"))
    right = map(IndexRange, regionindices(A, b))
    any(isempty, left) && return right
    any(isempty, right) && return left
    axis = findfirst(d -> left[d] != right[d], 1:N)
    axis === nothing && return left
    all(d -> d == axis || left[d] == right[d], 1:N) ||
        throw(ArgumentError("combined Regions must be parallel planes with matching transverse ranges"))
    length(left[axis]) == length(right[axis]) == 1 || throw(ArgumentError("each selected Region must be one plane along the combined axis"))
    lo, hi = first(left[axis]), first(right[axis])
    distance = hi-lo
    ntuple(d -> d==axis ? (lo:distance:hi) : left[d], Val(N))
end

@inline function Base.to_indices(A::AbstractArray{T, N}, I::Tuple{RegionSelection{N}}) where {T, N}
    regionindices(A, only(I))
end

function Base.checkbounds(::Type{Bool}, A::AbstractArray{T, N}, r::RegionSelection{N}) where {T, N}
    checkbounds(Bool, A, regionindices(A, r)...)
end

# Translate halo indices to the parent's axes so Region views keep its broadcast style.
# With the default OffsetArray view, `view(A, R) .+= 1` on Metal falls back to
# scalar indexing, which Metal disallows.
native_view(A::AbstractArray, indices::Tuple) = view(A, indices...)
function native_view(A::OffsetArray, indices::Tuple)
    shifted = map(indices, axes(A), axes(parent(A))) do index, logical, storage
        index .+ (first(storage)-first(logical))
    end
    native_view(parent(A), shifted)
end

function Base.view(A::OffsetArray, r::RegionSelection)
    native_view(A, regionindices(A, r))
end
