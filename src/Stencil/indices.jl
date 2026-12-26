"""
    regionindices(A, R::Region)

Return the tuple of index ranges used by `A[R]`, preserving the order of `R`.
"""
function regionindices(A::AbstractArray{T, N}, r::Region{N}) where {T, N}
    counts = samplecounts(r.location, r.cells)
    ntuple(Val(N)) do d
        ax = axes(A, d)
        n = counts[d]
        length(ax) == n && return r.indices[d] .+ (first(ax)-1)
        halo = 1-first(ax)
        halo > 0 && last(ax) == n+halo && return r.indices[d]
        throw(DimensionMismatch("axis $d has indices $(first(ax)):$(last(ax)), expected $n samples or symmetric halos around 1:$n"))
    end
end

@inline function Base.to_indices(A::AbstractArray{T, N}, I::Tuple{Region{N}}) where {T, N}
    regionindices(A, only(I))
end

function Base.checkbounds(::Type{Bool}, A::AbstractArray{T, N}, r::Region{N}) where {T, N}
    checkbounds(Bool, A, regionindices(A, r)...)
end

# Index the same samples in one-based storage, including any halos.
storagearray(A::AbstractArray) = no_offset_view(A)

function storageindices(A::AbstractArray, r::Region)
    indices = map(regionindices(A, r), axes(A)) do index, ax
        index .+ (1-first(ax))
    end
    # Passing one index keeps GPU views linked to their parent for alias checks.
    CartesianIndices(indices)
end

# Keep the backend's broadcast style. A view of the OffsetArray itself
# falls back to scalar indexing on Metal.
Base.view(A::OffsetArray, r::Region) = view(storagearray(A), storageindices(A, r))
