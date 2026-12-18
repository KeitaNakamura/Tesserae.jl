import Base.Broadcast

struct CommonSource{A}
    parent::A
end

common(x) = x
common(A::AbstractArray) = CommonSource(A)

Base.firstindex(A::CommonSource, d...) = firstindex(A.parent, d...)
Base.lastindex(A::CommonSource, d...) = lastindex(A.parent, d...)

# A deferred broadcast operand, not an AbstractArray pretending all of its
# candidate indices can already be read. No field values are read here.
struct RegionOperand{A, N, R<:AbstractRange{Int}}
    parent::A
    indices::NTuple{N, R}
end
function RegionOperand(A::AbstractArray{T, N}, r::RegionSelection{N}) where {T, N}
    RegionOperand(A, regionindices(A, r))
end

# Dispatch on our adapter only. Parent array types keep ownership of their
# view methods; their native views are created after resolving the range.
Base.getindex(A::CommonSource, r::RegionSelection) = RegionOperand(A.parent, r)
Base.getindex(A::CommonSource, indices...) = Base.maybeview(A.parent, indices...)
Base.view(A::CommonSource, r::RegionSelection) = A[r]
Base.view(A::CommonSource, indices...) = view(A.parent, indices...)
Base.size(v::RegionOperand) = map(length, v.indices)
Base.ndims(::RegionOperand{A, N}) where {A, N} = N
Base.axes(v::RegionOperand) = map(Base.OneTo, size(v))
Base.size(v::RegionOperand, d::Integer) = d > ndims(v) ? 1 : size(v)[d]
Base.axes(v::RegionOperand, d::Integer) = Base.OneTo(size(v, d))
Base.eltype(::Type{<:RegionOperand{A}}) where {A} = eltype(A)
Base.broadcastable(v::RegionOperand) = v

# Keep expressions deferred through blocks and macros until the destination
# resolves their common range. Native array styles take over after lowering.
struct CommonStyle <: Broadcast.BroadcastStyle end
Broadcast.BroadcastStyle(::Type{<:RegionOperand}) = CommonStyle()
Broadcast.BroadcastStyle(::CommonStyle, ::Broadcast.BroadcastStyle) = CommonStyle()
Broadcast.BroadcastStyle(::CommonStyle, ::CommonStyle) = CommonStyle()
Broadcast.BroadcastStyle(::CommonStyle, ::Broadcast.Unknown) = CommonStyle()
Broadcast.materialize(bc::Broadcast.Broadcasted{CommonStyle}) = bc

function Base.getindex(::RegionOperand, indices...)
    throw(ArgumentError("common-region inputs require an in-place broadcast with a common-region destination"))
end

function available(v::RegionOperand)
    map(v.indices, axes(v.parent)) do r, ax
        span = findall(in(ax), r)
        first(span):last(span)
    end
end

# Work in local broadcast coordinates, not absolute physical coordinates.
# This also permits paired reads from opposite periodic boundaries.
# Keep local bounds and slices as UnitRanges; physical selections retain their step.
function restrict(bounds, v::RegionOperand)
    valid = available(v)
    ntuple(length(bounds)) do d
        d > ndims(v) && return bounds[d]
        if size(v)[d] == 1
            isempty(valid[d]) ? (1:0) : bounds[d]
        else
            intersect(bounds[d], valid[d])
        end
    end
end
restrict(bounds, bc::Broadcast.Broadcasted) = foldl(restrict, bc.args; init = bounds)
restrict(bounds, x) = bounds

function localslices(x, bounds)
    ntuple(ndims(x)) do d
        axis = axes(x, d)
        d > length(bounds) && return first(axis):last(axis)
        isempty(bounds[d]) ? (1:0) : size(x)[d] == 1 ? (first(axis):last(axis)) : bounds[d]
    end
end
function lower(v::RegionOperand, bounds)
    indices = map(getindex, v.indices, localslices(v, bounds))
    !Base.has_offset_axes(v.parent) && indices == axes(v.parent) ? v.parent : native_view(v.parent, indices)
end
lower(x::AbstractArray, bounds) = view(x, localslices(x, bounds)...)
lower(x::Tuple, bounds) = length(x) == 1 ? x : x[bounds[1]]
lower(x, bounds) = x
function lower(bc::Broadcast.Broadcasted, bounds)
    Broadcast.broadcasted(bc.f, map(x -> lower(x, bounds), bc.args)...)
end

# Specialize Base's broadcast kernel after resolving the native array types.
@noinline materialize_native!(dest, expression) = Broadcast.materialize!(dest, expression)

function common_range(bc, dest, others...)
    # Check ordinary broadcasting compatibility before cropping anything.
    checked = Broadcast.instantiate(Broadcast.Broadcasted(bc.f, bc.args, axes(dest)))
    bounds = foldl(restrict, others; init=available(dest))
    checked, restrict(bounds, checked)
end

function Broadcast.materialize!(dest::RegionOperand, bc::Broadcast.Broadcasted)
    checked, bounds = common_range(bc, dest)
    native_dest = lower(dest, bounds)
    any(isempty, bounds) && return native_dest
    native_bc = lower(checked, bounds)
    # Native broadcast owns numerical execution and its normal alias handling.
    materialize_native!(native_dest, native_bc)
    native_dest
end
