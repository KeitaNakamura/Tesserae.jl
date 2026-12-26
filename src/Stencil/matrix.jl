import Base.Broadcast
using Base.Checked: checked_mul
using LinearAlgebra: Transpose, Adjoint

"""
    create_sparse_matrix(region::Region, offsets; ndofs)
    create_sparse_matrix(T, region::Region, offsets; ndofs)

Allocate a zero-valued fixed sparse pattern over the full physical region,
excluding halos. Each offset connects points on the same placement. Pairs
outside the region are omitted. `ndofs` is a positive integer or a pair of
row and column DoF counts, with components contiguous at each sample point.

For example, `(0ex, -ex, ex, -ey, ey)` describes a five-point cell stencil.
Use `@stencil_assemble` to write its coefficients and `fillzero!` to reuse it.
"""
function create_sparse_matrix(region::Region, offsets; ndofs)
    create_sparse_matrix(Float64, region, offsets; ndofs)
end

function create_sparse_matrix(::Type{T}, region::Region{N}, offsets; ndofs) where {T, N}
    isphysicaldomain(region) || throw(ArgumentError("sparse patterns require the full physical region without halos"))
    dofs = ndofs isa Int ? (ndofs, ndofs) : ndofs
    dofs isa Tuple{Int, Int} && all(>(0), dofs) || throw(ArgumentError("DoF counts must be a positive Int or a pair of positive Ints"))
    nr, nc = dofs
    n = reduce(checked_mul, size(region))
    nrows, ncolumns = checked_mul(nr, n), checked_mul(nc, n)
    ids = LinearIndices(size(region))
    I, J = Int[], Int[]
    for offset in offsets
        offset isa GridOffset{N} || throw(ArgumentError("offset dimension must match the region"))
        neighbors = region-offset
        neighbors.location == region.location || throw(ArgumentError("matrix offsets must span whole cells"))
        selected = physical(neighbors)
        for (i, j) in zip(view(ids, selected), view(ids, selected+offset))
            append_dofs!(I, J, node_dofs(i, nr), node_dofs(j, nc), 0, 0)
        end
    end
    spzeros(T, I, J, nrows, ncolumns)
end

# Looking up a slot in this matrix never inserts a missing CSC entry.
struct CSCSlots{A<:AbstractMatrix} <: AbstractMatrix{Int}
    matrix::A
end
Base.size(slots::CSCSlots) = size(slots.matrix)
Base.@propagate_inbounds Base.getindex(slots::CSCSlots{<:SparseMatrixBlockView}, i::Int, j::Int) = storageindex(slots.matrix, i, j)
@inline function Base.getindex(slots::CSCSlots{<:SparseMatrixCSC}, i::Int, j::Int)
    A = slots.matrix
    k = find_row_slot(rowvals(A), nzrange(A, j), i)
    isnothing(k) && missing_entry(i, j)
    k
end

@noinline missing_entry(i, j) = throw(ArgumentError("matrix entry ($i, $j) is absent from the fixed sparse pattern"))

# Dense entries can be addressed directly. CSC entries must all exist before writing.
assembly_storage(A::DenseArray) = A, nothing
assembly_storage(A::SparseMatrixCSC) = nonzeros(A), CSCSlots(A)
assembly_storage(A) = throw(ArgumentError("unsupported stencil assembly storage: $(typeof(A))"))
function assembly_storage(block::SparseMatrixBlockView)
    values, _ = assembly_storage(parent(block))
    values, CSCSlots(block)
end
@inline function assembly_storage(A::SubArray)
    indices = parentindices(A)
    indices isa Tuple{OrdinalRange{<:Integer},OrdinalRange{<:Integer}} ||
        throw(ArgumentError("stencil assembly requires a range of rows and a range of columns"))
    values, entries = assembly_storage(parent(A))
    isnothing(entries) && return A, nothing
    values, view(entries, indices...)
end
function assembly_storage(A::Union{Transpose,Adjoint})
    values, entries = assembly_storage(parent(A))
    isnothing(entries) && return A, nothing
    wrap = A isa Adjoint ? adjoint : transpose
    vec(wrap(values)), transpose(entries)
end

@inline function slot_buffer(rows, cols)
    dims = (size(rows, 1), size(cols, 1), Base.tail(size(rows))...)
    count = reduce(checked_mul, dims)
    # Reuse one buffer for the sparse equations in the block.
    buffer = get(Vector{Int}, task_local_storage(), slot_buffer)::Vector{Int}
    length(buffer) < count && resize!(buffer, count)
    reshape(view(buffer, 1:count), dims)
end

matrix_slots(::Nothing, rows, cols) = (rows, cols)

@inline function matrix_slots(entries, rows, cols)
    slots = slot_buffer(rows, cols)
    @inbounds for I in CartesianIndices(Base.tail(size(rows))), b in axes(cols, 1), a in axes(rows, 1)
        slots[a, b, I] = entries[rows[a, I], cols[b, I]]
    end
    slots
end

Base.@propagate_inbounds column_entry(A::SparseMatrixCSC, i, j) = i, nzrange(A, j)
Base.@propagate_inbounds column_entry(A::SparseMatrixBlockView, i, j) = A.rows[i], A.column_slots[j]

function matrix_slots(entries::CSCSlots, rows, cols)
    A = entries.matrix
    ids = rowvals(matrix_parent(A))
    nr, nc = size(rows, 1), size(cols, 1)
    result = slot_buffer(rows, cols)
    offset = 0
    @inbounds for I in CartesianIndices(Base.tail(size(rows)))
        i, j = rows[1, I], cols[1, I]
        for b in 0:nc-1
            row, column = column_entry(A, i, j+b)
            # Try the previous column's position first. Boundary columns can omit neighbors.
            k = first(column) + offset
            if k > last(column) || ids[k] != row
                k = entries[i, j+b]
                offset = k - first(column)
            end
            result[1, b+1, I] = k
            for a in 1:nr-1
                k+a <= last(column) && ids[k+a] == row+a || missing_entry(i+a, j+b)
                result[a+1, b+1, I] = k+a
            end
        end
    end
    result
end

# A write-only destination for one coefficient or local block per grid point.
struct MatrixEntries{N, V, S, F} <: AbstractArray{Union{Number, AbstractVecOrMat}, N}
    values::V
    slots::S
    op::F
    nr::Int
    nc::Int
    dims::NTuple{N, Int}
end

Adapt.@adapt_structure MatrixEntries
Base.size(dest::MatrixEntries) = dest.dims
# Use the storage backend even when the coefficient is a scalar.
Base.BroadcastStyle(::Type{<:MatrixEntries{N, V}}) where {N, V} = typeof(Base.BroadcastStyle(V))(Val(N))

@inline function entry_index(tables::Tuple, dof, I)
    rows, cols = tables
    a, b = Tuple(dof)
    @inbounds CartesianIndex(rows[a, I], cols[b, I])
end
@inline entry_index(slots, dof, I) = @inbounds slots[dof, I]

@inline function Base.setindex!(dest::MatrixEntries{N}, value, indices::Vararg{Int, N}) where {N}
    @boundscheck checkbounds(dest, indices...)
    nr, nc = dest.nr, dest.nc
    @inline check_matrix_entry_size(value, nr, nc)
    I = CartesianIndex(indices)
    @inbounds for (dof, component) in zip(CartesianIndices((nr, nc)), value)
        k = entry_index(dest.slots, dof, I)
        dest.values[k] = dest.op === identity ? component : dest.op(dest.values[k], component)
    end
    dest
end

struct MatrixSelection{A, R, C}
    matrix::A
    rows::R
    columns::C
end

Base.size(dest::MatrixSelection) = size(dest.rows)
Base.maybeview(A::AbstractMatrix, rows::Region, cols::Region) = MatrixSelection(A, rows, cols)

# Capture the operation when Julia broadcasts A[L,R] ± coefficient.
struct MatrixUpdate{F, D, B}
    op::F
    dest::D
    rhs::B
end

function Broadcast.broadcasted(op::Union{typeof(+), typeof(-)}, dest::MatrixSelection, rhs)
    MatrixUpdate(op, dest, Broadcast.broadcastable(rhs))
end
Base.broadcastable(::MatrixSelection) = throw(ArgumentError("matrix assembly supports =, += and -="))

function Broadcast.materialize!(dest::MatrixSelection, update::MatrixUpdate)
    dest === update.dest || throw(ArgumentError("a matrix update must refer to its destination"))
    assemble!(update.op, dest, update.rhs)
end
Broadcast.materialize!(dest::MatrixSelection, bc::Broadcast.Broadcasted) = assemble!(identity, dest, bc)

function assemble!(op, dest, rhs)
    A, rows, cols = dest.matrix, dest.rows, dest.columns
    Base.require_one_based_indexing(A)
    size(rows) == size(cols) || throw(DimensionMismatch("matrix row and column selections must have equal shapes"))
    rows.cells == cols.cells || throw(DimensionMismatch("matrix regions must share the same domain"))
    row_dims = samplecounts(rows.location, rows.cells)
    col_dims = samplecounts(cols.location, cols.cells)
    rt, ct = matrix_dof_tables(A, row_dims, col_dims)
    row_dofs = view(rt, :, rows.indices...)
    col_dofs = view(ct, :, cols.indices...)
    values, pattern = assembly_storage(A)
    slots = matrix_slots(pattern, row_dofs, col_dofs)
    entries = MatrixEntries(values, slots, op, size(rt, 1), size(ct, 1), size(rows))
    Broadcast.materialize!(entries, rhs)
    A
end

"""
    @stencil_assemble A[rows, columns] += coefficient
    @stencil_assemble begin
        equations...
    end

Assemble corresponding points in `rows` and `columns` into a dense matrix, a
`SparseMatrixCSC`, or a view of either. `A` must use one-based indexing.
The regions must have the same shape and lie within their physical domains.
For CSC storage, each selected entry must exist in the sparse pattern.
Equations execute in order.
Select rows and columns of a matrix view with integer ranges or `:`.

Use `=`, `+=` or `-=` to set, add or subtract coefficients. For multiple degrees
of freedom, supply a local matrix at each point, or a vector if one side has
one degree of freedom.
If the right-hand side reads entries that the same equation writes, copy
them beforehand to avoid reading overwritten values.
"""
macro stencil_assemble(ex)
    update = esc(:(@views @. $ex))
    :(task_local_storage(slot_buffer, Int[]) do
        $update
    end)
end
