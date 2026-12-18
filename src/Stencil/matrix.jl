using KernelAbstractions: @index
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
        selected = intersect(region, neighbors)
        shifted = selected+offset
        for (i, j) in zip(CartesianIndices(selected.indices), CartesianIndices(shifted.indices))
            append_dofs!(I, J, node_dofs(ids[i], nr), node_dofs(ids[j], nc), 0, 0)
        end
    end
    spzeros(T, I, J, nrows, ncolumns)
end

function matrix_nodes(r::Region)
    nodes = CartesianIndices(samplecounts(r.location, r.cells))
    RegionOperand(nodes, r.indices)
end

# Looking up a slot in this matrix never inserts a missing CSC entry.
struct CSCSlots{A<:SparseMatrixCSC} <: AbstractMatrix{Int}
    matrix::A
end
Base.size(slots::CSCSlots) = size(slots.matrix)
@inline function Base.getindex(slots::CSCSlots, i::Int, j::Int)
    A = slots.matrix
    column = nzrange(A, j)
    rows = rowvals(A)
    k = searchsortedfirst(rows, i, first(column), last(column), Base.Order.Forward)
    k in column && rows[k] == i && return k
    missing_entry(i, j)
end

@noinline missing_entry(i, j) = throw(ArgumentError("matrix entry ($i, $j) is absent from the fixed sparse pattern"))

# Dense entries can be addressed directly. CSC entries must all exist before writing.
assembly_storage(A::DenseArray) = A, nothing
assembly_storage(A::SparseMatrixCSC) = nonzeros(A), CSCSlots(A)
assembly_storage(A) = throw(ArgumentError("unsupported stencil assembly storage: $(typeof(A))"))
@inline function assembly_storage(A::Union{SubArray,SparseMatrixBlockView})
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

function slot_buffer(buffer, n, nodes)
    count = checked_mul(n, length(nodes))
    isnothing(buffer) && (buffer = Int[])
    length(buffer) < count && resize!(buffer, count)
    reshape(view(buffer, 1:count), n, size(nodes)...)
end

matrix_slots!(buffer, ::Nothing, rows, cols, rt, ct) = (rows, cols, rt, ct)

@inline function matrix_slots!(buffer, entries, rows, cols, rt, ct)
    dofs = CartesianIndices((size(rt, 1), size(ct, 1)))
    slots = slot_buffer(buffer, length(dofs), rows)
    @inbounds for I in CartesianIndices(size(rows)), (c, dof) in enumerate(dofs)
        i = rt[dof[1], rows[I]]
        j = ct[dof[2], cols[I]]
        slots[c, I] = entries[i, j]
    end
    slots
end

function matrix_slots!(buffer, entries::CSCSlots, rows, cols, rt, ct)
    A = entries.matrix
    nr, nc = size(rt, 1), size(ct, 1)
    result = slot_buffer(buffer, checked_mul(nr, nc), rows)
    offset = 0
    @inbounds for I in CartesianIndices(size(rows))
        i, j = rt[1, rows[I]], ct[1, cols[I]]
        for b in 0:nc-1
            column = nzrange(A, j+b)
            # Try the previous column's position first. Boundary columns can omit neighbors.
            k = first(column) + offset
            if k > last(column) || rowvals(A)[k] != i
                k = entries[i, j+b]
                offset = k - first(column)
            end
            result[b*nr+1, I] = k
            for a in 1:nr-1
                k+a <= last(column) && rowvals(A)[k+a] == i+a || missing_entry(i+a, j+b)
                result[b*nr+a+1, I] = k+a
            end
        end
    end
    result
end

# Validate the effective paired selection before writing. Region bounds and
# right-hand-side reads use the same common-range rules as @stencil.
function stencil_assemble!(op, A::AbstractMatrix, rows::Region{N}, columns::Region{N}, rhs, buffer=nothing) where {N}
    Base.require_one_based_indexing(A)
    size(rows) == size(columns) || throw(DimensionMismatch("matrix row and column selections must have equal shapes"))
    rows.cells == columns.cells || throw(DimensionMismatch("matrix regions must share the same domain"))
    row_operand, column_operand = matrix_nodes(rows), matrix_nodes(columns)
    rt, ct = matrix_dof_tables(A, row_operand.parent, column_operand.parent)
    nr, nc = size(rt, 1), size(ct, 1)
    bc = rhs isa Broadcast.Broadcasted ? rhs : Broadcast.broadcasted(identity, rhs)
    checked, bounds = common_range(bc, row_operand, column_operand)
    any(isempty, bounds) && return A
    row_nodes, column_nodes = lower(row_operand, bounds), lower(column_operand, bounds)
    values, entries = assembly_storage(A)
    backend = KernelAbstractions.get_backend(values)
    slots = matrix_slots!(buffer, entries, row_nodes, column_nodes, rt, ct)
    args = map(x -> lower(x, bounds), checked.args)
    expression = Broadcast.Broadcasted(checked.f, args, axes(row_nodes))
    assemble_entries_kernel!(backend)(values, slots, expression, op, nr, nc; ndrange=size(row_nodes))
    A
end

@inline function entry_index(tables::Tuple, c, I)
    rows, cols, rt, ct = tables
    dofs = CartesianIndices((size(rt, 1), size(ct, 1)))
    a, b = Tuple(dofs[c])
    @inbounds CartesianIndex(rt[a, rows[I]], ct[b, cols[I]])
end
@inline entry_index(slots, c, I) = @inbounds slots[CartesianIndex(c, I)]

KernelAbstractions.@kernel function assemble_entries_kernel!(values, slots, expression, op, nr, nc)
    I = @index(Global, Cartesian)
    value = expression[I]
    @inline check_matrix_entry_size(value, nr, nc)
    @inbounds for (c, component) in enumerate(value)
        k = entry_index(slots, c, I)
        values[k] = op === identity ? component : op(values[k], component)
    end
end

# Capture a fused RHS before Julia materializes it, including when all its
# operands are ordinary arrays. Assembly selects the valid points first.
struct AssemblyRHS{T}
    value::T
end
Broadcast.broadcasted(::Type{AssemblyRHS}, value) = AssemblyRHS(value)

function assembly_equations(ex, source, buffer=nothing)
    ex isa LineNumberNode && return ex
    ex isa Expr || throw(ArgumentError("@stencil_assemble expects a matrix update or a block of updates"))
    ex.head === :block && return Expr(:block, map(x -> assembly_equations(x, source, buffer), ex.args)...)
    ex.head in (:(=), :(+=), :(-=)) || throw(ArgumentError("matrix assembly supports =, += and -="))
    lhs, rhs = ex.args
    lhs isa Expr && lhs.head === :ref && length(lhs.args) == 3 ||
        throw(ArgumentError("matrix assembly requires A[rows, columns] on the left-hand side"))
    A, rows, columns = lhs.args
    op = ex.head === :(=) ? identity : ex.head === :(+=) ? (+) : (-)
    dotted = Expr(:macrocall, GlobalRef(Base.Broadcast, Symbol("@__dot__")), source, common_refs(rhs))
    values = Expr(:macrocall, GlobalRef(Base, Symbol("@views")), source, :($AssemblyRHS.($dotted).value))
    Expr(:call, stencil_assemble!, op, A, rows, columns, values, buffer)
end

"""
    @stencil_assemble A[rows, columns] += coefficient
    @stencil_assemble begin
        equations...
    end

Assemble corresponding points in `rows` and `columns` into a dense matrix, a
`SparseMatrixCSC`, or a view of either. `A` must use one-based indexing.
The regions must have the same shape.
For CSC storage, each selected entry must exist in the sparse pattern.
Equations execute in order and use the common valid range of `@stencil`.
Select rows and columns of a matrix view with integer ranges or `:`.

Use `=`, `+=` or `-=` to set, add or subtract coefficients. For multiple degrees
of freedom, supply a local matrix at each point, or a vector if one side has
one degree of freedom.
If the right-hand side reads entries that the same equation writes, copy
them beforehand to avoid reading overwritten values.
"""
macro stencil_assemble(ex)
    ex isa Expr && ex.head === :block || return esc(assembly_equations(ex, __source__))
    buffer = gensym(:slots)
    equations = assembly_equations(ex, __source__, buffer)
    esc(:(let $buffer = $(Vector{Int})()
        $equations
    end))
end
