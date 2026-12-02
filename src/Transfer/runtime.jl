# -----------------------------------------------------------------------------
#  Transfer runtime
# -----------------------------------------------------------------------------

# `BasisWeightArray` is itself an `AbstractArray{<: BasisWeight}`, so its methods
# must be the more specific ones.
@inline function transfer_support_window(weights::BasisWeightArray, p)
    @_propagate_inbounds_meta
    supportnodes_storage(weights)[p]
end
@inline function transfer_support_window(weights::AbstractArray{<: BasisWeight}, p)
    @_propagate_inbounds_meta
    supportnodes(weights[p])
end

# `p` may be a linear index into a multi-dimensional particle space (FEM weights
# are quadrature point x cell), so the window storage supplies its shape.
@inline function weight_prop_view(weights::BasisWeightArray, ::Val{name}, p) where {name}
    @_propagate_inbounds_meta
    storage = supportnodes_storage(weights)
    A = getproperty(weights, name)
    view(A, nfill(:, Val(ndims(A) - ndims(storage)))..., particle_cartesian(storage, p))
end
@inline function weight_prop_view(weights::AbstractArray{<: BasisWeight}, ::Val{name}, p) where {name}
    @_propagate_inbounds_meta
    getproperty(weights[p], name)
end
@inline particle_cartesian(storage, p::Integer) = (@_propagate_inbounds_meta; CartesianIndices(storage)[p])
@inline particle_cartesian(storage, p::CartesianIndex) = p

@generated function weight_columns(weights, ::Val{names}, p) where {names}
    if weights <: BasisWeightArray && !all(n -> hasfield(fieldtype(weights, :vals), n), names)
        return :(error("no such weight property among ", $(QuoteNode(names))))
    end
    views = [:(weight_prop_view(weights, Val($(QuoteNode(n))), p)) for n in names]
    quote
        @_propagate_inbounds_meta
        NamedTuple{$names}(($(views...),))
    end
end

@generated function weight_node_values(cols::NamedTuple{names}, ip) where {names}
    values = [:(cols.$name[ip]) for name in names]
    quote
        @_propagate_inbounds_meta
        NamedTuple{$names}(($(values...),))
    end
end

# For an `SpGrid` the node index carries its storage slot as an `SpIndex`.
@inline function transfer_nodeindex(grid::SpGrid, window, ip)
    @_propagate_inbounds_meta
    spinds = get_spinds(grid)
    i = window[ip]
    @boundscheck checkbounds(spinds, i)
    @inbounds spinds[i]
end
@inline function transfer_nodeindex(grid, window, ip)
    @_propagate_inbounds_meta
    window[ip]
end

struct P2GSpGridStorageIndex
    i::Int
end

Base.@propagate_inbounds p2g_write_index(grid, i) = i
Base.@propagate_inbounds p2g_write_index(grid::Grid, i::CartesianIndex) = LinearIndices(grid)[i]
Base.@propagate_inbounds p2g_write_index(grid::SpGrid, i::CartesianIndex) = p2g_write_index(grid, get_spinds(grid)[Tuple(i)...])
# `@boundscheck` means debug mode only: the macros wrap the generated body in
# `@inbounds` outside `debug_mode`, and calling `update_sparsity!` first is the
# caller's obligation. Do not promote it to an unconditional check without
# re-measuring; making it fire in release costs a noticeable fraction of an
# `SpGrid` transfer, as does accumulating a flag to raise once per particle.
@inline function p2g_write_index(::SpGrid, i::SpIndex)
    si = storageindex(i)
    @boundscheck iszero(si) && error("@P2G: inactive SpGrid support node. Call update_sparsity! before @P2G.")
    P2GSpGridStorageIndex(si)
end

@inline function add!(A::SpArray{T}, i::P2GSpGridStorageIndex, v::T) where {T}
    @_propagate_inbounds_meta
    @debug checkbounds(get_data(A), i.i)
    @inbounds get_data(A)[i.i] += v
    A
end

@inline _atomic_index(A::HybridArray{<:Any, <:Any, <:SpArray}, i::P2GSpGridStorageIndex) = i.i

# Every equation in the grid-only part reads and writes only its own node, which
# is the same walk `@foreach` runs, so it shares the loops and kernels in foreach.jl.
P2G_nosum(f::F, device::AbstractDevice, schedule::Val, grid) where {F} =
    foreach_loop(f, device, schedule, grid)

function check_transfer_arguments(macroname, grid, particles, weights, partition)
    get_mesh(grid) isa AbstractMesh || error("$macroname: grid must have a mesh")
    eltype(weights) <: BasisWeight || error("$macroname: invalid `BasisWeight`s, got type $(typeof(weights))")
    if grid isa SpGrid
        eltype(weights) <: BasisWeight{CPDI} && cpdi_spgrid_error(macroname)
        if length(propertynames(grid)) > 1
            isempty(get_data(getproperty(grid, 2))) && error("$macroname: SpGrid indices not activated")
        end
    end
    length(particles) ≤ length(weights) ||
        error("$macroname: `weights` must cover the particles: got $(length(weights)) weights for $(length(particles)) particles")
    device = get_device(grid)
    get_device(particles) == get_device(weights) == device ||
        error("$macroname: grid, particles, and weights must be on the same device: got $device, $(get_device(particles)), $(get_device(weights))")
    check_partition_for_transfer(macroname, device, grid, particles, weights, partition)
end

# A partition must live where the transfer runs: `CPUBlockStrategy` schedules CPU
# threads, `GPUBlockStrategy` schedules GPU workgroups.
check_partition_for_transfer(macroname, ::CPUDevice, grid, particles, weights, ::Nothing) = nothing
check_partition_for_transfer(macroname, ::GPUDevice, grid, particles, weights, ::Nothing) = nothing
function check_partition_for_transfer(macroname, ::GPUDevice, grid, particles, weights, partition::Partition{<: GPUBlockStrategy})
    macroname == "@P2G" || error("$macroname: the block-scheduled GPU transfer only supports @P2G so far. Use partitionless $macroname on GPU.")
    weights isa BasisWeightArray || error("$macroname: the block-scheduled GPU transfer requires weights from `generate_basis_weights`")
    check_partition_for_transfer(macroname, grid, particles, weights, strategy(partition))
end
function check_partition_for_transfer(macroname, ::GPUDevice, grid, particles, weights, partition)
    error("$macroname: this Partition lives on the CPU. Transfer it with `gpu(partition)` and `update!` it on the device.")
end
function check_partition_for_transfer(macroname, ::CPUDevice, grid, particles, weights, ::Partition{<: GPUBlockStrategy})
    error("$macroname: this Partition lives on the GPU. Construct a CPU one with `Partition(mesh)`.")
end
function check_partition_for_transfer(macroname, ::CPUDevice, grid, particles, weights, partition::Partition)
    check_partition_for_transfer(macroname, grid, particles, weights, strategy(partition))
end
check_partition_for_transfer(macroname, grid, particles, weights, strat) = nothing
function check_partition_for_transfer(macroname, grid, particles, weights, strat::BlockStrategy)
    nblocks(get_mesh(grid)) == nblocks(strat) ||
        error("$macroname: the grid's mesh does not match the mesh the `Partition` was built for")
    if nassigned(strat) == 0
        error("$macroname: No particles assigned to any block in Partition")
    end
    length(strat.particleindices) == length(particles) ||
        error("$macroname: `update!(partition, particles.x)` must run with these particles before the transfer")
    check_partition_support(macroname, transfer_basis(weights), strat)
end
function check_partition_support(macroname, b, strat)
    if support_width(b) > blockwidth(strat)
        error("$macroname: Block size for `Partition` is too small for basis $b. Increase `block_size_log2=Val(...)` on the `CartesianMesh` to ensure block size is ≥ kernel support.")
    end
end

# Reading `first(weights)` from a `BasisWeightArray` builds the row struct the
# weight-references note in program.jl calls out as expensive; the array itself
# already knows its basis.
transfer_basis(weights::AbstractArray) = basis(first(weights))
transfer_basis(weights::BasisWeightArray) = basis(weights)
