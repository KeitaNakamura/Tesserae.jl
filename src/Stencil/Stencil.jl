module Stencil

import ..Tesserae: boundaries, generate_grid, spacing, spacing_inv, volume, create_sparse_matrix
using ..Tesserae: AbstractMesh, AbstractDevice, CartesianMesh, Vec, Grid, get_mesh, block_size_log2, @_propagate_inbounds_meta
using ..Tesserae: append_dofs!, node_dofs, matrix_dof_tables, check_matrix_entry_size, SparseMatrixBlockView
using StaticArrays: SVector
using SparseArrays: SparseMatrixCSC, spzeros, rowvals, nonzeros, nzrange
import Adapt, KernelAbstractions
using OffsetArrays: OffsetArray, no_offset_view

export
    Cell,
    Face,
    Edge,
    Vertex,
    Region,
    physical,
    physical_interior,
    boundaries,
    halos,
    halo_pairs,
    unitoffsets,
    regionindices,
    @stencil,
    @stencil_assemble

include("offset.jl")
include("region.jl")
include("indices.jl")
include("broadcast.jl")
include("macro.jl")
include("matrix.jl")
include("grid.jl")

end # Stencil
