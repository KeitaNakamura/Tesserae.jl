module Stencil

import ..Tesserae: boundaries, generate_grid, spacing, spacing_inv, volume
using ..Tesserae: AbstractMesh, AbstractDevice, CartesianMesh, Vec, Grid, get_mesh, block_size_log2, @_propagate_inbounds_meta
using StaticArrays: SVector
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
    @stencil

include("offset.jl")
include("region.jl")
include("indices.jl")
include("broadcast.jl")
include("macro.jl")
include("grid.jl")

end # Stencil
