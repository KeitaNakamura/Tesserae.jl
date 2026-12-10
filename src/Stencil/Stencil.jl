module Stencil

import ..Tesserae: boundaries, generate_grid, spacing, spacing_inv, volume
using ..Tesserae: AbstractMesh, AbstractDevice, CartesianMesh, Vec, Grid, StructArray, check_gridproperty, get_mesh, block_size_log2, @_propagate_inbounds_meta
using ..Tesserae: fillzero!
using StaticArrays: SVector
import Adapt, KernelAbstractions, StructArrays
using OffsetArrays: OffsetArray, no_offset_view

export
    Cell,
    Face,
    Edge,
    Vertex,
    Region,
    interior,
    boundaries,
    unitoffsets,
    coordinates,
    AxisPlane,
    reflect,
    halos,
    regionindices,
    @stencil

include("offset.jl")
include("frame.jl")
include("region.jl")
include("geometry.jl")
include("indices.jl")
include("coordinates.jl")
include("broadcast.jl")
include("macro.jl")
include("grid.jl")

end # Stencil
