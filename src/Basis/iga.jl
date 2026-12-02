"""
    IGABasis(degrees)

Basis metadata for tensor-product IGA patches.
"""
struct IGABasis{dim, Degrees <: NTuple{dim, Degree}} <: Basis
    degrees::Degrees
end

degrees(basis::IGABasis) = basis.degrees
basis(mesh::IGAMesh) = IGABasis(degrees(first(patches(mesh))))
nsupportnodes(basis::IGABasis) = prod(degree -> _degree(degree) + 1, degrees(basis))

_generate_supportnodes(::IGABasis, mesh::IGAMesh, dims::Dims{2}) = _generate_cell_supportnodes(mesh, dims)
_generate_supportnodes(::IGABasis, ::IGAMesh, ::Dims) = throw(DimensionMismatch("IGA basis weights must have dimensions (quadrature points, cells)"))

function allocate_static_basis_values(::Type{Prop}, basis::IGABasis, ::Val{dim}; derivative::Order) where {Prop <: NamedTuple, dim}
    check_cell_basis_derivative(derivative)
    A = MArray{Tuple{nsupportnodes(basis)}}
    _allocate_basis_values(A, Prop, Val(dim); derivative)
end

generate_basis_weights(::Type{T}, mesh::IGAMesh, dims...; kwargs...) where {T} = _generate_basis_weights(T, basis(mesh), mesh, _todims(dims...); kwargs...)
generate_basis_weights(mesh::IGAMesh, dims...; kwargs...) = generate_basis_weights(Float64, mesh, dims...; kwargs...)

"""
    generate_quadrature_rule(basis::IGABasis)
    generate_quadrature_rule(T, basis::IGABasis)

Generate the standard [`QuadratureRule`](@ref) for `basis`, using `p + 1`
Gauss–Legendre points in each parametric direction of degree `p`. `T` may be
`Float16`, `Float32`, or `Float64` and defaults to `Float64`.
"""
generate_quadrature_rule(basis::IGABasis) = generate_quadrature_rule(Float64, basis)
function generate_quadrature_rule(::Type{T}, basis::IGABasis{dim}) where {T, dim}
    _check_quadrature_float(T)
    rules = map(degree -> _gauss_legendre_rule(T, degree), degrees(basis))
    _tensor_product_quadrature_rule(_tensor_product_family(Val(dim)), rules)
end
