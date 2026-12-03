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

# Map parent Gauss points from [-1, 1]^dim to the selected knot span.
span_point(patch::IGAPatch, span::CartesianIndex, X::Vec) = Vec(map(span_point, patch.knot_vectors, Tuple(span), Tuple(X)))
span_point(knot_vector, span, X) = (knot_vector[span] + knot_vector[span+1] + (knot_vector[span+1] - knot_vector[span]) * X) / 2

# Apply only the parent-to-span Jacobian to a Gauss weight; physical Jacobians are handled later.
span_weight(patch::IGAPatch, span::CartesianIndex, w) = w * prod(map(span_weight, patch.knot_vectors, Tuple(span)))
span_weight(knot_vector, span) = (knot_vector[span+1] - knot_vector[span]) / 2

"""
    iga_basis_values_and_gradients(patch::IGAPatch, span::CartesianIndex, ξ::Vec, order=Order(1))

Evaluate the tensor-product B-spline basis functions and their parametric
gradients on a patch span. With `Order(0)`, the gradient result is `nothing`.
"""
@generated function iga_basis_values_and_gradients(patch::IGAPatch{dim,T,Degrees}, span::CartesianIndex{dim}, ξ::Vec{dim}, order::Order{k}=Order(1)) where {dim, T, Degrees, k}
    support_dims = map(degree -> degree.parameters[1] + 1, fieldtypes(Degrees))
    support_indices = map(Tuple, CartesianIndices(support_dims))
    values = map(I -> :(only(tuple_otimes(map(getindex, N, $I)))), support_indices)
    gradient_code = if k == 1
        gradients = map(support_indices) do I
            axis_jets = :(map(tuple, map(getindex, N, $I), map(getindex, dN, $I)))
            :(only(prod_each_dimension(Order(1), $axis_jets...)))
        end
        quote
            dN = map(last, values_1d)
            SVector(($(gradients...),))
        end
    end
    quote
        values_1d = map(cox_de_boor_values_and_derivatives, degrees(patch), patch.knot_vectors, Tuple(span), Tuple(ξ), nfill(order, Val($dim)))
        N = map(first, values_1d)
        SVector(($(values...),)), $gradient_code
    end
end

"""
    rational_basis_values_and_gradients(N::SVector{L}, dN::SVector{L}, weights::SVector{L})

Convert B-spline basis values and gradients to rational basis values and
gradients using control point weights.
"""
@inline function rational_basis_values_and_gradients(N::SVector{L}, dN::Union{SVector{L}, Nothing}, weights::SVector{L}) where {L}
    W = sum(N .* weights)
    R = map((Nᵢ, wᵢ) -> Nᵢ*wᵢ/W, N, weights)
    dN === nothing && return R, nothing
    dW = sum(dN .* weights)
    dR = map((Nᵢ, dNᵢ, wᵢ) -> wᵢ*(dNᵢ*W - Nᵢ*dW)/W^2, N, dN, weights)
    R, dR
end

"""
    iga_span_basis(patch, span, qpt, weights, indices)

Basis values and parametric gradients at one quadrature point of a knot span,
made rational when the mesh carries control-point `weights`.
"""
@inline function iga_span_basis(patch::IGAPatch, span::CartesianIndex, qpt::Vec, weights, indices, order::Order=Order(1))
    ξ = span_point(patch, span, qpt)
    N, dNdξ = iga_basis_values_and_gradients(patch, span, ξ, order)
    rational_basis_values_and_gradients(N, dNdξ, weights, indices)
end

@inline rational_basis_values_and_gradients(N, dN, ::Nothing, indices) = (N, dN)
@inline rational_basis_values_and_gradients(N, dN, weights::AbstractVector, indices) =
    rational_basis_values_and_gradients(N, dN, weights[indices])

"""
    cox_de_boor_values_and_derivatives(degree::Degree{p}, knot_vector::AbstractVector, span::Int, ξ::Real)

Evaluate the active 1D B-spline basis functions and their derivatives on a
knot span.

The returned `(N, dN)` follows the basis-index ordering `span-p:span`.
For `p ≥ 1`, the degree `p-1` values are shared between
`N` and `dN`, avoiding the repeated recursive work of separate value and
derivative calls.
"""
@inline function cox_de_boor_values_and_derivatives(degree::Degree{p}, knot_vector::AbstractVector, span::Int, ξ::Real, order::Order{k}=Order(1)) where {p, k}
    p == 0 && return SVector(cox_de_boor_value(degree, knot_vector, span, ξ)), k == 0 ? nothing : SVector(zero(ξ))
    @boundscheck checkbounds(knot_vector, (span-p):(span+p+1))
    a, b = knot_vector[span], knot_vector[span+1]
    T = promote_type(eltype(knot_vector), typeof(ξ))
    # The division-first recurrence can overflow on a subnormal span.
    if !(a ≤ ξ < b && T <: Union{Float32, Float64}) || T(b) - T(a) < floatmin(T)
        return recursive_cox_de_boor_values_and_derivatives(degree, knot_vector, span, ξ, order)
    end
    values = MVector{p+1,T}(undef)
    left, right = MVector{p,T}(undef), MVector{p,T}(undef)
    # Differentiate with the degree-(p-1) values before overwriting them.
    @inbounds bspline_span_values!(values, left, right, knot_vector, span, p-1, ξ)
    derivatives = k == 0 ? nothing : SVector(ntuple(Val(p+1)) do a
        @inbounds begin
            l = a == 1 ? zero(T) : values[a-1]
            r = a == p+1 ? zero(T) : values[a]
            _cox_de_boor_term(p, knot_vector[span+a-1] - knot_vector[span-p+a-1], l) -
                _cox_de_boor_term(p, knot_vector[span+a] - knot_vector[span-p+a], r)
        end
    end)
    bspline_span_step!(values, left, right, knot_vector, span, p, ξ)
    SVector(values), derivatives
end

@inline function recursive_cox_de_boor_values_and_derivatives(degree::Degree{p}, knot_vector::AbstractVector, span::Int, ξ::Real, ::Order{k}) where {p, k}
    lower = ntuple(a -> cox_de_boor_value(Degree{p-1}(), knot_vector, span-p+a-1, ξ), Val(p+2))
    jets = ntuple(Val(p+1)) do a
        i = span-p+a-1
        left = knot_vector[i+p] - knot_vector[i]
        right = knot_vector[i+p+1] - knot_vector[i+1]
        N = _cox_de_boor_term(ξ - knot_vector[i], left, lower[a]) +
            _cox_de_boor_term(knot_vector[i+p+1] - ξ, right, lower[a+1])
        dN = k == 0 ? nothing : _cox_de_boor_term(p, left, lower[a]) - _cox_de_boor_term(p, right, lower[a+1])
        N, dN
    end
    SVector(map(first, jets)), k == 0 ? nothing : SVector(map(last, jets))
end

@inline function cox_de_boor_value(::Degree{0}, knot_vector::AbstractVector, i::Int, ξ::Real)
    ifelse(knot_vector[i] ≤ ξ < knot_vector[i+1], one(ξ), zero(ξ))
end
@inline function cox_de_boor_value(::Degree{p}, knot_vector::AbstractVector, i::Int, ξ::Real) where {p}
    degree = Degree{p-1}()
    left = _cox_de_boor_term(ξ - knot_vector[i], knot_vector[i+p] - knot_vector[i], cox_de_boor_value(degree, knot_vector, i, ξ))
    right = _cox_de_boor_term(knot_vector[i+p+1] - ξ, knot_vector[i+p+1] - knot_vector[i+1], cox_de_boor_value(degree, knot_vector, i+1, ξ))
    left + right
end

@inline _cox_de_boor_term(a, b, c) = iszero(b) ? zero(c) : a * c / b
