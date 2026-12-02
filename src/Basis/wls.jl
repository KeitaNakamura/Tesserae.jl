"""
    WLS(kernel)

`WLS` performs a local weighted least squares fit for the `kernel`.
This results in the same kernel used in moving least squares MPM[^MLSMPM].
`kernel` is one of [`BSpline`](@ref) and [`uGIMP`](@ref).

[^MLSMPM]: [Hu, Y., Fang, Y., Ge, Z., Qu, Z., Zhu, Y., Pradhana, A. and Jiang, C., 2018. A moving least squares material point method with displacement discontinuity and two-way rigid body coupling. ACM Transactions on Graphics (TOG), 37(4), pp.1-14.](https://doi.org/10.1145/3197517.3201293)
"""
struct WLS{K <: Kernel, P <: CorrectionPolynomial} <: Basis
    kernel::K
    poly::P
end

WLS(k::Kernel) = WLS(k, Polynomial(Linear()))
WLS(::Kernel, poly::Polynomial) = throw(ArgumentError(unsupported_correction_polynomial("WLS", poly)))

support_width(wls::WLS) = support_width(wls.kernel)
@inline supportnodes(wls::WLS, pt, mesh::CartesianMesh) = supportnodes(wls.kernel, pt, mesh)
@inline supports_filtered_updates(::WLS) = true

@inline update_basis_values!(bw::BasisWeight, wls::WLS, pt, mesh::CartesianMesh) =
    update_basis_values!(bw, wls, pt, mesh, Trues(size(mesh)))
@inline function update_basis_values!(bw::BasisWeight, wls::WLS, pt, mesh::CartesianMesh, filter::AbstractArray{Bool})
    update_wls_values!(bw, wls, pt, mesh, filter)
end

# A whole B-spline support has a closed-form moment matrix, so the fit is skipped.
@inline function update_basis_values!(bw::BasisWeight, wls::WLS{<: Union{BSpline{Quadratic}, BSpline{Cubic}}, <: Polynomial{Linear}}, pt, mesh::CartesianMesh, filter::AbstractArray{Bool})
    indices = supportnodes(bw)
    if has_full_support(bw, indices, filter)
        kernel = wls.kernel
        @inbounds for ip in eachindex(indices)
            nodal_basis_values(bw, Order(0))[ip] = only(nodal_basis_jet(Order(0), kernel, pt, mesh, indices[ip]))
        end
        apply_wls_correction!(bw, wls, pt, mesh, full_support_moment_matrix_inv(kernel, mesh))
    else
        update_wls_values!(bw, wls, pt, mesh, filter)
    end
end
# A degree-`n` cardinal B-spline has unit mass, zero first moment and second
# moment `(n+1)h²/12` over its full support, independent of the particle position,
# from `n = 2` only: at `n = 1` the second moment varies as ξ(1-ξ). `12//(n+1)`
# stays a rational until the division so the result keeps the mesh scalar type --
# a float quotient would promote to Float64, which Metal kernels cannot compile.
@inline function full_support_moment_matrix_inv(::AbstractBSpline{Degree{n}}, mesh::CartesianMesh{dim}) where {n, dim}
    n ≥ 2 || throw(ArgumentError("the full-support moment matrix is position-dependent below degree 2"))
    diagm([1; ones(Vec{dim,Int}) * (12//(n+1)) / spacing(mesh)^2])
end

@inline function update_wls_values!(bw::BasisWeight, wls::WLS, pt, mesh::CartesianMesh, filter::AbstractArray{Bool})
    indices = supportnodes(bw)
    kernel = wls.kernel
    poly = wls.poly
    xₚ = getx(pt)

    M = fastsum(eachindex(indices)) do ip
        @inbounds begin
            i = indices[ip]
            xᵢ = mesh[i]
            w = nodal_basis_values(bw, Order(0))[ip] = only(nodal_basis_jet(Order(0), kernel, pt, mesh, i)) * filter[i]
            P = value(poly, xᵢ - xₚ)
            w * P ⊗ P
        end
    end

    apply_wls_correction!(bw, wls, pt, mesh, inv(M))
end

@inline function apply_wls_correction!(bw::BasisWeight, wls::WLS, pt, mesh::CartesianMesh, M⁻¹)
    indices = supportnodes(bw)
    poly = wls.poly
    xₚ = getx(pt)

    P₀__ = jet(derivative_order(bw), poly, zero(xₚ))
    @inbounds for ip in eachindex(indices)
        i = indices[ip]
        xᵢ = mesh[i]
        w = nodal_basis_values(bw, Order(0))[ip]
        P = value(poly, xᵢ - xₚ)
        wq = w * (M⁻¹ * P)
        set_values!(bw, ip, map(P₀->wq⊡P₀, P₀__))
    end
end

function update_basis_values!(bw::BasisWeight, wls::WLS{<: Union{BSpline{Quadratic}, BSpline{Cubic}, BSpline{Quartic}, BSpline{Quintic}}, Polynomial{MultiLinear}}, pt, mesh::CartesianMesh{dim}, filter::AbstractArray{Bool}) where {dim}
    # A mask breaks the axis-wise decomposition below, so it needs the general matrix.
    filter isa Trues || return update_wls_values!(bw, wls, pt, mesh, filter)

    if dim == 1
        return update_basis_values!(bw, WLS(wls.kernel, Polynomial(Linear())), pt, mesh, filter)
    end

    order = derivative_order(bw)
    vals_axes = wls_axis_jets(scalartype(bw), order, wls.kernel, pt, mesh, supportnodes(bw))
    set_values!(bw, tensor_product_axis_values(order, vals_axes))
end
@inline function scalarize_axis_values(::Order{k}, bw) where {k}
    ntuple(a -> map(only, Tuple(nodal_basis_values(bw, Order(a-1)))), Val(k+1))
end
@generated function tensor_product_axis_values(::Order{k}, vals) where {k}
    quote
        @_inline_meta
        @ntuple $(k+1) a -> prod_each_dimension(Order(a-1), vals...)
    end
end

Base.show(io::IO, wls::WLS) = print(io, WLS, "(", wls.kernel, ", ", wls.poly, ")")

# Matches the pairings `update_basis_values!` above shortcuts.
@inline has_closed_form_moments(::Any, ::Any) = false
@inline has_closed_form_moments(::Union{BSpline{Quadratic}, BSpline{Cubic}}, ::Polynomial{Linear}) = true

# For `MultiLinear` the fit decomposes into `dim` independent 1-D fits, cheaper
# than one pass over the whole support with a `(dim+1)²` inverse. What makes the
# decomposition exact is the absence of a filter, whose type selects between this
# and the general form, so each stays type-stable.
@inline function wls_axis_jets(::Type{T}, order::Order, kernel, pt, mesh::CartesianMesh{dim}, window) where {T, dim}
    wls_1d = WLS(kernel, Polynomial(Linear()))
    ntuple(Val(dim)) do d
        mesh_1d = axismesh(mesh, d)
        vals_1d = allocate_static_basis_values(@NamedTuple{w::T}, wls_1d, Val(1); derivative=order)
        bw_1d = BasisWeight(wls_1d, vals_1d, Scalar(CartesianIndices((window.indices[d],))), order)
        # Must be inlined: otherwise the small MArray escapes and the GPU falls
        # back to dynamic allocation (gpu_gc_pool_alloc).
        update_basis_values!(bw_1d, wls_1d, Vec(getx(pt)[d]), mesh_1d, Trues(size(mesh_1d)))
        scalarize_axis_values(order, bw_1d)
    end
end
