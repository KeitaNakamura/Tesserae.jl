# Track fused broadcasts on a backend that disallows scalar indexing.
struct TrackedArray{T, N, A<:AbstractArray{T, N}} <: AbstractArray{T, N}
    data::A
    calls::Base.RefValue{Int}
end
Base.size(A::TrackedArray) = size(A.data)
function Base.getindex(::TrackedArray, I::Vararg{Int})
    error("scalar indexing is disabled for this backend")
end
function Base.setindex!(::TrackedArray, v, I::Vararg{Int})
    error("scalar indexing is disabled for this backend")
end
Base.view(A::TrackedArray, I...) = TrackedArray(view(A.data, I...), A.calls)
struct TrackedStyle{N} <: Base.Broadcast.AbstractArrayStyle{N} end
Base.Broadcast.BroadcastStyle(::Type{<:TrackedArray{T, N}}) where {T, N} = TrackedStyle{N}()
Tesserae.Adapt.adapt_storage(::Type{Array}, A::TrackedArray) = A.data
function Base.copyto!(A::TrackedArray, bc::Base.Broadcast.Broadcasted{Nothing})
    A.calls[] += 1
    copyto!(A.data, Tesserae.Adapt.adapt(Array, bc))
    A
end

neighbor_sum(A, I) = sum(@view A[I-oneunit(I):I+oneunit(I)])

@testset "Periodic opposite boundaries and alias handling" begin
    F = Region(Face(1), (6, 4))
    ex = first(unitoffsets(Val(2)))
    L, U = boundaries(F)
    p = reshape(Float64.(1:20), 5, 4)
    out = fill(-999., size(F))
    @stencil out[L] = p[L+ex/2]-p[U-ex/2]
    @test out[1:1, :] == p[1:1, :]-p[end:end, :]
    @test all(==(-999.), out[2:end, :])

    C = Region(Cell(), (5,))
    (e,) = unitoffsets(Val(1))
    q = [10., 20., 40., 80., 160.]
    J = intersect(C-e, C+e)
    @stencil q[J] = q[J+e]-q[J-e]
    @test q == [10., 30., 60., 120., 160.]
end

@testset "Ordinary arguments, scalar assignment, and shape errors" begin
    C = Region(Cell(), (5, 4))
    ex = first(unitoffsets(Val(2)))
    p = reshape(Float64.(1:20), 5, 4)
    out = fill(-999., size(p))
    coefficient = reshape(Float64.(1:5), 5, 1)
    J = intersect(C-ex, C+ex)
    @test_throws DimensionMismatch (@stencil out[J] = sin(p[J+ex])-p[J-ex]*coefficient)
    column = Region(Cell(), (5, 1))
    K = intersect(column-ex, column+ex)
    @stencil out[J] = sin(p[J+ex])-p[J-ex]*coefficient[K]
    @test out[2:4, :] == sin.(p[3:5, :])-p[1:3, :].*coefficient[2:4, :]
    @test all(==(-999.), out[[1, end], :])
    @stencil out[C] = 2
    @test all(==(2), out)
    @stencil out[C] = coefficient
    @test out == repeat(coefficient, 1, 4)
    out .= 2
    L = intersect(C, C-ex)
    @stencil out[L] += p[L+ex]
    @test out[1:4, :] == 2 .+ p[2:5, :]
    @test all(==(2), out[end, :])
    wrong_shape = zeros(3, 4)
    @test_throws DimensionMismatch (@stencil out[C] = wrong_shape+p[C])
    F = Region(Face(1), (6, 4))
    @test_throws DimensionMismatch (@stencil out[F] = p[F])
end

@testset "Explicit ranges and ordinary tuple broadcasting" begin
    C = Region(Cell(), (5,))
    (e,) = unitoffsets(Val(1))
    p = [10., 20., 40., 80., 160.]
    out = fill(-999., 5)
    @test_throws BoundsError (@stencil out[C] = p[C+e])
    @test_throws BoundsError (@stencil out[C-e] = p[C])
    @test all(==(-999.), out)
    J = intersect(C-e, C+e)
    @test_throws DimensionMismatch (@stencil out[J] = p[J+e]-p[J-e]+(1., 2., 3., 4., 5.))
    @stencil out[J] = p[J+e]-p[J-e]+(2., 3., 4.)
    @test out == [-999., 32., 63., 124., -999.]
end

@testset "Halo views preserve the backend's broadcast style" begin
    C = Region(Cell(), (5, 4))
    ex = first(unitoffsets(Val(2)))
    qdata = reshape(Float64.(1:42), 7, 6)
    q = OffsetArray(TrackedArray(qdata, Ref(0)), 0:6, 0:5)
    out = OffsetArray(TrackedArray(fill(-999., 7, 6), Ref(0)), 0:6, 0:5)
    @stencil out[C] = abs2(q[C+ex])-abs2(q[C-ex])
    expected = fill(-999., 7, 6)
    expected[2:6, 2:5] = abs2.(qdata[3:7, 2:5])-abs2.(qdata[1:5, 2:5])
    @test parent(out).data == expected
    @test parent(out).calls[] == 1
end

@testset "Stencil indexing and broadcasting" begin
    C = Region(Cell(), (5,))
    F = Region(Face(1), (6,))
    (e,) = unitoffsets(Val(1))
    temperature = [10., 20., 40., 80., 160.]
    flux = fill(NaN, size(F))
    h = [1.0]
    α = 0.1

    I = physical_interior(F)
    @stencil flux[I] = -α * (temperature[I+e/2] - temperature[I-e/2]) / h[1]
    @test isequal(flux, [NaN, -1., -2., -4., -8., NaN])
    @test_throws BoundsError view(temperature, C+e)

    # Apply the wall conditions before computing the divergence.
    L, U = boundaries(F, 1)
    rate = fill(NaN, size(C))
    fill!(flux, NaN)
    @stencil begin
        flux[I] = -α * (temperature[I+e/2] - temperature[I-e/2]) / h[1]
        flux[L] = -α * temperature[L+e/2] / (h[1]/2)
        flux[U] =  α * temperature[U-e/2] / (h[1]/2)
        rate[C] = -(flux[C+e/2] - flux[C-e/2]) / h[1]
    end
    @test flux == [-2., -1., -2., -4., -8., 32.]
    @test rate == [-1., 1., 2., 4., -40.]

    # Dot's ordinary escape syntax still applies to scalar function calls.
    normal = zeros(5)
    once = Ref(0)
    coefficient() = (once[] += 1; 2.0)
    @stencil normal[C] = temperature[C] * $coefficient()
    @test normal == 2temperature
    @test once[] == 1

    # Compound update, alias handling and nested array indexing.
    q = copy(temperature)
    J = intersect(C-e, C+e)
    @stencil q[J] += q[J+e] - q[J-e]
    @test q == [10., 50., 100., 200., 160.]
    fields = [zeros(size(F)), zeros(size(F))]
    d = 2
    @stencil fields[d][I] = temperature[I+e/2] - temperature[I-e/2]
    @test fields[2] == [0., 10., 20., 40., 80., 0.]
    @test all(iszero, fields[1])
end

@testset "Regions with and without halo storage" begin
    C = Region(Cell(), (5,))
    (e,) = unitoffsets(Val(1))
    x = [1., 4., 9., 16., -1.]
    y = zeros(5)
    L = intersect(C, C-e)
    @stencil y[L+e] = sqrt(x[L])
    @test y == [0, 1, 2, 3, 4]
    @test_throws DomainError (@stencil y[C] = sqrt(x[C]))

    padded = OffsetArray(collect(0:6), 0:6)
    @stencil y[C] = padded[C+e]
    @test y == [2, 3, 4, 5, 6]
    indices = CartesianIndices(size(C))
    @stencil y[C] = neighbor_sum((padded,), indices[C])
    @test y == [3, 6, 9, 12, 15]
    @test_throws BoundsError (@stencil y[C] = neighbor_sum((x,), indices[C]))
end

@testset "Transverse differences include the side walls" begin
    V = Region(Vertex(), (5, 4))
    _, ey = unitoffsets(Val(2))
    I = intersect(V-ey, V+ey)
    vx = reshape(collect(1:15), 5, 3)
    shear = fill(-1, size(V))
    @stencil shear[I] = vx[I+ey/2]-vx[I-ey/2]
    @test shear[:, 2:3] == diff(vx; dims=2)
    @test all(==(-1), shear[:, [1, end]])
end

@testset "Explicit regions within a block" begin
    C = Region(Cell(), (5,))
    (e,) = unitoffsets(Val(1))
    L = intersect(C, C-e)
    R = L+e
    p = [10., 20., 40., 80., 160.]
    forward, backward = fill(NaN, 5), fill(NaN, 5)
    result = zeros(5)
    @stencil begin
        forward[L] = p[R] - p[L]
        backward[R] = p[R] - p[L]
        result[C] = forward[C] + backward[C]
    end
    @test isequal(forward, [10., 20., 40., 80., NaN])
    @test isequal(backward, [NaN, 10., 20., 40., 80.])
    @test isequal(result, [NaN, 30., 60., 120., NaN])

    @stencil result = p[C]
    @test result == p
    empty = intersect(C, C+5e)
    @stencil result[empty] = error(p[empty])
    @test result == p
end
