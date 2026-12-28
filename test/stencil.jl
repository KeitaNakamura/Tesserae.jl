using Tesserae, Tesserae.Stencil, Test, LinearAlgebra
using OffsetArrays

@testset "Each placement takes its own sample counts" begin
    mesh = CartesianMesh(1, (0, 32), (0, 24), (0, 16))
    placements = (Cell(), Face(1), Face(2), Face(3), Edge(1), Edge(2), Edge(3), Vertex())
    expected = ((32, 24, 16), (33, 24, 16), (32, 25, 16), (32, 24, 17),
                (32, 25, 17), (33, 24, 17), (33, 25, 16), (33, 25, 17))
    for (location, samples) in zip(placements, expected)
        R = @inferred Region(location, samples)
        @test size(R) == samples
        @test R == Region(location, mesh)
        @test R.cells == (32, 24, 16)
        @test isbitstype(typeof(R))
    end
    @test_throws ArgumentError Region(Cell(), (4, 3); halo=-1)
    @test_throws ArgumentError Region(Face(1), (1, 24))
    @test_throws ArgumentError Region(Face(3), (4, 3))
    @test_throws ArgumentError Region(Edge(3), (4, 3))
end

@testset "Composed selections on 3D placements" begin
    for placement in (Vertex(), Edge(3))
        samples = placement == Vertex() ? (5, 4, 3) : (5, 4, 2)
        R = Region(placement, samples)
        values = reshape(collect(1:prod(samples)), samples)
        left = first(boundaries(R, 1))
        @test physical(left) == left
        @test isempty(values[physical_interior(left)])
        corner = last(boundaries(left, 2))
        @test values[corner] == values[1:1, 4:4, :]
        @test corner == first(boundaries(last(boundaries(R, 2)), 1))
    end
    edge = first(boundaries(Region(Edge(3), (5, 4, 2)), 1))
    @test_throws ArgumentError boundaries(edge, 3)
end

@testset "Boundary and partial-region contracts" begin
    F = Region(Face(1), (5, 3))
    C = Region(Cell(), (4, 3))
    values = reshape(collect(1:12), 4, 3)
    I = physical_interior(F)
    walls = @inferred boundaries(F)
    @test walls isa NTuple{2, Region}
    L, R = walls
    @test size(intersect(F, C), 1) == 0
    ex, ey = unitoffsets(Val(2))
    @test (@inferred intersect(C, C-ex, C-ey)).indices == (1:3, 1:2)
    @test (@inferred intersect(C-ex, C+ex, C-ey, C+ey)).indices == (2:3, 2:2)
    @test physical(F-ex+ey) == intersect(F-ex+ey, F)
    @test physical_interior(F-ex+ey) == intersect(F-ex+ey, I)
    @test physical(I) == I
    @test values[I-ex/2] == values[1:3, :]
    @test values[I+ex/2] == values[2:4, :]
    @test values[L+ex/2] == values[1:1, :]
    @test values[R-ex/2] == values[4:4, :]
    @test size(physical_interior(C)) == (4, 3)
    @test_throws ArgumentError boundaries(C, 1)
    @test_throws ArgumentError boundaries(F, 2)
    @test_throws DimensionMismatch zeros(8, 7)[C]

    V = Region(Vertex(), (5, 4, 3))
    ex, ey, ez = unitoffsets(Val(3))
    @test (@inferred intersect(V-ex, V+ex, V-ey, V+ey, V-ez, V+ez)) == physical_interior(V)
    @test size(physical_interior(V)) == (3, 2, 1)
    @test size(first(boundaries(V, 2))) == (5, 1, 3)
    @test_throws ArgumentError boundaries(V)
    E = Region(Edge(3), (5, 4, 2))
    @test size(physical_interior(E)) == (3, 2, 2)
    @test size(last(boundaries(E, 1))) == (1, 4, 2)
    @test_throws ArgumentError boundaries(E, 3)

    empty_faces = physical_interior(Region(Face(1), (2, 3)))
    f = zeros(2, 3)
    @test size(view(f, empty_faces)) == (0, 3)
end

@testset "Mesh-independent regions" begin
    a = Region(Cell(), CartesianMesh(Float32, 1, (0, 10)))
    b = Region(Cell(), CartesianMesh(2, (-10, 10)))
    @test a == b == Region(Cell(), (10,))
    (e,) = unitoffsets(Val(1))
    @test isequal(a, b)
    @test hash(a) == hash(b)
    @test intersect(a, b) == a
    empty = intersect(a, a+20e)
    @test size(empty) == (0,)
    @test length(Set([empty, empty+e])) == 1
    values = zeros(10)
    @stencil values[a] = ones(10)[b]
    @test all(isone, values)
end

@testset "Cross-component MAC interpolation" begin
    F = Region(Face(1), (6, 4)) # start independently from the x-face placement
    ex, ey = unitoffsets(Val(2))
    h = (0.1, 0.2)
    v = [2*(i-0.5)*h[1]+3*(j-1)*h[2]+1 for i in 1:5, j in 1:5]
    u = similar(v, size(F))
    I = physical_interior(F)
    @views @. u[I] = (v[I+(ex+ey)/2]+v[I+(ex-ey)/2]+
                     v[I+(-ex+ey)/2]+v[I+(-ex-ey)/2])/4
    expected = [2*i*h[1]+3*(j-0.5)*h[2]+1 for i in 1:4, j in 1:4]
    @test maximum(abs, u[I]-expected) < 2e-14
end

@testset "Offset dimensions" begin
    C = Region(Cell(), (5, 4))
    e3 = first(unitoffsets(Val(3)))
    @test_throws MethodError C+e3
    @test_throws MethodError C-e3
end

@testset "Region shifts" begin
    for N in 1:3, mask in 0:(1<<N)-1
        mesh = CartesianMesh(1, ntuple(_ -> (0, 4), N)...)
        R = Region(Tesserae.Stencil.Location(UInt(mask)), mesh)
        for (d, e) in enumerate(unitoffsets(Val(N)))
            target = Tesserae.Stencil.Location(UInt(mask ⊻ (1<<(d-1))))
            @test (R+e/2).location == (R-e/2).location == target
            @test (R+e).location == R.location
            @test e/2+R == R+e/2
            @test (R-e/2)+e == R+e/2
        end
    end
end

@testset "Flux balance including boundary cells" begin
    n = (7, 5)
    h = (0.2, 0.3)
    dt = 0.0001
    T = [1.0+0.1i+0.2j for i in 1:n[1], j in 1:n[2]]
    before = sum(T)*prod(h)
    rate = zero(T)
    C = Region(Cell(), n)
    offsets = unitoffsets(Val(2))
    q = [similar(T, n[1]+1, n[2]), similar(T, n[1], n[2]+1)]
    for d in 1:2
        F = Region(Face(d), size(q[d]))
        I = physical_interior(F)
        L, R = boundaries(F, d)
        f, e, hd = q[d], offsets[d], h[d]
        @views @. f[I] = -(T[I+e/2]-T[I-e/2])/hd
        if d == 1
            @views @. f[L] = -(T[L+e/2]-2)/(hd/2)
            @views @. f[R] = -(3-T[R-e/2])/(hd/2)
        else
            fill!(view(f, L), 0.0)
            fill!(view(f, R), 0.4)
        end
        @views @. rate[C] -= (f[C+e/2]-f[C-e/2])/hd
    end
    @. T += dt*rate
    outward = sum((sum(selectdim(q[d], d, n[d]+1))-sum(selectdim(q[d], d, 1)))*
                  prod(h)/h[d] for d in 1:2)
    @test abs(sum(T)*prod(h)-before+dt*outward) < 1e-14
end

include("stencil/grid.jl")
include("stencil/broadcast.jl")
include("stencil/matrix.jl")
