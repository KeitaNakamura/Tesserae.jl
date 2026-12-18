struct StencilGridProperties
    x::Vec{2, Float64}
    p::Float64
end

function generated_stencil_grid(mesh::CartesianMesh{N, T}) where {N, T}
    Prop = @NamedTuple{x::Vec{N, T}, p::T}
    generate_grid(Cell(), Prop, mesh;halo=1)
end

@testset "Generated grids share placement, physical bounds and halo axes" begin
    for N in 1:3, T in (Float32, Float64), mask in 0:(1<<N)-1, halo in 0:2
        h = T(0.25)
        counts = ntuple(d -> 6-d, N)
        origin = ntuple(d -> T(d-2), N)
        bounds = ntuple(d -> (origin[d], origin[d]+counts[d]*h), N)
        mesh = CartesianMesh(T, h, bounds...)
        Prop = @NamedTuple{x::Vec{N, T}, p::T, v::Vec{N, T}, active::Bool}
        location = Tesserae.Stencil.Location(UInt(mask))
        grid = generate_grid(location, Prop, mesh;halo)
        storage = @inferred Region(grid)
        region = @inferred physical(storage)
        sizes = ntuple(d -> counts[d]+Int(!iszero(mask & (1<<(d-1)))), N)
        @test grid isa Grid
        @test storage == Region(location, mesh; halo) == Region(location, sizes; halo)
        @test storage.indices == axes(grid)
        @test region == Region(location, mesh)
        @test size(view(grid.p, storage)) == size(grid)
        @test axes(view(grid.x, storage)) == map(Base.OneTo, size(grid))
        inner = @inferred physical_interior(storage)
        @test inner == physical_interior(region)
        @test inner.indices == ntuple(d -> sizes[d] == counts[d] ? (1:counts[d]) : (2:counts[d]), N)
        @test size(region) == sizes
        @test size(grid) == map(n -> n+2halo, sizes)
        @test axes(grid.x) == axes(grid.p) == axes(grid.v) == axes(grid.active) == axes(grid)
        @test map(first, axes(grid)) == ntuple(_ -> 1-halo, N)
        @test map(last, axes(grid)) == map(n -> n+halo, sizes)
        @test eltype(grid) == Prop
        @test all(iszero, grid.p)
        @test all(iszero, grid.v)
        @test !any(grid.active)
        @test spacing(grid.x) === h
        @test volume(grid.x) ≈ prod(counts)*h^N
        for I in CartesianIndices(axes(grid))
            expected = Vec(ntuple(N) do d
                phase = iszero(mask & (1<<(d-1))) ? T(0.5) : zero(T)
                origin[d]+(I[d]-1+phase)*h
            end)
            @test grid.x[I] == expected
        end
        @test size(view(grid.p, region)) == sizes
        @test view(grid.x, region) == view(grid.x, map(Base.OneTo, sizes)...)
        @stencil begin
            grid.p[region] = sum(grid.x[region])
            grid.v[region] = grid.x[region]
        end
        @test grid.p[region] == sum.(grid.x[region])
        @test grid.v[region] == grid.x[region]
        clone = copy(grid)
        @test Region(clone) == storage
        @test clone.x == grid.x
        @test clone.p == grid.p
        @test clone.p !== grid.p
        fillzero!(grid)
        @test grid.x == clone.x
        @test all(iszero, grid.p)
        @test all(iszero, grid.v)
        @test size(mesh) == map(n -> n+1, counts)
        @test mesh[ntuple(_ -> 1, N)...] == Vec(origin)
        explicit = generate_grid(Array, location, Prop, mesh;halo)
        @test Region(explicit) == storage
        @test explicit.x == grid.x
        @test axes(explicit) == axes(grid)
        Field = @NamedTuple{x::Vec{N, T}, q::T}
        reused = generate_grid(Field, grid.x)
        @test reused.x === grid.x
        @test Region(reused) == storage
        @test axes(reused.q) == axes(grid.x)
        @test all(iszero, reused.q)
    end
end

@testset "Halo indices in @foreach and DofMap" begin
    mesh = CartesianMesh(0.25, (0, 1), (0, 1))
    Prop = @NamedTuple{x::Vec{2, Float64}, n::Int, v::Vec{2, Float64}, active::Vec{2, Bool}}
    for halo in (1, 2)
        grid = generate_grid(Cell(), Prop, mesh; halo)
        @threaded @foreach grid=>i begin
            n[i] += 1
        end
        @test all(isone, grid.n)
        @threaded @foreach grid[:,begin]=>i begin
            n[i] += 1
        end
        @test all(==(2), grid.n[:,begin])
        @foreach grid[begin+halo:end-halo,begin+halo:end-halo]=>i begin
            n[i] += 2
        end
        @test all(==(3), grid.n[physical(Region(grid))])
        @test_throws BoundsError @foreach grid[end+1,:]=>i begin
            n[i] = 0
        end

        grid.active[1,1] = Vec(true, true)
        free = DofMap(grid.active)
        k = LinearIndices(grid)[1,1]
        grid.v[1,1] = Vec(2k-1, 2k)
        A = Diagonal(1:2length(grid))
        @test diag(extract(A, free)) == free(grid.v)
        @test free(grid.n) == [3, 3]
        free(grid.n)[1] = 4
        @test grid.n[1,1] == 4

        C = physical(Region(grid))
        free = DofMap(view(grid.active, C))
        @test free(view(grid.n, C)) == [4, 4]
        @test_throws DimensionMismatch free(grid.n)
        @test_throws DimensionMismatch free(grid.v)
    end
end

@testset "Named placements, boundaries and shape contracts" begin
    mesh = CartesianMesh(0.2, (-1, 1), (2, 3), (0, 0.6))
    Prop = @NamedTuple{x::Vec{3, Float64}, p::Float64}
    for location in (Face(1), Face(2), Face(3), Edge(1), Edge(2), Edge(3), Vertex())
        grid = generate_grid(location, Prop, mesh;halo=1)
        R = physical(Region(grid))
        @test R == Region(location, mesh)
        for d in 1:3
            aligned = Tesserae.Stencil.isnodealigned(R.location, d)
            aligned || continue
            B = boundaries(R, d)
            walls = view(grid, B)
            @test walls.x == grid.x[B]
            walls.p .= d
            @test all(==(d), grid.p[B])
            L, U = B
            lower = getindex.(grid.x[L], d)
            upper = getindex.(grid.x[U], d)
            @test all(x -> isapprox(x, first(mesh.axes[d]);atol=8eps(Float64)), lower)
            @test all(x -> isapprox(x, last(mesh.axes[d]);atol=8eps(Float64)), upper)
        end
    end
    regular = generate_grid(Prop, mesh)
    @test_throws ArgumentError Region(regular)
    @test_throws ArgumentError generate_grid(Cell(), Prop, mesh;halo=-1)
    @test_throws ArgumentError generate_grid(Face(4), Prop, mesh)
    @test_throws Exception generate_grid(Cell(), @NamedTuple{x::Vec{2, Float64}, p::Float64}, mesh)
    @test_throws Exception generate_grid(Cell(), @NamedTuple{x::Vec{3, Float32}, p::Float64}, mesh)
    @test_throws Exception generate_grid(Cell(), @NamedTuple{x::Vec{3, Float64}, p::Vector{Float64}}, mesh)
end

@testset "Grid coordinates preserve nonbinary spacing and property structs" begin
    for T in (Float32, Float64)
        mesh = CartesianMesh(T, 0.1, (-0.3, 0.7), (1.1, 1.6))
        Prop = @NamedTuple{X::Vec{2, T}, p::T, history::NTuple{2, T}}
        x, y = mesh.axes
        xc, yc = map(a -> (a[1:end-1]+a[2:end])/2, mesh.axes)
        for (location, xs, ys) in ((Cell(), xc, yc), (Face(1), x, yc), (Face(2), xc, y), (Vertex(), x, y))
            grid = generate_grid(location, Prop, mesh;halo=1)
            @test all(==((zero(T), zero(T))), grid.history)
            R = physical(Region(grid))
            expected = [Vec(xi, yi) for xi in xs, yi in ys]
            @test maximum(norm.(view(grid.X, R).-expected)) ≤ 16eps(T)*maximum(abs, map(last, mesh.axes))
            @test Tesserae.get_mesh(grid) === grid.X
        end
    end
    mesh = CartesianMesh(0.25, (0, 1), (0, 1))
    grid = @inferred generated_stencil_grid(mesh)
    @test (@inferred physical(Region(grid))) == Region(Cell(), mesh)
    custom = generate_grid(Cell(), StencilGridProperties, mesh;halo=1)
    @test custom isa Grid
    @test eltype(custom) == StencilGridProperties
    @test Region(custom) == Region(grid)
    for select in (physical, physical_interior)
        @test !applicable(select, grid)
        @test !applicable(select, grid.x)
        @test !applicable(select, Cell(), mesh)
    end
    @test all(iszero, custom.p)
end

@testset "Vertex grids retain the mesh coordinates" begin
    original = CartesianMesh(0.05, (-0.3, 0.2))
    for mesh in (CartesianMesh(LinRange(-0.3, 0.7, 11)), original[4:10])
        grid = generate_grid(Vertex(), @NamedTuple{x::Vec{1, Float64}}, mesh)
        points = @inferred view(grid.x, Region(grid))
        @test first.(points) == mesh.axes[1]
    end
end

@testset "Public regionindices follows array indexing" begin
    mesh = CartesianMesh(0.25, (0, 1), (0, 1))
    C = Region(Cell(), mesh)
    ex, ey = unitoffsets(Val(2))
    for (A, origin) in ((reshape(1:16, 4, 4), (1, 1)),
                        (OffsetArray(reshape(1:16, 4, 4), -3:0, 7:10), (-3, 7)),
                        (OffsetArray(zeros(6, 4), 0:5, 7:10), (1, 7)),
                        (OffsetArray(zeros(8, 8), -1:6, -1:6), (1, 1)))
        x, y = origin
        cases = ((C, (x:x+3, y:y+3)),
                 (C+ex, (x+1:x+4, y:y+3)),
                 (Region(Cell(), (4, 4), (0:-1:-3, 1:4)), (x-1:-1:x-4, y:y+3)),
                 (intersect(C, C+10ex), (1:0, y:y+3)))
        for (R, expected) in cases
            indices = @inferred regionindices(A, R)
            @test indices == expected
            valid = checkbounds(Bool, A, expected...)
            @test checkbounds(Bool, A, R) == valid
            if valid
                @test view(A, R) == view(A, expected...)
            else
                @test_throws BoundsError view(A, R)
            end
        end
    end
    @test_throws DimensionMismatch regionindices(zeros(3, 4), C)
end

@testset "Even and odd reflections preserve physical values" begin
    for N in 1:3, mask in 0:(1<<N)-1, width in 1:2, odd_axes in 0:(1<<N)-1
        counts = ntuple(d -> 5-d, N)
        mesh = CartesianMesh(1, ntuple(d -> (0, counts[d]), N)...)
        storage = Region(Tesserae.Stencil.Location(UInt(mask)), mesh; halo=width)
        R = physical(storage)
        values = reshape(collect(1:prod(size(R))), size(R))
        parity = ntuple(d -> iszero(odd_axes & (1<<(d-1))) ? 1 : -1, N)
        A = fill(-999, storage.indices...)
        @stencil A[R] = values
        expected = similar(parent(A))
        for (k, I) in enumerate(CartesianIndices(axes(A)))
            reflected = ntuple(N) do d
                n, j = size(R, d), I[d]
                aligned = !iszero(mask & (1<<(d-1)))
                j < 1 ? (aligned ? 2-j : 1-j) : j > n ? (aligned ? 2n-j : 2n+1-j) : j
            end
            sign = prod(1 ≤ I[d] ≤ size(R, d) ? 1 : parity[d] for d in 1:N)
            expected[k] = sign*values[CartesianIndex(reflected)]
        end
        for _ in 1:2
            for d in 1:N, (H, I) in halo_pairs(storage, d)
                @stencil A[H] = parity[d]*A[I]
            end
            @test parent(A) == expected
            @test A[R] == values
        end
    end
end

@testset "Halo selections follow the region" begin
    mesh = CartesianMesh(1, (0, 4), (0, 3))
    F = Region(Face(1), mesh)
    values = reshape(collect(1:15), size(F))
    shifted = OffsetArray(values, -3:1, 7:9)
    @test shifted[F] == values
    for d in 1:2, (H, I) in halo_pairs(F, d)
        @test size(@inferred view(shifted, H)) == ntuple(j -> j == d ? 0 : size(F, j), 2)
        @test size(@inferred view(shifted, I)) == size(H)
    end

    R = Region(Face(1), mesh; halo=1)
    L, U = @inferred halos(R, 1)
    @test L.indices == (0:0, 0:4)
    @test U.indices == (6:6, 0:4)
    @test halos(physical(R), 1) == halos(F, 1)
    @test_throws ArgumentError halos(R, 3)

    ex = first(unitoffsets(Val(2)))
    pairs = @inferred halo_pairs(R-ex, 1)
    @test first.(pairs) == halos(R-ex, 1)
    (H, I), (K, J) = pairs
    @test H.indices == (-1:0, 0:4)
    @test I.indices == (3:-1:2, 0:4)
    @test size(K) == size(J) == (0, 5)
    @test intersect(I, R) == I
end

@testset "Parallel Region planes use ordinary native views" begin
    for N in 1:3, mask in 1:(1<<N)-1, halo in 0:1
        mesh = CartesianMesh(1, ntuple(_ -> (0, 4), N)...)
        storage = Region(Tesserae.Stencil.Location(UInt(mask)), mesh; halo)
        R = physical(storage)
        for d in 1:N
            Tesserae.Stencil.isnodealigned(R.location, d) || continue
            A = halo == 0 ? fill(7, size(R)) : fill(7, storage.indices...)
            L, U = boundaries(R, d)
            indices = ntuple(q -> q == d ? (1:4:5) : R.indices[q], N)
            @test (@inferred regionindices(A, boundaries(R, d))) == indices
            expected = copy(A)
            @views expected[L] .= 0
            @views expected[U] .= 0
            @stencil A[boundaries(R, d)] = 0
            @test A == expected
            @test size(view(A, [L, U])) == ntuple(q -> q==d ? 2 : size(R, q), N)
            @views A[L] .= 3
            @views A[U] .= 5
            @views @. A[[L, U]] = A[[U, L]]
            @test all(==(5), A[L])
            @test all(==(3), A[U])
            @test view(A, [L]) == view(A, L)
            @test view(A, [L, L]) == view(A, L)
            @test (@inferred Base.to_indices(A, ([L, U],))) == indices
        end
    end
    R = Region(Vertex(), (5, 4))
    A = zeros(size(R))
    left, right = boundaries(R, 1)
    bottom, top = boundaries(R, 2)
    @test_throws ArgumentError view(A, [left, top])
    @test_throws ArgumentError view(A, [left, right, bottom])
    @test_throws ArgumentError view(A, [left, Region(Face(1), (5, 3))])
end
