# Run these Metal tests locally. GitHub CI does not include this file.

using Tesserae
using Metal
using SparseArrays
using Test

Metal.allowscalar(false)

@testset "Metal sparse transfers" begin
    for device in (Tesserae.MetalDevice{Tesserae.CastFloat32}(),
                   Tesserae.MetalDevice{Tesserae.PreserveEltype}())
        for A in (spzeros(Float32, 3, 3), spzeros(Float64, 3, 3),
                  spzeros(Vec{2,Float64}, 3, 3), sparsevec([1], [1.0], 3))
            @test_throws ArgumentError device(A)
        end

        blocks = create_block_sparse_matrix(Float32, BSpline(Linear()), CartesianMesh(1.0, (0,2)); ndofs=(1, 1))
        @test_throws ArgumentError device(blocks)
        @test_throws ArgumentError device(blocks[1,1])
    end
end

@testset "Empty Metal particle transfers" begin
    mesh = CartesianMesh(Float32, 1f0, (0f0, 4f0))
    Row = @NamedTuple{x::Vec{1,Float32}, m::Float32, v::Float32}
    grid = gpu(generate_grid(Row, mesh))
    particles = gpu(generate_particles(Row, mesh; alg=GridSampling())[1:0])
    weights = gpu(generate_basis_weights(Float32, BSpline(Linear()), mesh, 0))
    @test update!(weights, particles, grid.x) === weights

    fill!(grid.m, 7f0)
    @P2G grid=>i particles=>p weights=>ip begin
        m[i] = @∑ w[ip] * m[p]
        v[i] = m[i] + 1f0
    end
    @test all(iszero, cpu(grid.m))
    @test all(isone, cpu(grid.v))

    fill!(grid.m, 7f0)
    @P2G grid=>i particles=>p weights=>ip begin
        m[i] += @∑ w[ip] * m[p]
    end
    @test all(==(7f0), cpu(grid.m))
    @G2P grid=>i particles=>p weights=>ip begin
        v[p] = @∑ w[ip] * v[i]
    end
    @test isempty(particles.v)
end
