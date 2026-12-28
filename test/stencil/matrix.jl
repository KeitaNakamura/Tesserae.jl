using SparseArrays

@testset "Fixed stencil patterns and paired assembly" begin
    for counts in ((1,), (5,), (4, 3), (4, 3, 2))
        mesh = CartesianMesh(1, map(n -> (0, n), counts)...)
        C = Region(Cell(), mesh)
        directions = unitoffsets(Val(length(counts)))
        offsets = (0*first(directions), directions..., map(-, directions)...)
        A = create_sparse_matrix(C, offsets; ndofs=1)
        structure = (copy(A.colptr), copy(rowvals(A)))
        expected = zeros(prod(counts), prod(counts))
        ids = LinearIndices(counts)
        pressure = reshape(sin.(1.0:prod(counts)), counts)
        divergence = zeros(counts)
        for (d, e) in enumerate(directions)
            F = Region(Face(d), mesh)
            I = physical_interior(F)
            L, R = I-e/2, I+e/2
            coefficient = reshape(collect(1.0:prod(size(F))), size(F))
            @stencil_assemble begin
                A[L, L] += coefficient[I]
                A[L, R] -= coefficient[I]
                A[R, L] -= coefficient[I]
                A[R, R] += coefficient[I]
            end
            step = CartesianIndex(ntuple(==(d), length(counts)))
            for K in CartesianIndices(counts)
                K[d] == counts[d] && continue
                i, j = ids[K], ids[K+step]
                w = coefficient[K+step]
                expected[i, i] += w
                expected[i, j] -= w
                expected[j, i] -= w
                expected[j, j] += w
            end
            gradient = zeros(size(F))
            @stencil begin
                gradient[I] = coefficient[I]*(pressure[I+e/2]-pressure[I-e/2])
                divergence[C] -= gradient[C+e/2]-gradient[C-e/2]
            end
        end
        @test Matrix(A) == expected
        @test A*vec(pressure) ≈ vec(divergence) rtol=8eps()
        @test issymmetric(A)
        @test A*ones(prod(counts)) == zeros(prod(counts))
        @test (A.colptr, rowvals(A)) == structure
        fillzero!(A)
        @test all(iszero, nonzeros(A))
        @test (A.colptr, rowvals(A)) == structure
    end
end

@testset "Local matrices are evaluated once per selected point" begin
    cells = Region(Cell(), (4,))
    (e,) = unitoffsets(Val(1))
    matrix = create_sparse_matrix(cells, (e,); ndofs=1)
    J = intersect(cells, cells-e)
    coeffs = 1:3
    @stencil_assemble matrix[J, J+e] = coeffs+1
    @test diag(matrix, 1) == [2, 3, 4]
    g = (i for i in coeffs)
    @stencil_assemble matrix[J, J+e] += g
    @test diag(matrix, 1) == [3, 5, 7]
    r = 1:4
    @stencil_assemble matrix[J, J+e] = r[J]+1
    @test diag(matrix, 1) == [2, 3, 4]
    x = [1.0, 4.0, 9.0, -1.0]
    @test_throws DimensionMismatch @stencil_assemble matrix[J, J+e] = sqrt(x)
    @stencil_assemble matrix[J, J+e] = sqrt(x[J])
    @test diag(matrix, 1) == [1, 2, 3]
    empty = intersect(cells, cells-4e)
    @stencil_assemble matrix[empty, empty+4e] = error("empty selection evaluated")

    D = Region(Cell(), (2,))
    v = OffsetArray([10, 20], 0:1)
    for A in (zeros(4, 2), sparse(ones(4, 2)))
        fillzero!(A)
        @stencil_assemble A[D, D] = $Ref(v)
        @test A == [10 0; 20 0; 0 10; 0 20]
    end

    C = Region(Cell(), (4, 3))
    ex, ey = unitoffsets(Val(2))
    source = reshape(collect(1:prod(size(C))), size(C))
    J = intersect(C, C-ex)
    for (nr, nc) in ((2, 1), (1, 2), (2, 2), (3, 3))
        A = create_sparse_matrix(C, (0ex,); ndofs=(nr, nc))
        calls = zeros(Int, length(source))
        block(x) = (calls[x] += 1; [x+a+10b for a in 1:nr, b in 1:nc])
        @stencil_assemble A[J, J] = block(source[J+ex])
        @test reshape(calls, size(C)) == vcat(zeros(Int, 1, 3), ones(Int, 3, 3))
        ids = LinearIndices(size(C))
        for I in CartesianIndices(size(C))
            expected = I[1] == size(C, 1) ? zeros(nr, nc) :
                [source[I+CartesianIndex(1, 0)]+a+10b for a in 1:nr, b in 1:nc]
            i = ids[I]
            @test A[nr*(i-1)+1:nr*i, nc*(i-1)+1:nc*i] == expected
        end
    end
end

@testset "Assembly with copied inputs" begin
    C = Region(Cell(), (4,))
    reversed = Region(Cell(), (4,), (4:-1:1,))
    diagonal = spdiagm(0 => [1., 2., 3., 4.])
    values = copy(nonzeros(diagonal))
    @stencil_assemble diagonal[reversed, reversed] = values[C]
    @test diag(diagonal) == [4, 3, 2, 1]

    D = Region(Cell(), (2,))
    A = diagm([1, 2, 3, 4])
    blocks = [view(A, 3:4, 3:4), view(A, 1:2, 1:2)]
    saved = copy.(blocks)
    @stencil_assemble A[D, D] = saved[D]
    @test A == Diagonal([3, 4, 1, 2])

    block(x) = Mat{2, 2}((x, 2x, 3x, 4x))
    for op in (identity, +, -)
        A = reshape(collect(1.0:64.0), 8, 8)
        source = A[1:4]
        expected = copy(A)
        initial = reverse(source)
        for i in 1:4
            rows = 2i-1:2i
            value = block(initial[i])
            expected[rows, rows] = op === identity ? value : op(expected[rows, rows], value)
        end
        if op === identity
            @stencil_assemble A[C, C] = block(source[reversed])
        elseif op === (+)
            @stencil_assemble A[C, C] += block(source[reversed])
        else
            @stencil_assemble A[C, C] -= block(source[reversed])
        end
        @test A == expected
    end
end

@testset "Staggered placements, local blocks and sparse views" begin
    C = Region(Cell(), (4, 3))
    ex, ey = unitoffsets(Val(2))
    F = Region(Face(1), (5, 3))
    I = physical_interior(F)
    L, R = I-ex/2, I+ex/2
    A = create_sparse_matrix(Float32, F, (ex,); ndofs=(2, 1))
    v = Vec(2.0f0, -3.0f0)
    @stencil_assemble A[C-ex/2, C+ex/2] = $Ref(v)
    ids = LinearIndices(size(F))
    for K in CartesianIndices(size(C))
        @test A[2ids[K]-1:2ids[K], ids[K+CartesianIndex(1, 0)]] == v
    end
    @test eltype(A) === Float32
    B = create_sparse_matrix(C, (0ex, -ex, ex); ndofs=2)
    block = Mat{2, 2}((1.0, 2.0, 3.0, 4.0))
    @stencil_assemble B[L, R] += $Ref(block)
    @stencil_assemble B[R, L] -= $Ref(block)
    @test B[1:2, 3:4] == block
    @test B[3:4, 1:2] == -block
    entries = fill(block, size(C))
    @stencil_assemble B[C, C] = entries[C]
    @test B[1:2, 1:2] == block
    @test_throws DimensionMismatch @stencil_assemble B[C, C] = 1.0
    incomplete = sparse([1, 2, 3], [1, 1, 2], ones(3), 4, 2)
    D = Region(Cell(), (2,))
    @test_throws ArgumentError @stencil_assemble incomplete[D, D] = $Ref(v)
    @test all(isone, nonzeros(incomplete))
    scalar = create_sparse_matrix(C, (0ex, -ex, ex); ndofs=1)
    selection = view(B, 1:2:size(B, 1), 2:2:size(B, 2))
    @stencil_assemble selection[C, C] = 7
    @stencil_assemble scalar[C, C] = 7
    @test diag(selection) == diag(scalar)

    for wrap in (transpose, adjoint)
        parent_matrix = create_sparse_matrix(ComplexF64, C, (0ex, ex); ndofs=1)
        wrapped = wrap(parent_matrix)
        @stencil_assemble wrapped[R, L] = 2+3im
        @test wrapped[2, 1] == 2+3im
        @test parent_matrix[1, 2] == wrap(2+3im)
        @stencil_assemble wrapped[R, L] += 1+im
        @test count(!iszero, nonzeros(parent_matrix)) == prod(size(I))
        @test wrapped[2, 1] == 3+4im
        saved = copy(parent_matrix)
        @test_throws ArgumentError @stencil_assemble wrapped[L, R] = 1
        @test parent_matrix == saved && nnz(parent_matrix) == nnz(saved)
    end
end

@testset "Matrix views use ranges" begin
    C = Region(Cell(), (4,))
    (e,) = unitoffsets(Val(1))
    J = intersect(C, C-e)
    for A in (zeros(8, 8), sparse(ones(8, 8)))
        fillzero!(A)
        B = view(A, :, 2:2:8)
        @stencil_assemble B[J, J+e] = $Ref(Vec(2.0, 3.0))
        @test diag(A[1:2:8, 2:2:8], 1) == fill(2.0, 3)
        @test diag(A[2:2:8, 2:2:8], 1) == fill(3.0, 3)
        before = copy(A)
        for invalid in (view(A, [1,3,5,7], 1:4), view(A, 1:4, [1,2,2,4]),
                        OffsetArray(view(A, 1:4, 1:4), -1, 0), view(A, 1:4, Base.IdentityUnitRange(2:5)))
            @test_throws ArgumentError @stencil_assemble invalid[C, C] += 1
            @test A == before
        end
    end
    dense = zeros(4, 4)
    @stencil_assemble dense[C, C] += 1.0
    @test dense == I
    @test_throws ArgumentError @stencil_assemble Diagonal(zeros(4))[C, C] = 1

    D = Region(Cell(), (2,))
    blocks = create_block_sparse_matrix(BSpline(Linear()), CartesianMesh(1.0, (0, 1)); ndofs=(1, 1))
    @test_throws ArgumentError @stencil_assemble blocks[D, D] = 7
    @stencil_assemble blocks[2, 1][D, D] = 3
    @test parent(blocks) == [0 0 0 0; 0 0 0 0; 3 0 0 0; 0 3 0 0]
end

@testset "Explicit regions, order and fixed-pattern errors" begin
    C = Region(Cell(), (4, 3))
    ex, ey = unitoffsets(Val(2))
    A = create_sparse_matrix(C, (0ex, ex, -ex); ndofs=1)
    source = reshape(collect(1.0:12.0), size(C))
    @test_throws BoundsError @stencil_assemble A[C, C] = source[C+ex]
    @test_throws BoundsError @stencil_assemble A[C+ex, C] = 1
    @test_throws BoundsError @stencil_assemble A[C, C+ex] += 1
    @test all(iszero, nonzeros(A))
    J = intersect(C, C-ex)
    @stencil_assemble A[J, J] = source[J+ex]
    @test reshape(diag(A), size(C)) == vcat(source[2:end, :], zeros(1, 3))
    reversed = Region(Cell(), (4, 3), (4:-1:1, 1:3))
    @stencil_assemble A[reversed, reversed] += source[C]
    @test reshape(diag(A), size(C)) == vcat(source[2:end, :], zeros(1, 3))+reverse(source; dims=1)
    before = copy(A)
    K = intersect(C, C-ey)
    @test_throws ArgumentError @stencil_assemble A[K, K+ey] += 1
    @test A == before
    @test nnz(A) == nnz(before)
    I = physical_interior(Region(Face(1), (5, 3)))
    @test_throws DimensionMismatch @stencil_assemble A[C, I] = 1
    @test_throws DimensionMismatch @stencil_assemble zeros(5, 5)[C, C] = 1
    @test_throws ArgumentError create_sparse_matrix(C, (ex/2,); ndofs=1)
    @test_throws ArgumentError create_sparse_matrix(C, (0ex,); ndofs=0)
    @test_throws ArgumentError create_sparse_matrix(C, (0ex,); ndofs=(1, 2, 3))
    @test_throws ArgumentError create_sparse_matrix(C+ex, (0ex,); ndofs=1)
    @test_throws DimensionMismatch @stencil_assemble A[C] += 1
    @test_throws ArgumentError @stencil_assemble A[C, C] *= 2
    @test A == before
    empty = intersect(C, C+10ex)
    @stencil_assemble A[empty, empty] += 1
    @test A == before
    other = Region(Cell(), CartesianMesh(1.0, (2, 6), (0, 3)))
    @stencil_assemble A[C, other] = source[other]
    @test diag(A) == vec(source)
    calls = Ref(0)
    target() = (calls[] += 1; A)
    @stencil_assemble target()[C, C] = 3
    @test calls[] == 1
    @test all(==(3), diag(A))
    missing = copy(A)
    missing[end, end] = 0
    dropzeros!(missing)
    before = copy(missing)
    @test_throws ArgumentError @stencil_assemble missing[C, C] += 1
    @test missing == before
    # The row position changes when only the columns are reversed.
    D = Region(Cell(), (3,))
    rev = Region(Cell(), (3,), (3:-1:1,))
    (e,) = unitoffsets(Val(1))
    B = create_sparse_matrix(D, (0e, -2e, 2e); ndofs=1)
    @stencil_assemble B[D, rev] = 1
    @test B == [0 0 1; 0 1 0; 1 0 0]

    diagonal = create_sparse_matrix(C, (0ex, 0ex); ndofs=1)
    @test nnz(diagonal) == prod(size(C))
    @stencil_assemble diagonal[C, C] = source[C]
    saved = reshape(copy(nonzeros(diagonal)), size(C))
    @stencil_assemble diagonal[C, C] = saved[reversed]
    @test reshape(diag(diagonal), size(C)) == reverse(source; dims=1)
end
