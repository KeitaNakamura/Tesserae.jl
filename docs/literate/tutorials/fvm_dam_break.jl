# # Finite-volume free-surface flow
#
# The VTK output is written to `output/fvm_dam_break`.
#
# A water column, initially at rest in the lower left corner of a 3.22 m by 5 m
# tank, is released under gravity. The column is 1.2 m wide and 0.6 m high.
# The walls are impermeable and free-slip. We solve the liquid equations
#
# ```math
# \begin{aligned}
# \nabla\cdot\boldsymbol u &= 0, \\
# \partial_t\boldsymbol u+(\boldsymbol u\cdot\nabla)\boldsymbol u
# &= -\nabla\pi+\rho^{-1}\nabla\cdot\boldsymbol\tau+\boldsymbol g, \\
# \boldsymbol\tau &= \mu(\nabla\boldsymbol u+\nabla\boldsymbol u^\mathsf T).
# \end{aligned}
# ```
#
# On the MAC grid, each face stores its normal velocity component
# (`vx` on vertical faces and `vy` on horizontal faces). Cell centers store the water volume
# fraction `α` and the kinematic pressure ``\pi=p/\rho`` (`cells.p`).
#
# In each Weymouth–Yue sweep[^1], `VOF.flux!` uses a piecewise linear interface
# (PLIC) in partly filled upstream cells to find how much water crosses each face.
# After both sweeps, cells more than half full are marked wet for the pressure
# solve. Advection, viscosity and gravity give a provisional velocity. The pressure
# gradient corrects it to enforce zero divergence in wet cells, with atmospheric
# pressure set to zero at the neighboring air-cell centers[^2].
#
# [^1]: [Weymouth and Yue (2010), conservative VOF transport](https://doi.org/10.1016/j.jcp.2009.12.018).
# [^2]: [Bridson and Müller-Fischer (2007), pressure at air cell centers, §4.1](https://www.cs.ubc.ca/~rbridson/fluidsimulation/fluids_notes.pdf#page=39).

using Tesserae
using Tesserae: LazyRows, VOF
using Tesserae.Stencil
using LinearAlgebra

function main()

    ## Simulation parameters
    h = 0.02
    t_stop = 7.0
    width, height = 3.22, 5.0
    water_width, water_height = 1.2, 0.6
    gravity = Vec(0.0, -9.81)
    maximum_step, cfl = 0.002, 0.25
    if @isdefined(RUN_TESTS) && RUN_TESTS                                   #src
        h = water_width/(11.5+5e-9) # Exercise a cell just above half full. #src
        width, height, t_stop = 32h, 50h, 0.04                              #src
    end                                                                     #src

    ## Material constants
    ρ = 1000.0
    μ = 1.01e-3

    ## Cell and face properties
    CellProp = @NamedTuple begin
        x    :: Vec{2, Float64}
        α    :: Float64
        wet  :: Bool
        p    :: Float64
        div  :: Float64
        flux :: Float64
        τn   :: Float64
    end
    FaceProp = @NamedTuple begin
        x     :: Vec{2, Float64}
        v     :: Float64
        δv    :: Float64 # Advective acceleration
        Fw    :: Float64 # Signed water volume crossing the face in one sweep, divided by cell volume
        layer :: Int
    end

    ## Background grid and initial water fraction
    mesh = CartesianMesh(h, (0, width), (0, height))
    ## At walls, the PLIC normal uses one layer of cells and MC reconstruction uses two layers of face velocities.
    cells = generate_grid(Cell(), CellProp, mesh; halo=1)
    faces = [generate_grid(Face(d), FaceProp, mesh; halo=2) for d in 1:2]
    vertices = generate_grid(Vertex(), @NamedTuple{x::Vec{2, Float64}, τ::Float64, flux::Float64}, mesh)
    C = Region(cells)
    V = Region(vertices)

    ## Multiply the horizontal and vertical lengths covered by water, in units of h.
    filled_fraction(extent, x) = clamp((extent-x)/h + 0.5, 0, 1)
    water_fraction(x) = filled_fraction(water_width, x[1]) * filled_fraction(water_height, x[2])
    @stencil cells.α[C] = water_fraction(cells.x[C])

    ## Assemble the negative Laplacian once. L and R are the cell centers half a step from each face.
    ex, ey = e = unitoffsets(C)
    A = create_sparse_matrix(C, (0ex, -ex, ex, -ey, ey); ndofs=1)
    for (d, face) in enumerate(faces)
        I = interior(Region(face))
        L, R = I-e[d]/2, I+e[d]/2
        @stencil_assemble begin
            A[L,L] += 1
            A[L,R] -= 1
            A[R,L] -= 1
            A[R,R] += 1
        end
    end
    A ./= h^2
    vx, vy = faces[1].v, faces[2].v

    ## Output files
    outdir = mkpath(joinpath("output", "fvm_dam_break"))
    pvdfile = joinpath(outdir, "paraview")
    closepvd(openpvd(pvdfile))

    ## Time stepping and output times
    acceleration = sum(abs, gravity)/h
    viscous_step = ρ*h^2/(8μ)
    time, step = 0.0, 0
    fps = 30
    savepoints = collect(LinRange(time, t_stop, round(Int, t_stop*fps)+1))

    while time < t_stop
        ## Time step from advection, gravity and explicit viscosity.
        rate = sum(maximum(abs, view(face.v, Region(face)))/h for face in faces)
        dt = min(maximum_step, viscous_step, 2cfl/(rate+sqrt(rate^2+4acceleration*cfl)), t_stop-time)

        ## Compute advection of each velocity component i in both directions d.
        @stencil cells.div[C] = (vx[C+ex/2]-vx[C-ex/2]+vy[C+ey/2]-vy[C-ey/2])/h
        for (i, face) in enumerate(faces)
            I, ei = interior(Region(face)), e[i]
            fillzero!(face.δv)
            for d in eachindex(faces)
                vd, ed = faces[d].v, e[d]
                ## Use cell centers for transport along i and vertices for transport across i.
                Q, flux = i == d ? (C, cells.flux) : (V, vertices.flux)
                @stencil begin
                    flux[Q] = mc_flux((vd[Q-ei/2]+vd[Q+ei/2])/2, face.v[Q-3ed/2], face.v[Q-ed/2], face.v[Q+ed/2], face.v[Q+3ed/2])
                    face.δv[I] += (flux[I-ed/2]-flux[I+ed/2])/h
                end
            end
            ## Convert flux divergence to advective acceleration by adding vᵢ div(v) at the face.
            @stencil face.δv[I] += face.v[I]*(cells.div[I-ei/2]+cells.div[I+ei/2])/2
        end
        ## Shear stress before updating either face velocity.
        @stencil vertices.τ[V] = μ*((vx[V+ey/2]-vx[V-ey/2])/h+(vy[V+ex/2]-vy[V-ex/2])/h)

        ## Both sweeps use the starting wet mask for the directional velocity-divergence term.
        @stencil cells.wet[C] = cells.α[C] > 0.5
        for sweep in 0:1
            d = mod(step+sweep, 2)+1 # Alternate x-first and y-first steps.
            face, ed = faces[d], e[d]
            F = Region(face)
            I = interior(F)
            reflect_halos!(cells.α, cells, mesh)
            VOF.flux!(face.Fw, I, face.v, cells.α, dt)
            fillzero!(view(face.Fw, boundaries(F, d)))
            @stencil cells.α[C] += face.Fw[C-ed/2]-face.Fw[C+ed/2]+cells.wet[C]*(face.v[C+ed/2]-face.v[C-ed/2])*(dt/h)
        end

        ## Update the wet mask, then predict the velocity on faces touching water.
        @stencil cells.wet[C] = cells.α[C] > 0.5
        for (i, face) in enumerate(faces)
            F = Region(face)
            I = interior(F)
            ei, et = e[i], e[3-i]
            @stencil cells.τn[C] = 2μ*(face.v[C+ei/2]-face.v[C-ei/2])/h
            fill!(face.layer, -1)
            @stencil begin
                face.layer[I] = ifelse(cells.wet[I-ei/2] | cells.wet[I+ei/2], 0, -1)
                face.v[F] = ifelse(face.layer[F] == 0, face.v[F]+dt*(face.δv[F]+gravity[i]+
                    ((cells.τn[F+ei/2]-cells.τn[F-ei/2])/h+(vertices.τ[F+et/2]-vertices.τ[F-et/2])/h)/ρ), 0)
            end
        end

        ## Extract the wet rows and columns. The remaining cells keep zero pressure.
        @stencil cells.div[C] = (vx[C+ex/2]-vx[C-ex/2]+vy[C+ey/2]-vy[C-ey/2])/h
        free = DofMap(reshape(view(cells.wet, C), 1, size(C)...))
        rhs = -Array(free(view(cells.div, C)))/dt
        fillzero!(cells.p)
        free(view(cells.p, C)) .= cholesky(Symmetric(extract(A, free))) \ rhs
        for (d, face) in enumerate(faces)
            I, ed = interior(Region(face)), e[d]
            @stencil face.v[I] -= dt*(cells.p[I+ed/2]-cells.p[I-ed/2])/h
            extend_velocity!(face, mesh, d)
        end

        time += dt
        step += 1

        ## Write results
        if time ≥ first(savepoints)
            popfirst!(savepoints)
            openpvd(pvdfile; append=true) do pvd
                openvtk(string(pvdfile, step), mesh) do vtk
                    vtk["Water fraction"] = cells.α[C]
                    vtk["Pressure (Pa)"] = ρ*cells.p[C]
                    pvd[time] = vtk
                end
            end
        end
    end
    cells, faces #src
end

@inline minmod(a, b) = min(max(a, 0), max(b, 0)) + max(min(a, 0), min(b, 0))

## Multiply the normal transport speed by the face value reconstructed with the monotonized central (MC) limiter.
@inline function mc_flux(speed, far_left, left, right, far_right)
    far, up, down = speed > 0 ? (far_left, left, right) : (far_right, right, left)
    a, b = up-far, down-up
    slope = minmod((a+b)/2, minmod(2a, 2b))
    speed*(up+slope/2)
end

## Mirror values across each wall, reversing the sign of the normal velocity.
function reflect_halos!(field, grid, mesh, component=0)
    for axis in 1:ndims(field), wall in boundaries(mesh, axis)
        H = halos(grid, wall)
        R = reflect(H, wall)
        σ = axis == component ? -1 : 1
        @stencil field[H] = σ*field[R]
    end
end

## Start at faces adjacent to wet cells (layer 0). Average the preceding layer
## into each new layer to supply velocities for advection near the surface.
function extend_velocity!(face, mesh, d)
    F = Region(face)
    ex, ey = unitoffsets(F)
    center = LazyRows(view(face, F))
    neighbors = map(R -> view(face, R), (F-ex, F+ex, F-ey, F+ey))
    @inbounds for k in 1:2
        isvalid = n -> n.layer == k-1
        for (here, adjacent...) in zip(center, neighbors...)
            here.layer == -1 || continue
            nvalid = count(isvalid, adjacent)
            nvalid == 0 && continue
            here.v = sum(n.v for n in adjacent if isvalid(n)) / nvalid
            here.layer = k
        end
        fillzero!(view(face.v, boundaries(F, d)))
    end
    reflect_halos!(face.v, face, mesh, d)
end

using Test                                                              #src
if @isdefined(RUN_TESTS) && RUN_TESTS                                   #src
    cells, faces = main()                                               #src
    C = Region(cells)                                                   #src
    α = cells.α[C]                                                      #src
    @test sum(α)*spacing(cells.x)^2 ≈ 0.72 rtol=64eps(Float64)          #src
    @test minimum(α) ≥ -64eps(Float64) && maximum(α) ≤ 1+64eps(Float64) #src
    @test cells.wet[C] == (α .> 0.5)                                    #src
    x = [cells.x[i, 1][1] for i in axes(α, 1)]                          #src
    initial = clamp.((1.2 .- x)./spacing(cells.x) .+ 0.5, 0, 1)         #src
    shift = sum(x .* α)/sum(α) - sum(x .* initial)/sum(initial)         #src
    @test shift > 0.001 # The water centroid moves right by over 1 mm.  #src
end                                                                     #src
