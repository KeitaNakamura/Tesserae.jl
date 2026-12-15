"""
    insert_knot(net::ControlNet, ξ; direction, ntimes=1) -> ControlNet

Insert `ξ` one or more times in a parametric direction without changing the
represented geometry.
"""
function insert_knot(net::ControlNet{dim, pdim, T}, ξ::T; direction::Int, ntimes::Int=1) where {dim, pdim, T}
    ntimes ≥ 0 || throw(ArgumentError("number of knot insertions must be non-negative"))
    insert_knot(net, fill(ξ, ntimes); direction)
end

"""
    insert_knot(net::ControlNet, knots::AbstractVector; direction) -> ControlNet

Insert each knot in `knots` in a parametric direction without changing the
represented geometry. Repeated entries request repeated insertions.
"""
function insert_knot(net::ControlNet{dim, pdim, T}, knots::AbstractVector{T}; direction::Int) where {dim, pdim, T}
    check_parametric_direction(direction, pdim)

    insert_control_net_knots(net, knots, direction)
end

function refineto(net::ControlNet{dim, pdim, T}, axis_new::BSplineAxis{T}; direction::Int) where {dim, pdim, T}
    check_parametric_direction(direction, pdim)
    axis_old = net.axes[direction]
    axis_old.degree == axis_new.degree || throw(ArgumentError("knot insertion requires matching degrees"))

    old_knots, new_knots = axis_old.knot_vector, axis_new.knot_vector
    issorted(new_knots) || throw(ArgumentError("new knot vector must be sorted"))

    # Match the old knots in order, keeping only the additional copies.
    knots = T[]
    i = 1
    for ξ in new_knots
        if i ≤ length(old_knots) && old_knots[i] == ξ
            i += 1
        else
            push!(knots, ξ)
        end
    end
    i > length(old_knots) || throw(ArgumentError("new knot vector must contain the old knot vector"))

    insert_control_net_knots(net, knots, direction, axis_new)
end

function insert_control_net_knots(net, knots, direction, target_axis=nothing)
    axis = net.axes[direction]
    if isempty(knots)
        axes = Base.setindex(net.axes, something(target_axis, axis), direction)
        return ControlNet(axes, copy(net.points), copy(net.weights))
    end

    points = homogeneous_points(net)
    for ξ in knots
        new_axis, span, multiplicity = insert_axis_knot(axis, ξ)
        points = insert_knot_values(points, axis, ξ, direction, span, multiplicity)
        axis = new_axis
    end
    rational_control_net(Base.setindex(net.axes, something(target_axis, axis), direction), points)
end

function insertion_coefficients(left, ξ, right)
    α = (ξ - left) / (right - left)
    α, 1 - α
end

function insertion_coefficients(left::AbstractFloat, ξ::AbstractFloat, right::AbstractFloat)
    width = right - left
    left_gap = ξ - left
    right_gap = right - ξ
    # Form the smaller coefficient directly to avoid cancellation near a knot.
    if isfinite(width) && right_gap < left_gap
        β = right_gap / width
        return 1 - β, β
    end
    α = left_gap / width
    α, 1 - α
end

function insert_knot_values(values::Array{S, N}, axis::BSplineAxis{T}, ξ::T, direction::Int, span::Int, multiplicity::Int) where {S, N, T}
    knot_vector = axis.knot_vector
    p = axis.degree

    map_fibers(values, direction, size(values, direction) + 1) do columns_new, columns_old
        for col in axes(columns_old, 2)
            for row in 1:(span-p)
                columns_new[row, col] = columns_old[row, col]
            end
            for row in (span-multiplicity+1):size(columns_new, 1)
                columns_new[row, col] = columns_old[row-1, col]
            end
            for row in (span-p+1):(span-multiplicity)
                left, right = knot_vector[row], knot_vector[row+p]
                previous, current = columns_old[row-1, col], columns_old[row, col]
                α, β = insertion_coefficients(left, ξ, right)
                point = α * current + β * previous
                if iszero(point[end])
                    # Preserve the forward formula when signed weights round to zero.
                    α = (ξ - left) / (right - left)
                    point = α * current + (1 - α) * previous
                end
                columns_new[row, col] = point
            end
        end
    end
end

"""
    insert_knot(axis::BSplineAxis, ξ) -> BSplineAxis

Return a B-spline axis with `ξ` inserted once into the knot vector.
"""
insert_knot(axis::BSplineAxis{T}, ξ::T) where {T} = first(insert_axis_knot(axis, ξ))

function insert_axis_knot(axis::BSplineAxis{T}, ξ::T) where {T}
    check_insertable_knot(axis, ξ)
    knots = axis.knot_vector
    multiplicity = count(==(ξ), knots)
    multiplicity < axis.degree || throw(ArgumentError("knot multiplicity cannot exceed the degree"))

    span = searchsortedlast(knots, ξ; lt=knot_isless)
    if ξ == knots[span] && isless(ξ, knots[span])
        # Keep the stored vector sorted when inserting -0.0 after +0.0.
        ξ = knots[span]
    end
    new_knots = insert!(copy(knots), span + 1, ξ)
    BSplineAxis(axis.degree, new_knots), span, multiplicity
end

"""
    insert_knot(axis::BSplineAxis, knots::AbstractVector) -> BSplineAxis

Return a B-spline axis with each knot in `knots` inserted in order.
"""
function insert_knot(axis::BSplineAxis{T}, knots::AbstractVector{T}) where {T}
    result = axis
    for ξ in knots
        result = insert_knot(result, ξ)
    end
    result
end

function check_insertable_knot(axis::BSplineAxis, ξ::Real)
    knot_vector = axis.knot_vector
    p = axis.degree
    knot_vector[p+1] < ξ < knot_vector[end-p] ||
        throw(ArgumentError("inserted knot must be strictly inside the parametric domain"))
    nothing
end

"""
    refine(net::ControlNet, ninsertions::Tuple{Vararg{Integer}}) -> ControlNet

Uniformly refine each parametric direction. Each entry gives the number of
knots inserted into every nonzero span in that direction.
"""
function refine(net::ControlNet{dim, pdim}, ninsertions::NTuple{pdim, <: Integer}) where {dim, pdim}
    result = net
    for direction in 1:pdim
        n = ninsertions[direction]
        axis = result.axes[direction]
        isnan(last(axis.knot_vector)) && throw(ArgumentError("knot vector must not contain NaN"))
        n == 0 && continue
        knots = uniform_refinement_knots(axis, n)
        isempty(knots) && continue
        result = insert_knot(result, knots; direction)
    end
    result
end

"""
    refine(net::ControlNet, n::Integer; direction::Int) -> ControlNet

Uniformly refine one parametric direction by inserting `n` knots into every nonzero span.
"""
function refine(net::ControlNet{dim, pdim}, n::Integer; direction::Int) where {dim, pdim}
    check_parametric_direction(direction, pdim)
    refine(net, ntuple(d -> d == direction ? n : 0, Val(pdim)))
end

"""
    refine(axis::BSplineAxis, n::Integer) -> BSplineAxis

Uniformly refine each nonzero knot span of `axis`.
"""
function refine(axis::BSplineAxis, n::Integer)
    n == 0 && return axis
    insert_knot(axis, uniform_refinement_knots(axis, n))
end

function uniform_refinement_knots(axis::BSplineAxis{T}, n::Integer) where {T}
    n ≥ 0 || throw(ArgumentError("number of knot insertions per span must be non-negative"))
    p = axis.degree
    knot_vector = axis.knot_vector
    knots = T[]

    # Positive knot spans become elements. Insert the internal subdivision
    # points of each such span, leaving repeated knots and boundaries intact.
    for span in (p+1):(length(knot_vector)-p-1)
        left = knot_vector[span]
        right = knot_vector[span+1]
        left < right || continue

        for i in 1:n
            push!(knots, left + (right - left) * T(i) / T(n + 1))
        end
    end

    knots
end

"""
    split(net::ControlNet, direction::Int, ξ) -> Tuple{ControlNet, ControlNet}

Split a control net at an interior parametric coordinate. The knot is inserted
until its multiplicity reaches the degree, then the cut becomes an open end of
both returned nets.
"""
function Base.split(net::ControlNet{dim, pdim, T}, direction::Int, ξ::T) where {dim, pdim, T}
    check_parametric_direction(direction, pdim)

    axis = net.axes[direction]
    ninsertions = axis.degree == 0 ? 0 : axis.degree - count(==(ξ), axis.knot_vector)
    refined = ninsertions == 0 ? net : insert_knot(net, ξ; direction, ntimes=ninsertions)
    axis_l, axis_r = split(refined.axes[direction], ξ)
    point_axis = axes(refined.points, direction)
    range_l = first(point_axis):(first(point_axis) + nbasis(axis_l) - 1)
    range_r = (last(point_axis) - nbasis(axis_r) + 1):last(point_axis)

    tuple(
        control_net_slice(refined, Base.setindex(refined.axes, axis_l, direction), direction, range_l),
        control_net_slice(refined, Base.setindex(refined.axes, axis_r, direction), direction, range_r),
    )
end

"""
    split(axis::BSplineAxis, ξ) -> Tuple{BSplineAxis, BSplineAxis}

Split a B-spline axis at an interior knot. A degree-zero axis can also be split
inside a span.
"""
function Base.split(axis::BSplineAxis{T}, ξ::T) where {T}
    check_insertable_knot(axis, ξ)
    knot_vector = axis.knot_vector
    first_cut = searchsortedfirst(knot_vector, ξ; lt=knot_isless)
    last_cut = searchsortedlast(knot_vector, ξ; lt=knot_isless)

    if axis.degree == 0
        knot_vector_l = vcat(knot_vector[begin:first_cut-1], ξ)
        knot_vector_r = vcat(ξ, knot_vector[last_cut+1:end])
    else
        knot_vector_l = vcat(knot_vector[begin:last_cut], knot_vector[last_cut])
        knot_vector_r = vcat(knot_vector[first_cut], knot_vector[first_cut:end])
    end
    BSplineAxis(axis.degree, knot_vector_l), BSplineAxis(axis.degree, knot_vector_r)
end
