# Algorithm A2.2. Callers own their workspaces and endpoint convention.
@inline function bspline_span_values!(values, left, right, knots, span, p, ξ)
    @boundscheck checkbounds(knots, (span-p+1):(span+p))
    values[1] = one(eltype(values))
    for j in 1:p
        bspline_span_step!(values, left, right, knots, span, j, ξ)
    end
    values
end

@inline function bspline_span_step!(values, left, right, knots, span, j, ξ)
    @inbounds begin
        left[j] = ξ - knots[span+1-j]
        right[j] = knots[span+j] - ξ
        saved = zero(eltype(values))
        for r in 1:j
            denominator = right[r] + left[j-r+1]
            term = iszero(denominator) ? zero(saved) : values[r] / denominator
            values[r] = saved + right[r] * term
            saved = left[j-r+1] * term
        end
        values[j+1] = saved
    end
    values
end

function greville_abscissae(knots::AbstractVector, p::Int)
    map(1:(length(knots)-p-1)) do i
        sum(j -> knots[i+j], 1:p) / p
    end
end
