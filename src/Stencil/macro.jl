# Only arrays need an adapter. Scalar indexing and non-array collections keep
# their normal behavior through Base's view/getindex selection.
common_source(x) = x
common_source(A::AbstractArray) = common(A)

function common_refs(ex)
    ex isa Expr || return ex
    ex.head in (:quote, :inert, :$) && return ex
    if ex.head === :ref
        # A function value, as used by @views itself, keeps this helper scalar
        # under @. while allowing nested array expressions to be transformed.
        array = Expr(:call, common_source, common_refs(ex.args[1]))
        indices = map(ex.args[2:end]) do index
            # Index arithmetic is metadata, evaluated normally rather than
            # broadcast. The rest of the equation is delegated to Base.@.
            Expr(:$, index)
        end
        return Expr(:ref, array, indices...)
    end
    Expr(ex.head, map(common_refs, ex.args)...)
end

"""
    @stencil equation
    @stencil begin
        equations...
    end

Apply each equation where all explicitly region-indexed reads and writes are in
bounds. Equations in a block run in order, each over its own valid range. Values
outside that range keep their previous values. Use a region-indexed destination
for region inputs.

`@stencil` applies `@views` and `@.` to each equation. Define scalar variables
outside the block. As with `@.`, use `\$call(...)` to keep a call scalar.

```julia
@stencil flux[F] = -α*(temperature[F+e/2] - temperature[F-e/2])/h
```
"""
macro stencil(ex)
    dotted = Expr(:macrocall, GlobalRef(Base.Broadcast, Symbol("@__dot__")), __source__, common_refs(ex))
    esc(Expr(:macrocall, GlobalRef(Base, Symbol("@views")), __source__, dotted))
end
