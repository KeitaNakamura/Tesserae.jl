"""
    @stencil equation
    @stencil begin
        equations...
    end

Apply `@views @.` to the equations in order. Each region must fit its array.

As with `@.`, use `\$call(...)` to keep a call scalar.

```julia
I = physical_interior(F)
@stencil flux[I] = -α*(temperature[I+e/2] - temperature[I-e/2])/h
```
"""
macro stencil(ex)
    esc(:(@views @. $ex))
end
