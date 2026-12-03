function collect_supportnodes(supports)
    nodes = Int[]
    sizehint!(nodes, sum(length, supports; init=0))
    for indices in supports
        append!(nodes, indices)
    end
    unique!(sort!(nodes))
end
