# Usage: julia model_jump.jl A|B R C runs   (needs JuMP; prints one time in seconds per run)
using JuMP
function build(kind, R, C)
    rowcap = fill(8.0, R); colcap = fill(6.0, C); ramp = fill(4.0, R - 1, C)
    m = Model()
    @variable(m, 0 <= x[1:R, 1:C] <= 10)
    @objective(m, Max, sum(x))
    @constraint(m, [i in 1:R], sum(x[i, j] for j in 1:C) <= rowcap[i])
    @constraint(m, [j in 1:C], sum(x[i, j] for i in 1:R) <= colcap[j])
    kind == "B" && @constraint(m, [i in 1:R-1, j in 1:C], x[i, j] - x[i+1, j] <= ramp[i, j])
    return m
end
kind, R, C, n = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), parse(Int, ARGS[4])
build(kind, 10, 10)                       # warm-up: JIT compilation
for _ in 1:n
    GC.gc()
    println(@elapsed build(kind, R, C))
end
