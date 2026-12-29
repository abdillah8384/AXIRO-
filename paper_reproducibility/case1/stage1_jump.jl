# Stage 1 of Case 1 in JuMP. Writes the MILP to an MPS file, which HiGHS then solves.
# Usage: julia stage1_jump.jl out.mps
using JuMP
src = read(joinpath(@__DIR__, "..", "..", "examples_scuc_gas", "scuc_gas_jump.jl"), String)
src = replace(src, r"^using .*$"m => "", r"@constraint\(model, CG2.*"s => "", r"Model\(.*\)" => "Model()", r"^set_optimizer.*$"m => "", r"^set_attribute.*$"m => "", r"^set_time_limit.*$"m => "")
file = tempname() * ".jl"; write(file, "function build_model()\n" * replace(src, r"^const "m => "") * "\nreturn model\nend\n")
try include(file) catch e; println(stderr, first(sprint(showerror, e), 600)); exit(1) end
Base.invokelatest(build_model)
t = @elapsed m = Base.invokelatest(build_model)
println("JuMP build ", round(t, digits=4), " s")
write_to_file(m, ARGS[1])
