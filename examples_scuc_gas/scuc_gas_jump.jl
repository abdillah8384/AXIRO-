#=
Integrated Electricity-Gas SCUC (IEEE 24-Bus RTS + 20-Node Belgian Gas Grid)
Translated from GAMS MINLP to JuMP (Julia — https://jump.dev/JuMP.jl/stable/)

Install packages:
  using Pkg; Pkg.add(["JuMP", "SCIP"])   # or Juniper + Ipopt + HiGHS / Gurobi
=#

using JuMP
using SCIP

const Sbase = 100.0
const VOLL  = 10_000.0

buses = 1:24
slack_bus = 13
gens = ["g$i" for i in 1:12]
gen_N = Set(["g3", "g4", "g6", "g12"])
T = 1:24
K = 1:20

GD = Dict(
    "g1"  => (Pmax=400.0, Pmin=100.0,  b=5.47,  CostsD=0.0,    costst=0.0,    RU=47.0, RD=47.0, SU=105.0, SD=108.0, UT=1,  DT=1,  uini=1, U0=5,  S0=0),
    "g2"  => (Pmax=400.0, Pmin=100.0,  b=5.47,  CostsD=0.0,    costst=0.0,    RU=47.0, RD=47.0, SU=106.0, SD=112.0, UT=1,  DT=1,  uini=1, U0=6,  S0=0),
    "g3"  => (Pmax=152.0, Pmin=30.4,   b=13.32, CostsD=1430.4, costst=1430.4, RU=14.0, RD=14.0, SU=43.0,  SD=45.0,  UT=8,  DT=4,  uini=1, U0=2,  S0=0),
    "g4"  => (Pmax=152.0, Pmin=30.4,   b=13.32, CostsD=1430.4, costst=1430.4, RU=14.0, RD=14.0, SU=44.0,  SD=57.0,  UT=8,  DT=4,  uini=1, U0=2,  S0=0),
    "g5"  => (Pmax=155.0, Pmin=54.25,  b=16.0,  CostsD=0.0,    costst=0.0,    RU=21.0, RD=21.0, SU=65.0,  SD=77.0,  UT=8,  DT=8,  uini=0, U0=0,  S0=2),
    "g6"  => (Pmax=155.0, Pmin=54.25,  b=10.52, CostsD=312.0,  costst=312.0,  RU=21.0, RD=21.0, SU=66.0,  SD=73.0,  UT=8,  DT=8,  uini=1, U0=10, S0=0),
    "g7"  => (Pmax=310.0, Pmin=108.5,  b=10.52, CostsD=624.0,  costst=624.0,  RU=21.0, RD=21.0, SU=112.0, SD=125.0, UT=8,  DT=8,  uini=1, U0=10, S0=0),
    "g8"  => (Pmax=350.0, Pmin=140.0,  b=10.89, CostsD=2298.0, costst=2298.0, RU=28.0, RD=28.0, SU=154.0, SD=162.0, UT=8,  DT=8,  uini=1, U0=5,  S0=0),
    "g9"  => (Pmax=350.0, Pmin=75.0,   b=20.7,  CostsD=1725.0, costst=1725.0, RU=49.0, RD=49.0, SU=77.0,  SD=80.0,  UT=8,  DT=8,  uini=0, U0=0,  S0=2),
    "g10" => (Pmax=591.0, Pmin=206.85, b=20.93, CostsD=3056.7, costst=3056.7, RU=21.0, RD=21.0, SU=213.0, SD=228.0, UT=12, DT=10, uini=0, U0=0,  S0=8),
    "g11" => (Pmax=60.0,  Pmin=12.0,   b=26.11, CostsD=437.0,  costst=437.0,  RU=7.0,  RD=7.0,  SU=19.0,  SD=31.0,  UT=4,  DT=2,  uini=0, U0=0,  S0=1),
    "g12" => (Pmax=300.0, Pmin=0.0,    b=0.0,   CostsD=0.0,    costst=0.0,    RU=35.0, RD=35.0, SU=315.0, SD=326.0, UT=0,  DT=0,  uini=1, U0=2,  S0=0),
)
DP = Dict(g => (GD[g].Pmax - GD[g].Pmin) / length(K) for g in gens)
Lj = Dict(g => min(24, (GD[g].UT - GD[g].U0) * GD[g].uini) for g in gens)
Fj = Dict(g => min(24, (GD[g].DT - GD[g].S0) * (1 - GD[g].uini)) for g in gens)

GB = Set([(18,"g1"), (21,"g2"), (1,"g3"), (2,"g4"), (15,"g5"), (16,"g6"),
          (23,"g7"), (23,"g8"), (7,"g9"), (13,"g10"), (15,"g11"), (22,"g12")])

Pd = [108.0, 97.0, 180.0, 74.0, 71.0, 136.0, 125.0, 171.0, 175.0, 195.0, 0.0, 0.0,
      265.0, 194.0, 317.0, 100.0, 0.0, 333.0, 181.0, 128.0, 0.0, 0.0, 0.0, 0.0]

WD = [0.684511335492475, 0.644122690036197, 0.61306915602972,  0.599733282530006,
      0.588874071251667, 0.5980186702229,   0.626786054486569, 0.651743189178891,
      0.706039245570585, 0.787007048961707, 0.839016955610593, 0.852733854067441,
      0.870642027052772, 0.834254143646409, 0.816536483139646, 0.819394170318156,
      0.874071251666984, 1.0,               0.983615926843208, 0.936368832158506,
      0.887597637645266, 0.809297008954087, 0.74585635359116,  0.733473042484283]

WDg = [0.86, 0.88, 0.87, 0.82, 0.79, 0.77, 0.74, 0.71,
       0.70, 0.69, 0.67, 0.67, 0.68, 0.69, 0.70, 0.70,
       0.73, 0.76, 0.80, 0.84, 0.90, 0.93, 0.97, 1.00]

raw_branches = [
    (1,2,0.0139,175.0),   (1,3,0.2112,175.0),   (1,5,0.0845,175.0),   (2,4,0.1267,175.0),
    (2,6,0.192,175.0),    (3,9,0.119,175.0),    (3,24,0.0839,400.0),  (4,9,0.1037,175.0),
    (5,10,0.0883,175.0),  (6,10,0.0605,175.0),  (7,8,0.0614,175.0),   (8,9,0.1651,175.0),
    (8,10,0.1651,175.0),  (9,11,0.0839,400.0),  (9,12,0.0839,400.0),  (10,11,0.0839,400.0),
    (10,12,0.0839,400.0), (11,13,0.0476,500.0), (11,14,0.0418,500.0), (12,13,0.0476,500.0),
    (12,23,0.0966,500.0), (13,23,0.0865,500.0), (14,16,0.0389,500.0), (15,16,0.0173,500.0),
    (15,21,0.0245,1000.0),(15,24,0.0519,500.0), (16,17,0.0259,500.0), (16,19,0.0231,500.0),
    (17,18,0.0144,500.0), (17,22,0.1053,500.0), (18,21,0.01295,1000.0),(19,20,0.0198,1000.0),
    (20,23,0.0108,1000.0),(21,22,0.0678,500.0),
]
conex = Dict{Tuple{Int,Int}, Tuple{Float64,Float64}}()
for (i, j, x, lim) in raw_branches
    # Standard thermal limit: 1.0 * limit / Sbase (note: 0.06*limit is infeasible at Bus 23 where g8 Pmin=140 MW > 120 MW)
    conex[(i, j)] = (1.0 / x, 1.0 * lim / Sbase)
    conex[(j, i)] = (1.0 / x, 1.0 * lim / Sbase)
end
conex_keys = collect(keys(conex))

Ndata = Dict(
    "Anderlues"  => (sup=1.2,   Sd=0.0,   plo=0.0,  pup=66.2, c=0.0),
    "Antwerpen"  => (sup=0.0,   Sd=4.03,  plo=1.25, pup=80.0, c=0.0),
    "Arlon"      => (sup=0.0,   Sd=0.22,  plo=0.0,  pup=66.2, c=0.0),
    "Berneau"    => (sup=0.0,   Sd=0.0,   plo=0.0,  pup=66.2, c=0.0),
    "Blaregnies" => (sup=0.0,   Sd=15.62, plo=2.08, pup=66.2, c=0.0),
    "Brugge"     => (sup=0.0,   Sd=3.92,  plo=1.25, pup=80.0, c=0.0),
    "Dudzele"    => (sup=8.4,   Sd=0.0,   plo=0.0,  pup=77.0, c=2.28),
    "Gent"       => (sup=0.0,   Sd=5.26,  plo=1.25, pup=80.0, c=0.0),
    "Liege"      => (sup=0.0,   Sd=6.39,  plo=1.25, pup=66.2, c=0.0),
    "Loenhout"   => (sup=4.8,   Sd=0.0,   plo=0.0,  pup=77.0, c=2.28),
    "Mons"       => (sup=0.0,   Sd=6.85,  plo=0.0,  pup=66.2, c=0.0),
    "Namur"      => (sup=0.0,   Sd=2.12,  plo=0.0,  pup=66.2, c=0.0),
    "Petange"    => (sup=0.0,   Sd=1.92,  plo=1.04, pup=66.2, c=0.0),
    "Peronnes"   => (sup=0.96,  Sd=1.92,  plo=1.04, pup=66.2, c=1.68),
    "Sinsin"     => (sup=0.0,   Sd=0.0,   plo=0.0,  pup=63.0, c=0.0),
    "Voeren"     => (sup=22.01, Sd=0.0,   plo=2.08, pup=66.2, c=1.68),
    "Wanze"      => (sup=0.0,   Sd=0.0,   plo=0.0,  pup=66.2, c=0.0),
    "Warnand"    => (sup=0.0,   Sd=0.0,   plo=0.0,  pup=66.2, c=0.0),
    "Zeebrugge"  => (sup=11.59, Sd=0.0,   plo=0.0,  pup=77.0, c=2.28),
    "Zomergem"   => (sup=0.0,   Sd=0.0,   plo=0.0,  pup=80.0, c=0.0),
)
gnodes = collect(keys(Ndata))
GElink = Set([("Loenhout","g12"), ("Voeren","g6"), ("Sinsin","g3"), ("Petange","g4")])

AData = Dict(
    ("L1","Zeebrugge","Dudzele")   => (act=0, C2mn=9.07027),
    ("L2","Zeebrugge","Dudzele")   => (act=0, C2mn=9.07027),
    ("L3","Dudzele","Brugge")      => (act=0, C2mn=6.04685),
    ("L4","Dudzele","Brugge")      => (act=0, C2mn=6.04685),
    ("L5","Brugge","Zomergem")     => (act=0, C2mn=1.39543),
    ("L6","Loenhout","Antwerpen")  => (act=0, C2mn=0.10025),
    ("L7","Antwerpen","Gent")      => (act=0, C2mn=0.14865),
    ("L8","Gent","Zomergem")       => (act=0, C2mn=0.22689),
    ("L9","Zomergem","Peronnes")   => (act=0, C2mn=0.65965),
    ("L10","Voeren","Berneau")     => (act=1, C2mn=7.25622),
    ("L11","Voeren","Berneau")     => (act=1, C2mn=0.10803),
    ("L12","Berneau","Liege")      => (act=0, C2mn=1.81405),
    ("L13","Berneau","Liege")      => (act=0, C2mn=0.02701),
    ("L14","Liege","Warnand")      => (act=0, C2mn=1.45124),
    ("L15","Liege","Warnand")      => (act=0, C2mn=0.02161),
    ("L16","Warnand","Namur")      => (act=0, C2mn=0.86384),
    ("L17","Namur","Anderlues")    => (act=0, C2mn=0.90703),
    ("L18","Anderlues","Peronnes") => (act=0, C2mn=7.25622),
    ("L19","Peronnes","Mons")      => (act=0, C2mn=3.62811),
    ("L20","Mons","Blaregnies")    => (act=0, C2mn=1.45124),
    ("L21","Warnand","Wanze")      => (act=0, C2mn=0.05144),
    ("L22","Wanze","Sinsin")       => (act=1, C2mn=0.00642),
    ("L23","Sinsin","Arlon")       => (act=0, C2mn=0.00170),
    ("L24","Arlon","Petange")      => (act=0, C2mn=0.02782),
)
Pnm = collect(keys(AData))

# --- Build JuMP Model ---
model = Model(SCIP.Optimizer)

# Power variables
@variable(model, -conex[e][2] <= Pij[e in conex_keys, t in T] <= conex[e][2])
@variable(model, 0 <= Pg[g in gens, t in T] <= GD[g].Pmax / Sbase)
@variable(model, 0 <= pu[g in gens, t in T] <= GD[g].Pmax / Sbase)
@variable(model, 0 <= Pk[g in gens, t in T, k in K] <= DP[g])
@variable(model, -pi/2 <= delta[b in buses, t in T] <= pi/2)
for t in T; fix(delta[slack_bus, t], 0.0; force=true); end
@variable(model, 0 <= lsh[b in buses, t in T] <= WD[t] * Pd[b] / Sbase)
@variable(model, StC[g in gens, t in T] >= 0)
@variable(model, SDC[g in gens, t in T] >= 0)
@variable(model, u[g in gens, t in T], Bin)
@variable(model, y[g in gens, t in T], Bin)
@variable(model, za[g in gens, t in T], Bin)

# Gas variables
@variable(model, 0 <= sg[n in gnodes, t in T] <= Ndata[n].sup)
@variable(model, Ndata[n].plo^2 <= pressure[n in gnodes, t in T] <= Ndata[n].pup^2)
@variable(model,
    (AData[p].act == 1 ? 0.0 : -sqrt(AData[p].C2mn * (Ndata[p[2]].pup^2 - Ndata[p[2]].plo^2)))
    <= f[p in Pnm, t in T] <=
    sqrt(AData[p].C2mn * (Ndata[p[2]].pup^2 - Ndata[p[2]].plo^2))
)

# Objective
@expression(model, EC_t[t in T],
    sum(Pg[g, t] * GD[g].b * Sbase for (b, g) in GB)
  + sum(VOLL * lsh[b, t] * Sbase for b in buses if Pd[b] > 0))
@expression(model, Gc_t[t in T],
    sum(35315.0 * Ndata[n].c * sg[n, t] for n in gnodes if Ndata[n].sup > 0))
@objective(model, Min,
    sum(EC_t[t] + Gc_t[t] for t in T) + sum(StC[g, t] + SDC[g, t] for g in gens, t in T))

# DC Power Flow
@constraint(model, const1[e in conex_keys, t in T],
    Pij[e, t] == conex[e][1] * (delta[e[1], t] - delta[e[2], t]))

@constraint(model, const2[b in buses, t in T],
    (Pd[b] > 0 ? lsh[b, t] : 0.0)
  + sum(Pg[g, t] for g in gens if (b, g) in GB)
  - WD[t] * Pd[b] / Sbase
  == sum(Pij[(b, j), t] for j in buses if haskey(conex, (j, b))))

# Min Up/Down Time (per-event end-of-horizon formulation)
@constraint(model, Uptime1[g in gens; Lj[g] > 0],
    sum(1 - u[g, t] for t in T if t < Lj[g] + 1) == 0)
@constraint(model, Uptime_ev[g in gens, t in T; t > Lj[g] && GD[g].UT > 0],
    sum(u[g, h] for h in t:min(24, t + GD[g].UT - 1)) >= (min(24, t + GD[g].UT - 1) - t + 1) * y[g, t])

@constraint(model, Dntime1[g in gens; Fj[g] > 0],
    sum(u[g, t] for t in T if t < Fj[g] + 1) == 0)
@constraint(model, Dntime_ev[g in gens, t in T; t > Fj[g] && GD[g].DT > 0],
    sum(1 - u[g, h] for h in t:min(24, t + GD[g].DT - 1)) >= (min(24, t + GD[g].DT - 1) - t + 1) * za[g, t])

# Startup/Shutdown, Piecewise Cost, Ramping
@constraint(model, startc[g in gens, t in T], StC[g, t] >= GD[g].costst * y[g, t])
@constraint(model, shtdnc[g in gens, t in T], SDC[g, t] >= GD[g].CostsD * za[g, t])
@constraint(model, genconst1[g in gens, t in T],
    Pg[g, t] == u[g, t] * GD[g].Pmin / Sbase + sum(Pk[g, t, k] for k in K) / Sbase)
@constraint(model, genconst2[g in gens, t in T],
    u[g, t] == (t > 1 ? u[g, t - 1] : GD[g].uini) + y[g, t] - za[g, t])
@constraint(model, genconst3[g in gens, t in T, k in K], Pk[g, t, k] <= u[g, t] * DP[g])

@constraint(model, Ramp1[g in gens, t in T], Pg[g, t] >= GD[g].Pmin * u[g, t] / Sbase)
@constraint(model, Ramp2[g in gens, t in T],
    (t > 1 ? Pg[g, t - 1] : 0.0) - Pg[g, t] <= u[g, t] * GD[g].RD / Sbase + za[g, t] * GD[g].SD / Sbase)
@constraint(model, Ramp3[g in gens, t in T], Pg[g, t] <= pu[g, t])
@constraint(model, Ramp4[g in gens, t in T; t < 24],
    pu[g, t] <= (u[g, t] - za[g, t + 1]) * GD[g].Pmax / Sbase + za[g, t + 1] * GD[g].SD / Sbase)
@constraint(model, Ramp5[g in gens, t in T; t > 1],
    pu[g, t] <= Pg[g, t - 1] + u[g, t - 1] * GD[g].RU / Sbase + y[g, t] * GD[g].SU / Sbase)

# Gas Network Balance & Weymouth Equations
@constraint(model, CG1[n in gnodes, t in T],
    sum(f[p, t] for p in Pnm if p[2] == n)
 == sum(f[p, t] for p in Pnm if p[3] == n)
  + (Ndata[n].sup > 0 ? sg[n, t] : 0.0)
  - WDg[t] * Ndata[n].Sd
  - sum(Pg[g, t] * GD[g].b * Sbase / 35315.0 for g in gen_N if (n, g) in GElink))

@constraint(model, CG2[p in Pnm, t in T; AData[p].act == 0],
    f[p, t] * abs(f[p, t]) == AData[p].C2mn * (pressure[p[2], t] - pressure[p[3], t]))

@constraint(model, CG3[p in Pnm, t in T; AData[p].act == 1],
    f[p, t]^2 >= AData[p].C2mn * (pressure[p[2], t] - pressure[p[3], t]))

optimize!(model)
println("Status: ", termination_status(model), " | Objective (OF): ", objective_value(model))
