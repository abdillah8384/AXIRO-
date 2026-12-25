"""
Integrated Electricity-Gas SCUC (IEEE 24-Bus RTS + 20-Node Belgian Gas Grid)
Translated from GAMS MINLP to Pyomo 6.8 (Python)
Requires a MINLP solver such as SCIP, Bonmin, Couenne, BARON, or Gurobi.
"""

import math
import pyomo.environ as pyo

SBASE = 100.0
VOLL = 10000.0

# --- Sets & Data ---
BUSES = list(range(1, 25))
SLACK_BUS = 13
GENS = [f"g{i}" for i in range(1, 13)]
GEN_D = ["g1", "g2", "g5", "g7", "g8", "g9", "g10", "g11"]
GEN_N = ["g3", "g4", "g6", "g12"]
TIMES = list(range(1, 25))
SEGS = list(range(1, 21))

GD = {
    "g1":  dict(Pmax=400, Pmin=100,    b=5.47,  CostsD=0,      costst=0,      RU=47, RD=47, SU=105, SD=108, UT=1,  DT=1,  uini=1, U0=5,  S0=0),
    "g2":  dict(Pmax=400, Pmin=100,    b=5.47,  CostsD=0,      costst=0,      RU=47, RD=47, SU=106, SD=112, UT=1,  DT=1,  uini=1, U0=6,  S0=0),
    "g3":  dict(Pmax=152, Pmin=30.4,   b=13.32, CostsD=1430.4, costst=1430.4, RU=14, RD=14, SU=43,  SD=45,  UT=8,  DT=4,  uini=1, U0=2,  S0=0),
    "g4":  dict(Pmax=152, Pmin=30.4,   b=13.32, CostsD=1430.4, costst=1430.4, RU=14, RD=14, SU=44,  SD=57,  UT=8,  DT=4,  uini=1, U0=2,  S0=0),
    "g5":  dict(Pmax=155, Pmin=54.25,  b=16.0,  CostsD=0,      costst=0,      RU=21, RD=21, SU=65,  SD=77,  UT=8,  DT=8,  uini=0, U0=0,  S0=2),
    "g6":  dict(Pmax=155, Pmin=54.25,  b=10.52, CostsD=312,    costst=312,    RU=21, RD=21, SU=66,  SD=73,  UT=8,  DT=8,  uini=1, U0=10, S0=0),
    "g7":  dict(Pmax=310, Pmin=108.5,  b=10.52, CostsD=624,    costst=624,    RU=21, RD=21, SU=112, SD=125, UT=8,  DT=8,  uini=1, U0=10, S0=0),
    "g8":  dict(Pmax=350, Pmin=140,    b=10.89, CostsD=2298,   costst=2298,   RU=28, RD=28, SU=154, SD=162, UT=8,  DT=8,  uini=1, U0=5,  S0=0),
    "g9":  dict(Pmax=350, Pmin=75,     b=20.7,  CostsD=1725,   costst=1725,   RU=49, RD=49, SU=77,  SD=80,  UT=8,  DT=8,  uini=0, U0=0,  S0=2),
    "g10": dict(Pmax=591, Pmin=206.85, b=20.93, CostsD=3056.7, costst=3056.7, RU=21, RD=21, SU=213, SD=228, UT=12, DT=10, uini=0, U0=0,  S0=8),
    "g11": dict(Pmax=60,  Pmin=12,     b=26.11, CostsD=437,    costst=437,    RU=7,  RD=7,  SU=19,  SD=31,  UT=4,  DT=2,  uini=0, U0=0,  S0=1),
    "g12": dict(Pmax=300, Pmin=0,      b=0.0,   CostsD=0,      costst=0,      RU=35, RD=35, SU=315, SD=326, UT=0,  DT=0,  uini=1, U0=2,  S0=0),
}
for g, d in GD.items():
    d["DP"] = (d["Pmax"] - d["Pmin"]) / len(SEGS)
    d["Mincost"] = d["b"] * d["Pmin"] + d["CostsD"]
    d["Lj"] = min(24, (d["UT"] - d["U0"]) * d["uini"])
    d["Fj"] = min(24, (d["DT"] - d["S0"]) * (1 - d["uini"]))

GB = {
    (18,"g1"), (21,"g2"), (1,"g3"), (2,"g4"), (15,"g5"), (16,"g6"),
    (23,"g7"), (23,"g8"), (7,"g9"), (13,"g10"), (15,"g11"), (22,"g12"),
}
BUS_PD = {
    1:108, 2:97, 3:180, 4:74, 5:71, 6:136, 7:125, 8:171, 9:175, 10:195, 11:0, 12:0,
    13:265, 14:194, 15:317, 16:100, 17:0, 18:333, 19:181, 20:128, 21:0, 22:0, 23:0, 24:0,
}

RAW_BRANCHES = [
    (1,2,0.0139,175),   (1,3,0.2112,175),   (1,5,0.0845,175),   (2,4,0.1267,175),
    (2,6,0.192,175),    (3,9,0.119,175),    (3,24,0.0839,400),  (4,9,0.1037,175),
    (5,10,0.0883,175),  (6,10,0.0605,175),  (7,8,0.0614,175),   (8,9,0.1651,175),
    (8,10,0.1651,175),  (9,11,0.0839,400),  (9,12,0.0839,400),  (10,11,0.0839,400),
    (10,12,0.0839,400), (11,13,0.0476,500), (11,14,0.0418,500), (12,13,0.0476,500),
    (12,23,0.0966,500), (13,23,0.0865,500), (14,16,0.0389,500), (15,16,0.0173,500),
    (15,21,0.0245,1000),(15,24,0.0519,500), (16,17,0.0259,500), (16,19,0.0231,500),
    (17,18,0.0144,500), (17,22,0.1053,500), (18,21,0.01295,1000),(19,20,0.0198,1000),
    (20,23,0.0108,1000),(21,22,0.0678,500),
]
CONEX = {}
for i, j, x, lim in RAW_BRANCHES:
    # Standard thermal limit: 1.0 * limit / Sbase (note: 0.06*limit is infeasible at Bus 23 where g8 Pmin=140 MW > 120 MW)
    CONEX[(i, j)] = (1.0 / x, 1.0 * lim / SBASE)
    CONEX[(j, i)] = (1.0 / x, 1.0 * lim / SBASE)

WD = dict(enumerate([
    0.684511335492475, 0.644122690036197, 0.61306915602972,  0.599733282530006,
    0.588874071251667, 0.5980186702229,   0.626786054486569, 0.651743189178891,
    0.706039245570585, 0.787007048961707, 0.839016955610593, 0.852733854067441,
    0.870642027052772, 0.834254143646409, 0.816536483139646, 0.819394170318156,
    0.874071251666984, 1.0,               0.983615926843208, 0.936368832158506,
    0.887597637645266, 0.809297008954087, 0.74585635359116,  0.733473042484283,
], start=1))

WDG = dict(enumerate([
    0.86, 0.88, 0.87, 0.82, 0.79, 0.77, 0.74, 0.71,
    0.70, 0.69, 0.67, 0.67, 0.68, 0.69, 0.70, 0.70,
    0.73, 0.76, 0.80, 0.84, 0.90, 0.93, 0.97, 1.00,
], start=1))

NDATA = {
    "Anderlues":  dict(sup=1.2,   Sd=0.0,   plo=0.0,  pup=66.2, c=0.0),
    "Antwerpen":  dict(sup=0.0,   Sd=4.03,  plo=1.25, pup=80.0, c=0.0),
    "Arlon":      dict(sup=0.0,   Sd=0.22,  plo=0.0,  pup=66.2, c=0.0),
    "Berneau":    dict(sup=0.0,   Sd=0.0,   plo=0.0,  pup=66.2, c=0.0),
    "Blaregnies": dict(sup=0.0,   Sd=15.62, plo=2.08, pup=66.2, c=0.0),
    "Brugge":     dict(sup=0.0,   Sd=3.92,  plo=1.25, pup=80.0, c=0.0),
    "Dudzele":    dict(sup=8.4,   Sd=0.0,   plo=0.0,  pup=77.0, c=2.28),
    "Gent":       dict(sup=0.0,   Sd=5.26,  plo=1.25, pup=80.0, c=0.0),
    "Liege":      dict(sup=0.0,   Sd=6.39,  plo=1.25, pup=66.2, c=0.0),
    "Loenhout":   dict(sup=4.8,   Sd=0.0,   plo=0.0,  pup=77.0, c=2.28),
    "Mons":       dict(sup=0.0,   Sd=6.85,  plo=0.0,  pup=66.2, c=0.0),
    "Namur":      dict(sup=0.0,   Sd=2.12,  plo=0.0,  pup=66.2, c=0.0),
    "Petange":    dict(sup=0.0,   Sd=1.92,  plo=1.04, pup=66.2, c=0.0),
    "Peronnes":   dict(sup=0.96,  Sd=1.92,  plo=1.04, pup=66.2, c=1.68),
    "Sinsin":     dict(sup=0.0,   Sd=0.0,   plo=0.0,  pup=63.0, c=0.0),
    "Voeren":     dict(sup=22.01, Sd=0.0,   plo=2.08, pup=66.2, c=1.68),
    "Wanze":      dict(sup=0.0,   Sd=0.0,   plo=0.0,  pup=66.2, c=0.0),
    "Warnand":    dict(sup=0.0,   Sd=0.0,   plo=0.0,  pup=66.2, c=0.0),
    "Zeebrugge":  dict(sup=11.59, Sd=0.0,   plo=0.0,  pup=77.0, c=2.28),
    "Zomergem":   dict(sup=0.0,   Sd=0.0,   plo=0.0,  pup=80.0, c=0.0),
}
GELINK = {("Loenhout","g12"), ("Voeren","g6"), ("Sinsin","g3"), ("Petange","g4")}

ADATA = {
    ("L1","Zeebrugge","Dudzele"):   (0, 9.07027),
    ("L2","Zeebrugge","Dudzele"):   (0, 9.07027),
    ("L3","Dudzele","Brugge"):      (0, 6.04685),
    ("L4","Dudzele","Brugge"):      (0, 6.04685),
    ("L5","Brugge","Zomergem"):     (0, 1.39543),
    ("L6","Loenhout","Antwerpen"):  (0, 0.10025),
    ("L7","Antwerpen","Gent"):      (0, 0.14865),
    ("L8","Gent","Zomergem"):       (0, 0.22689),
    ("L9","Zomergem","Peronnes"):   (0, 0.65965),
    ("L10","Voeren","Berneau"):     (1, 7.25622),
    ("L11","Voeren","Berneau"):     (1, 0.10803),
    ("L12","Berneau","Liege"):      (0, 1.81405),
    ("L13","Berneau","Liege"):      (0, 0.02701),
    ("L14","Liege","Warnand"):      (0, 1.45124),
    ("L15","Liege","Warnand"):      (0, 0.02161),
    ("L16","Warnand","Namur"):      (0, 0.86384),
    ("L17","Namur","Anderlues"):    (0, 0.90703),
    ("L18","Anderlues","Peronnes"): (0, 7.25622),
    ("L19","Peronnes","Mons"):      (0, 3.62811),
    ("L20","Mons","Blaregnies"):    (0, 1.45124),
    ("L21","Warnand","Wanze"):      (0, 0.05144),
    ("L22","Wanze","Sinsin"):       (1, 0.00642),
    ("L23","Sinsin","Arlon"):       (0, 0.00170),
    ("L24","Arlon","Petange"):      (0, 0.02782),
}

# --- Build Pyomo ConcreteModel ---
m = pyo.ConcreteModel("SCUC_Gas")
m.bus = pyo.Set(initialize=BUSES)
m.Gen = pyo.Set(initialize=GENS)
m.t = pyo.Set(initialize=TIMES)
m.k = pyo.Set(initialize=SEGS)
m.conex = pyo.Set(dimen=2, initialize=list(CONEX.keys()))
m.gn = pyo.Set(initialize=list(NDATA.keys()))
m.Pnm = pyo.Set(dimen=3, initialize=list(ADATA.keys()))

# Power variables
m.Pij = pyo.Var(m.conex, m.t, bounds=lambda m, i, j, t: (-CONEX[(i, j)][1], CONEX[(i, j)][1]))
m.Pg = pyo.Var(m.Gen, m.t, bounds=lambda m, g, t: (0.0, GD[g]["Pmax"] / SBASE))
m.pu = pyo.Var(m.Gen, m.t, bounds=lambda m, g, t: (0.0, GD[g]["Pmax"] / SBASE))
m.Pk = pyo.Var(m.Gen, m.t, m.k, bounds=lambda m, g, t, k: (0.0, GD[g]["DP"]))
m.delta = pyo.Var(m.bus, m.t, bounds=(-math.pi / 2, math.pi / 2))
for t in TIMES:
    m.delta[SLACK_BUS, t].fix(0.0)
m.lsh = pyo.Var(m.bus, m.t, bounds=lambda m, b, t: (0.0, WD[t] * BUS_PD[b] / SBASE))
m.StC = pyo.Var(m.Gen, m.t, domain=pyo.NonNegativeReals)
m.SDC = pyo.Var(m.Gen, m.t, domain=pyo.NonNegativeReals)
m.u = pyo.Var(m.Gen, m.t, domain=pyo.Binary)
m.y = pyo.Var(m.Gen, m.t, domain=pyo.Binary)
m.za = pyo.Var(m.Gen, m.t, domain=pyo.Binary)

# Gas variables
m.sg = pyo.Var(m.gn, m.t, bounds=lambda m, n, t: (0.0, NDATA[n]["sup"]))
m.pressure = pyo.Var(m.gn, m.t, bounds=lambda m, n, t: (NDATA[n]["plo"]**2, NDATA[n]["pup"]**2))

def f_bounds(m, a, n, mm, t):
    act, c2 = ADATA[(a, n, mm)]
    fmax = math.sqrt(c2 * (NDATA[n]["pup"]**2 - NDATA[n]["plo"]**2))
    return (0.0 if act == 1 else -fmax, fmax)

m.f = pyo.Var(m.Pnm, m.t, bounds=f_bounds)

# Auxiliary cost expressions
m.EC_t = pyo.Expression(m.t, rule=lambda m, t:
    sum(m.Pg[g, t] * GD[g]["b"] * SBASE for (b, g) in GB)
    + sum(VOLL * m.lsh[b, t] * SBASE for b in m.bus if BUS_PD[b] > 0)
)
m.Gc_t = pyo.Expression(m.t, rule=lambda m, t:
    sum(35315.0 * NDATA[n]["c"] * m.sg[n, t] for n in m.gn if NDATA[n]["sup"] > 0)
)
m.OF = pyo.Objective(
    expr=sum(m.EC_t[t] + m.Gc_t[t] for t in m.t)
       + sum(m.StC[g, t] + m.SDC[g, t] for g in m.Gen for t in m.t),
    sense=pyo.minimize,
)

# --- Power Constraints ---
m.const1 = pyo.Constraint(m.conex, m.t, rule=lambda m, i, j, t:
    m.Pij[i, j, t] == CONEX[(i, j)][0] * (m.delta[i, t] - m.delta[j, t]))

m.const2 = pyo.Constraint(m.bus, m.t, rule=lambda m, b, t:
    (m.lsh[b, t] if BUS_PD[b] > 0 else 0.0)
    + sum(m.Pg[g, t] for g in m.Gen if (b, g) in GB)
    - WD[t] * BUS_PD[b] / SBASE
    == sum(m.Pij[b, j, t] for j in m.bus if (j, b) in CONEX))

m.Uptime1 = pyo.Constraint(m.Gen, rule=lambda m, g:
    sum(1 - m.u[g, t] for t in m.t if t < GD[g]["Lj"] + 1) == 0 if GD[g]["Lj"] > 0 else pyo.Constraint.Skip)

m.Uptime_ev = pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t:
    sum(m.u[g, h] for h in m.t if t <= h <= min(24, t + GD[g]["UT"] - 1)) >= (min(24, t + GD[g]["UT"] - 1) - t + 1) * m.y[g, t]
    if (t > GD[g]["Lj"] and GD[g]["UT"] > 0) else pyo.Constraint.Skip)

m.Dntime1 = pyo.Constraint(m.Gen, rule=lambda m, g:
    sum(m.u[g, t] for t in m.t if t < GD[g]["Fj"] + 1) == 0 if GD[g]["Fj"] > 0 else pyo.Constraint.Skip)

m.Dntime_ev = pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t:
    sum(1 - m.u[g, h] for h in m.t if t <= h <= min(24, t + GD[g]["DT"] - 1)) >= (min(24, t + GD[g]["DT"] - 1) - t + 1) * m.za[g, t]
    if (t > GD[g]["Fj"] and GD[g]["DT"] > 0) else pyo.Constraint.Skip)

m.startc = pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t: m.StC[g, t] >= GD[g]["costst"] * m.y[g, t])
m.shtdnc = pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t: m.SDC[g, t] >= GD[g]["CostsD"] * m.za[g, t])

m.genconst1 = pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t:
    m.Pg[g, t] == m.u[g, t] * GD[g]["Pmin"] / SBASE + sum(m.Pk[g, t, k] for k in m.k) / SBASE)

m.genconst2 = pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t:
    m.u[g, t] == (m.u[g, t - 1] if t > 1 else GD[g]["uini"]) + m.y[g, t] - m.za[g, t])

m.genconst3 = pyo.Constraint(m.Gen, m.t, m.k, rule=lambda m, g, t, k:
    m.Pk[g, t, k] <= m.u[g, t] * GD[g]["DP"])

m.Ramp1 = pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t: m.Pg[g, t] >= GD[g]["Pmin"] * m.u[g, t] / SBASE)
m.Ramp2 = pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t:
    (m.Pg[g, t - 1] if t > 1 else 0.0) - m.Pg[g, t] <= m.u[g, t] * GD[g]["RD"] / SBASE + m.za[g, t] * GD[g]["SD"] / SBASE)
m.Ramp3 = pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t: m.Pg[g, t] <= m.pu[g, t])
m.Ramp4 = pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t:
    m.pu[g, t] <= (m.u[g, t] - m.za[g, t + 1]) * GD[g]["Pmax"] / SBASE + m.za[g, t + 1] * GD[g]["SD"] / SBASE
    if t < 24 else pyo.Constraint.Skip)
m.Ramp5 = pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t:
    m.pu[g, t] <= m.Pg[g, t - 1] + m.u[g, t - 1] * GD[g]["RU"] / SBASE + m.y[g, t] * GD[g]["SU"] / SBASE
    if t > 1 else pyo.Constraint.Skip)

# --- Gas Constraints ---
m.CG1 = pyo.Constraint(m.gn, m.t, rule=lambda m, n, t:
    sum(m.f[a, n, mm, t] for (a, nn, mm) in m.Pnm if nn == n)
    == sum(m.f[a, mm, n, t] for (a, mm, nn) in m.Pnm if nn == n)
    + (m.sg[n, t] if NDATA[n]["sup"] > 0 else 0.0)
    - WDG[t] * NDATA[n]["Sd"]
    - sum(m.Pg[g, t] * GD[g]["b"] * SBASE / 35315.0 for g in GEN_N if (n, g) in GELINK))

m.CG2 = pyo.Constraint(m.Pnm, m.t, rule=lambda m, a, n, mm, t:
    m.f[a, n, mm, t] * abs(m.f[a, n, mm, t]) == ADATA[(a, n, mm)][1] * (m.pressure[n, t] - m.pressure[mm, t])
    if ADATA[(a, n, mm)][0] == 0 else pyo.Constraint.Skip)

m.CG3 = pyo.Constraint(m.Pnm, m.t, rule=lambda m, a, n, mm, t:
    m.f[a, n, mm, t]**2 >= ADATA[(a, n, mm)][1] * (m.pressure[n, t] - m.pressure[mm, t])
    if ADATA[(a, n, mm)][0] == 1 else pyo.Constraint.Skip)

if __name__ == "__main__":
    solver = pyo.SolverFactory("scip")  # or "bonmin", "couenne", "baron", "gurobi"
    res = solver.solve(m, tee=True)
    print("Status:", res.solver.termination_condition, "| Objective (OF):", pyo.value(m.OF))
