"""Strategi HiGHS + Ipopt yang ditulis tangan di Pyomo, pembanding untuk scuc_gas_axiro.axr.

  python scuc_gas_pyomo_highs_ipopt.py penuh|ringkas [jalur ipopt]

1. HiGHS menyelesaikan MILP dengan persamaan Weymouth diganti selubung linear (batas bawah yang sah).
2. Ipopt menyelesaikan persamaan aslinya dengan variabel biner dikunci.
"ringkas" membuang 20 segmen biaya yang harganya sama, seperti pada skrip AXIRO.
Butuh: pyomo, highspy, dan program ipopt.
"""
import math, sys, time
T0 = time.time()
import pyomo.environ as pyo
import scuc_gas_pyomo as s

mode = sys.argv[1] if len(sys.argv) > 1 else "penuh"
m = s.m


def cuts(l, h):
    """Garis atas dan bawah untuk f*|f| pada [l, h]."""
    f = lambda x: x * abs(x)
    if l >= 0:
        a = (f(h) - f(l)) / (h - l)
        return [(a, f(l) - a * l)], [(2 * x, -x * x) for x in (l + (h - l) * k / 6 for k in range(7))]
    sec = (f(h) - f(l)) / (h - l)
    q = math.sqrt(2) - 1
    x, y = -q * l, q * h
    lo = [(2 * (x + (h - x) * k / 6), -(x + (h - x) * k / 6) ** 2) for k in range(7)] if x < h else [(sec, f(l) - sec * l)]
    up = [(2 * (y + (-l - y) * k / 6), (y + (-l - y) * k / 6) ** 2) for k in range(7)] if -y > l else [(sec, f(l) - sec * l)]
    return up, lo


if mode == "ringkas":
    m.genconst1.deactivate(); m.genconst3.deactivate()
    for k in m.Pk: m.Pk[k].fix(0)
    m.pmax = pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t: m.Pg[g, t] <= m.u[g, t] * s.GD[g]["Pmax"] / s.SBASE)
m.env = pyo.ConstraintList(); m.CG2.deactivate(); m.CG3.deactivate()
for p in m.Pnm:
    act, c2 = s.ADATA[p]
    for t in m.t:
        v = m.f[p, t]; dp = c2 * (m.pressure[p[1], t] - m.pressure[p[2], t])
        if act: m.env.add(dp <= v.ub * v); continue
        up, lo = cuts(v.lb, v.ub)
        for a, c in up: m.env.add(dp <= a * v + c)
        for a, c in lo: m.env.add(dp >= a * v + c)
h = pyo.SolverFactory("appsi_highs"); h.options = {"mip_rel_gap": 9e-5, "time_limit": 200.0}
r = h.solve(m); lb = r.problem.lower_bound
for v in (m.u, m.y, m.za):
    for k in v: v[k].fix(round(v[k].value))
m.env.deactivate(); m.CG2.activate(); m.CG3.activate()
ip = pyo.SolverFactory("ipopt", executable=sys.argv[2]) if len(sys.argv) > 2 else pyo.SolverFactory("ipopt")
r = ip.solve(m); z = pyo.value(m.OF)
print(f"{mode}: {r.solver.termination_condition} biaya={z:.2f} batas={lb:.2f} gap={(z - lb) / z:.2e} waktu={time.time() - T0:.2f}s")
