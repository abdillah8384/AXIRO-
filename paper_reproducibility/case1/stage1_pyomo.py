"""Stage 1 of Case 1 in Pyomo + HiGHS: the MILP without the Weymouth equations.

Usage: python stage1_pyomo.py <gap> <corrected|initial> <out.json>
  corrected : one minimum up/down-time inequality per startup/shutdown (as in the released scripts)
  initial   : the end-of-horizon constraints of the GAMS source model (Uptime2, Dntime2), one sum per unit
Needs: pyomo, highspy
"""
import json, os, re, sys, time
gap, tail, out = float(sys.argv[1]), sys.argv[2], sys.argv[3]
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples_scuc_gas", "scuc_gas_pyomo.py")
src = re.sub(r"m\.CG2 = .*", "", open(path, encoding="utf-8").read().split("if __name__")[0], flags=re.S)
import pyomo.environ as pyo
t0 = time.perf_counter(); exec(src); build = time.perf_counter() - t0
if tail == "initial":
    for c in ("Uptime_ev", "Dntime_ev"): m.del_component(c)
    for name, key, first, on, start in (("up", "UT", "Lj", lambda g, h: m.u[g, h], m.y), ("dn", "DT", "Fj", lambda g, h: 1 - m.u[g, h], m.za)):
        n = {g: GD[g][key] for g in GENS}; k0 = {g: GD[g][first] for g in GENS}
        m.add_component(name + "2", pyo.Constraint(m.Gen, m.t, rule=lambda m, g, t, n=n, k0=k0, on=on, s=start:
            sum(on(g, h) for h in range(t, t + n[g])) >= n[g] * s[g, t] if n[g] > 0 and k0[g] < t < 24 - n[g] + 2 and k0[g] <= 24 - n[g] else pyo.Constraint.Skip))
        m.add_component(name + "3", pyo.Constraint(m.Gen, rule=lambda m, g, n=n, on=on, s=start:
            sum(on(g, t) - s[g, t] for t in range(24 - n[g] + 2, 25)) >= 0 if n[g] > 1 else pyo.Constraint.Skip))
s = pyo.SolverFactory("appsi_highs"); s.options.update(mip_rel_gap=gap, time_limit=1500.0)
t0 = time.perf_counter(); r = s.solve(m); el = time.perf_counter() - t0
v = lambda x: pyo.value(x, exception=False) or 0.0
print(f"Pyomo {tail} gap {gap:g}: {r.solver.termination_condition} cost {v(m.OF):.2f} bound {r.problem[0].lower_bound:.2f} build {build:.3f}s solve {el:.2f}s")
bad = 0
for g in GENS:
    u = [GD[g]["uini"]] + [round(v(m.u[g, t])) for t in TIMES]
    for t in range(1, 25):
        if u[t] == u[t - 1]: continue
        L = 0
        while t + L <= 24 and u[t + L] == u[t]: L += 1
        need = min(GD[g]["UT"] if u[t] else GD[g]["DT"], 25 - t)
        if L < need: bad += 1; print(f"  {'up' if u[t] else 'down'}-time violation: {g} hour {t}, {L} h instead of {need}")
print("  minimum up/down-time violations:", bad)
gas = sum(v(m.Gc_t[t]) for t in TIMES)
json.dump(dict(Pg={g: [v(m.Pg[g, t]) for t in TIMES] for g in GENS}, gas=gas, nongas=v(m.OF) - gas), open(out, "w"))
