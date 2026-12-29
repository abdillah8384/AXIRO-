"""Load a schedule computed by AXIRO into the Pyomo model and check every constraint there.

1. cd examples_scuc_gas; axiro run scuc_gas_skenario.axr      (writes hasil_scuc_gas/*.csv)
2. python check_solution_in_pyomo.py <folder hasil_scuc_gas> [scenario, default beban_100]
"""
import csv, os, re, sys
folder, sc = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "beban_100"
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples_scuc_gas", "scuc_gas_pyomo.py")
exec(open(path, encoding="utf-8").read().split("if __name__")[0])
for v in ("Pij", "Pg", "pu", "delta", "lsh", "StC", "SDC", "u", "y", "za", "sg", "pressure", "f"):
    x = getattr(m, v)
    for r in csv.reader(open(os.path.join(folder, v + ".csv"), encoding="utf-8")):
        if r[0] != sc: continue
        k = tuple(int(c) if re.fullmatch(r"\d+", c) else c for c in r[1:-1])
        x[k].set_value(float(r[-1]), skip_validation=True)
for g in GENS:                                   # the compact AXIRO model has no dispatch segments
    for t in TIMES:
        rest = (m.Pg[g, t].value - m.u[g, t].value * GD[g]["Pmin"] / SBASE) * SBASE
        for k in m.k: m.Pk[g, t, k].set_value(rest / len(m.k), skip_validation=True)
n, worst = 0, (0.0, "")
for c in m.component_data_objects(pyo.Constraint, active=True):
    b = pyo.value(c.body); e = max((pyo.value(c.lower) - b) if c.has_lb() else 0, (b - pyo.value(c.upper)) if c.has_ub() else 0); n += 1; worst = max(worst, (e, c.name))
bw = max(max((v.lb or -1e99) - v.value, v.value - (v.ub if v.ub is not None else 1e99)) for v in m.component_data_objects(pyo.Var) if v.value is not None)
print(f"cost {pyo.value(m.OF):.2f}; {n} constraints, largest violation {worst[0]:.2e} ({worst[1]}); largest bound violation {max(bw, 0):.2e}")
