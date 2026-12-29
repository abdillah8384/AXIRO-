"""Usage: python model_pyomo.py A|B R C runs   (prints one time in seconds per run)"""
import gc, sys, time
import pyomo.environ as pyo
from pyomo.environ import quicksum

def build(kind, R, C):
    rowcap, colcap, ramp = [8.0] * R, [6.0] * C, 4.0
    m = pyo.ConcreteModel()
    m.I, m.J = pyo.RangeSet(0, R - 1), pyo.RangeSet(0, C - 1)
    m.x = pyo.Var(m.I, m.J, bounds=(0, 10))
    x = m.x
    m.obj = pyo.Objective(expr=quicksum(x[i, j] for i in range(R) for j in range(C)), sense=pyo.maximize)
    m.row = pyo.Constraint(m.I, rule=lambda m, i: quicksum(x[i, j] for j in range(C)) <= rowcap[i])
    m.col = pyo.Constraint(m.J, rule=lambda m, j: quicksum(x[i, j] for i in range(R)) <= colcap[j])
    if kind == "B":
        m.K = pyo.RangeSet(0, R - 2)
        m.ramp = pyo.Constraint(m.K, m.J, rule=lambda m, i, j: x[i, j] - x[i + 1, j] <= ramp)
    return m

kind, R, C, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
build(kind, 10, 10)
for _ in range(n):
    gc.collect()
    t = time.perf_counter(); m = build(kind, R, C); print(time.perf_counter() - t, flush=True); del m
