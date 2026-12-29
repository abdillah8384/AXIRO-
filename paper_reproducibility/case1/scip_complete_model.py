"""SCIP on the complete Case 1 MINLP (first row of Table 9). Usage: python scip_complete_model.py [time limit s]
Needs: pyomo, pyscipopt"""
import os, sys, tempfile
from pyscipopt import Model
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples_scuc_gas", "scuc_gas_pyomo.py")
exec(open(path, encoding="utf-8").read().split("if __name__")[0])
f = os.path.join(tempfile.mkdtemp(), "m.nl"); m.write(f)
s = Model(); s.hideOutput(); s.readProblem(f); s.setParam("limits/time", float(sys.argv[1]) if len(sys.argv) > 1 else 300.0); s.setParam("limits/gap", 1e-4); s.optimize()
print("SCIP", s.version(), s.getStatus(), "cost", s.getObjVal() if s.getNSols() else None, "bound", s.getDualbound(), "nodes", s.getNTotalNodes(), "time", round(s.getSolvingTime(), 1))
