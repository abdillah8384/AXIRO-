"""60 random bounded nonlinear programs: AXIRO's global optimum against a fine grid refined by SLSQP.
Usage: AXIRO=path/to/axiro python nlp_random_vs_grid.py [n]
"""
import os, random, re, subprocess, sys, tempfile
import numpy as np
from scipy.optimize import minimize
n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
ok = 0; tmp = tempfile.mkdtemp()
for seed in range(n):
    r = random.Random(seed); c = lambda a, b: round(r.uniform(a, b), 2)
    a, b, w, p, q, s, g, h, k = c(-2, 2), c(-2, 2), c(.5, 2), c(-1, 1), c(-2, 2), c(.1, 1), c(-1, 1), c(-1, 1), c(1, 4)
    obj = f"{a}*x*y + {b}*sin({w}*x) + {p}*y^2 + {q}*exp(-0.5*x) + {s}*x^2"
    con = f"x^2 + {g}*y + {h}*x*y"
    code = f"model P\n var x in -2..3\n var y in -2..2\n min {obj}\n {con} <= {k}\nend\ns = solve(P)\nprint(\"R\", s.status, s.obj, s.viol)\n"
    f = os.path.join(tmp, "p.axr"); open(f, "w").write(code)
    o = subprocess.run([os.environ.get("AXIRO", "axiro"), "run", f], capture_output=True, text=True, timeout=300).stdout
    m = re.search(r"R (\S+) (\S+) (\S+)", o)
    F = lambda x, y: a*x*y + b*np.sin(w*x) + p*y*y + q*np.exp(-.5*x) + s*x*x
    G = lambda x, y: x*x + g*y + h*x*y
    X, Y = np.meshgrid(np.linspace(-2, 3, 1001), np.linspace(-2, 2, 801)); V = np.where(G(X, Y) <= k, F(X, Y), np.inf)
    ref = V.min()
    for i in np.argsort(V, axis=None)[:: 400][:20]:
        z = minimize(lambda v: F(*v), [X.flat[i], Y.flat[i]], bounds=[(-2, 3), (-2, 2)], constraints={"type": "ineq", "fun": lambda v: k - G(*v)}, method="SLSQP", options=dict(ftol=1e-12))
        if z.success and G(*z.x) <= k + 1e-9: ref = min(ref, z.fun)
    good = bool(m) and m[1] == "optimal" and abs(float(m[2]) - ref) <= 1e-4 * (1 + abs(ref)); ok += good
    if not good: print("seed", seed, "reference", ref, "AXIRO", m and m.groups())
print(ok, "/", n, "match")
