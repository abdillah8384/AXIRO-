"""Independent check of Case Studies 1 (Ridge) and 2 (data poisoning) in NumPy/SciPy.

Uses no AXIRO code. It rebuilds the data from the seeds in the two .axr scripts,
solves the bi-level Ridge problem by multi-start L-BFGS-B, and solves the
tri-level game by enumerating every audit plan and every attack.
Usage: python check_case_studies.py            (AXIRO v1.0.1 generator)
       python check_case_studies.py --old-rng  (generator used before 24 Dec 2026)
"""
import itertools, math, sys
import numpy as np
from scipy.optimize import minimize
M = (1 << 64) - 1

def randn_new(r, c, seed):
    s, out = seed, []
    def u():
        nonlocal s
        s = (s + 0x9E3779B97F4A7C15) & M
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
        return ((z ^ (z >> 31)) >> 11) / (1 << 53)
    while len(out) < r * c:
        rad = math.sqrt(-2 * math.log(1 - u())); a = 2 * math.pi * u()
        out += [rad * math.cos(a), rad * math.sin(a)]
    return np.array(out[:r * c]).reshape(r, c)

def randn_old(r, c, seed):
    out = []
    for _ in range(r * c):
        seed = (seed * 6364136223846793005 + 1) & M
        out.append(((seed >> 33) / 0xFFFFFFFF - 0.5) * 2)
    return np.array(out).reshape(r, c)

randn = randn_old if "--old-rng" in sys.argv else randn_new

# --- Case Study 1: Ridge
X = randn(60, 6, 11)
y = X @ np.array([1.5, -2, 0, 0, .8, 0]) + .7 * randn(60, 1, 5)[:, 0]
A, a, B, b = X[:20], y[:20], X[20:], y[20:]
fit = lambda lam: np.linalg.solve(A.T @ A + np.diag(np.exp(lam)), A.T @ a)
mse = lambda lam: float(np.mean((B @ fit(np.asarray(lam)) - b) ** 2))
rng = np.random.default_rng(0)
best = min((minimize(mse, x0, method="L-BFGS-B", bounds=[(-6, 5)] * 6, options=dict(ftol=1e-15, gtol=1e-10))
            for x0 in [np.zeros(6)] + list(rng.uniform(-6, 5, (200, 6)))), key=lambda r: r.fun)
print(f"Ridge  uniform penalty 1: {mse(np.zeros(6)):.6f}   tuned: {best.fun:.6f}   log-weights: {np.round(best.x, 4)}")

# --- Case Study 2: data poisoning, full enumeration
n = 12
P = np.column_stack([randn(n, 1, 21)[:, 0], np.ones(n)])
z = P @ np.array([1.8, .6]) + .1 * randn(n, 1, 4)[:, 0]
d = np.array([9, .4, .4, 7, .4, .4, 8, .4, .4, 6, .4, .4])
# An l1 fit with 2 parameters has an optimal line through 2 of the points.
H = np.stack([np.linalg.inv(P[list(p)]) for p in itertools.combinations(range(n), 2)])
idx = np.array(list(itertools.combinations(range(n), 2)))
def l1(Y):
    W = np.einsum("pij,kpj->kpi", H, Y[:, idx])
    R = np.abs(np.einsum("ni,kpi->kpn", P, W) - Y[:, None, :]).sum(2)
    R[(np.abs(W) > 10).any(2)] = np.inf          # bounds on w
    return R.min(1)
att = [c for k in range(3) for c in itertools.combinations(range(n), k)]
S = np.zeros((len(att), n))
for i, c in enumerate(att): S[i, list(c)] = 1
res = []
for audit in itertools.product((0, 1), repeat=n):
    v = l1(z + d * S * (1 - np.array(audit)))
    k = int(v.argmax()); res.append((1.5 * sum(audit) + v[k], audit, att[k], v[k]))
res.sort(key=lambda t: t[0])
c, au, at, v = res[0]
print(f"Poison {len(att)} attacks x {len(res)} audit plans: cost {c:.6f}  audit {[i+1 for i in range(n) if au[i]]}"
      f"  attack {[i+1 for i in at]}  l1 loss {v:.6f}")
