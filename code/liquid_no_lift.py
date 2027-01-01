"""
Re-projected OpInf in the pressure variable y = p - p_i, without the lift (Sec. 5.2). A linear model
dy/dt = A y and a quadratic model A y + H (y x y), with the input -q B / C in the well row. Trained at
k = 20 mD and gamma = 1e-3 on the four training runs of the lifted ROM and tested on the six tests
with gamma = 1e-3, the most favourable setting for a model in pressure.
Writes data/results/liquid_no_lift.json.
"""
import json, glob
from pathlib import Path
import numpy as np
from liquid_runs import TRAIN, K_REF, G_REF, B, P_INIT, make_case
from lifted import lifted_K, lifted_rhs
from opinf import pod_basis, quad, _ridge
from progress import Progress
from paths import RUNS as DAT, RESULTS

C = 0.003
n = int(np.load(DAT / "geometry.npz")['n'])
runs = [np.load(DAT / f"{k}.npz") for k in TRAIN]
va = np.load(DAT / "va_mr.npz")
res, well = make_case(K_REF, G_REF); K, _ = lifted_K(res, well)
Y = [np.log1p(x['Z']) / G_REF for x in runs]          # p - p_i, cells and well
tests = sorted(glob.glob(str(DAT / "te_*_g1e-03.npz")))
rng = np.random.default_rng(0)

def p_rhs(Yb, w):
    """Right-hand side in pressure, dy/dt = dz/dt / (gamma (1 + z))."""
    Zb = np.expm1(G_REF * Yb)
    return lifted_rhs(K, Zb, w) / (G_REF * (1 + Zb))

class PROM:
    def __init__(self, A, H=None):
        self.A, self.H, self.d = A, H, A.shape[0]
    def f(self, y, v):
        out = self.A @ y + (self.H @ quad(y[:, None])[:, 0] if self.H is not None else 0)
        out[-1] -= v
        return out
    def J(self, y):
        Jm = self.A.copy()
        if self.H is not None:
            i, j = np.triu_indices(self.d); D = np.zeros((len(i), self.d))
            D[np.arange(len(i)), i] += y[j]; D[np.arange(len(i)), j] += y[i]
            Jm = Jm + self.H @ D
        return Jm
    def simulate(self, t_hr, v_fn, n_startup=20):
        y = np.zeros(self.d); out = []; tp = 0.0
        t_int = np.r_[np.logspace(np.log10(t_hr[0] * 1e-3), np.log10(t_hr[0]), n_startup + 1)[:-1], t_hr]
        for kk, t in enumerate(t_int):
            dt = (t - tp) / 24.0; v = v_fn(t); y0 = y.copy()
            for _ in range(30):
                dy = np.linalg.solve(np.eye(self.d) - dt * self.J(y), -(y - y0 - dt * self.f(y, v)))
                y = y + dy
                if np.max(np.abs(dy)) < 1e-10: break
            if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > 1e5: return None
            tp = t
            if kk >= n_startup: out.append(y.copy())
        return np.array(out).T

def train(r, quadratic, eps=0.1):
    V, _ = pod_basis(Y, r, n)
    Vb = np.zeros((n + 1, r + 1)); Vb[:n, :r] = V; Vb[n, r] = 1.0
    Yh = [Vb.T @ y for y in Y]
    sd = np.std(np.hstack(Yh), axis=1, keepdims=True)
    Fr, Dr = [], []
    for x, yh in zip(runs, Yh):
        for yy in (yh, yh + eps * sd * rng.standard_normal(yh.shape)):
            dY = Vb.T @ p_rhs(Vb @ yy, x['w'])
            dY[-1] += x['w'] / G_REF
            Fr.append(np.vstack([yy, quad(yy)] if quadratic else [yy]).T); Dr.append(dY.T)
    F = np.vstack(Fr); D = np.vstack(Dr)
    sc = np.linalg.norm(F, axis=0); sc[sc == 0] = 1
    O = _ridge(F / sc, D, np.full(F.shape[1], 1e-14)) / sc
    d = r + 1
    return PROM(O[:, :d], O[:, d:] if quadratic else None)

def err_test(rom, d):
    k = float(d['k']); t_ref = d['t'] * k / K_REF
    v = d['q'] * B / C * K_REF / k
    Yh = rom.simulate(t_ref, lambda s: v[min(np.searchsorted(t_ref, s - 1e-12), len(t_ref) - 1)])
    if Yh is None: return np.inf
    return np.max(np.abs(P_INIT + Yh[-1] - d['p_w'])) / np.max(P_INIT - d['p_w'])

def err_valid(rom):
    v = va['w'] / G_REF
    Yh = rom.simulate(va['t'], lambda s: v[min(np.searchsorted(va['t'], s - 1e-12), len(va['t']) - 1)])
    if Yh is None: return np.inf
    pt = np.log1p(va['Z'][-1]) / G_REF
    return np.max(np.abs(Yh[-1] - pt)) / np.max(-pt)

lifted = {Path(r['case']).name: r['fixed'] for r in json.load(open(RESULTS / "liquid_param_study.json"))['tests'] if 'fixed' in r}
bar = Progress('liquid ROM without lift', 2 * 3 * (1 + len(tests)))
out = []
for r in (10, 14, 24):
    for quadratic in (False, True):
        rom = train(r, quadratic)
        ev = err_valid(rom); bar.step()
        errs = {}
        for f in tests:
            errs[Path(f).stem] = err_test(rom, np.load(f)); bar.step()
        lab = 'quadratic in p' if quadratic else 'linear in p'
        out.append(dict(r=r, model=lab, valid=ev, tests=errs))
        print(f"  r={r:2d} {lab:15s}: valid {ev:.2e} | " + "  ".join(f"{k.replace('te_','')}: {100*v:.2f}%" for k, v in errs.items()), flush=True)
print("  lifted quadratic ROM (r=14), same tests: " + "  ".join(f"{k.replace('te_','')}: {100*lifted[k]:.3f}%" for k in sorted(lifted) if k.endswith('g1e-03')))
json.dump(out, open(RESULTS / "liquid_no_lift.json", "w"), indent=1, default=float)
