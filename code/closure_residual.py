"""
Closure term of snapshot OpInf for the liquid model (Sec. 5.2): relative residual of the Galerkin
operators on the backward-difference data of the training runs, with the known input term removed.
Writes data/results/closure_residual.json.
"""
import json
import numpy as np
from liquid_runs import make_case, TRAIN, K_REF, G_REF
from lifted import lifted_K
from opinf import pod_basis, reduce, galerkin, quad

from paths import RUNS as DAT, RESULTS
n = int(np.load(DAT / "geometry.npz")['n'])
tr = [np.load(DAT / f"{k}.npz") for k in TRAIN]
res, well = make_case(K_REF, G_REF); K, _ = lifted_K(res, well)
out = {}
for r in (6, 8, 10, 12, 14, 18):
    V, _ = pod_basis([x['Z'] for x in tr], r, n); G = galerkin(K, V)
    T, P = [], []
    for x in tr:
        Zh = reduce(x['Z'], V); dt = np.diff(x['t']) / 24.0
        Z1 = Zh[:, 1:]; dZ = (Zh[:, 1:] - Zh[:, :-1]) / dt
        known = np.zeros_like(dZ); known[-1] = -x['w'][1:] * (1 + Z1[-1])
        T.append(dZ - known); P.append(G.A @ Z1 + G.H @ quad(Z1))
    T, P = np.hstack(T), np.hstack(P)
    out[str(r)] = dict(frobenius=float(np.linalg.norm(T - P) / np.linalg.norm(T)),
                       maximum=float(np.max(np.abs(T - P)) / np.max(np.abs(T))))
json.dump(out, open(RESULTS / "closure_residual.json", "w"), indent=1)
print(json.dumps(out, indent=1))
