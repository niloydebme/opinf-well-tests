"""
Deviation factor of Dranchuk and Abou-Kassem with the pseudo-critical properties of Sutton against
the correlation of Hall and Yarborough (1973), for Tpr 1.2-2.4 and Ppr 0.5-12 (Sec. 4.2).
Writes data/results/zfactor_check.json.
"""
import json
import numpy as np
from scipy.optimize import brentq
from gaspvt import z_dak
from paths import RESULTS


def z_hall_yarborough(Ppr, Tpr):
    t = 1.0 / Tpr
    A = 0.06125 * t * np.exp(-1.2 * (1 - t) ** 2)
    B = t * (14.76 - 9.76 * t + 4.58 * t * t)
    C = t * (90.7 - 242.2 * t + 42.4 * t * t)
    D = 2.18 + 2.82 * t
    F = lambda y: -A * Ppr + (y + y * y + y ** 3 - y ** 4) / (1 - y) ** 3 - B * y * y + C * y ** D
    return A * Ppr / brentq(F, 1e-10, 0.9999)


rows = []
for Tpr in np.linspace(1.2, 2.4, 25):
    for Ppr in np.linspace(0.5, 12.0, 47):
        zd = float(np.atleast_1d(z_dak(Ppr, Tpr))[0]); zh = z_hall_yarborough(Ppr, Tpr)
        rows.append((Tpr, Ppr, abs(zd - zh) / zh))
e = np.array([r[2] for r in rows]); i = int(np.argmax(e))
out = dict(max_rel_diff=float(e[i]), at_Tpr=float(rows[i][0]), at_Ppr=float(rows[i][1]),
           median_rel_diff=float(np.median(e)),
           max_rel_diff_Tpr_ge_1_3=float(max(r[2] for r in rows if r[0] >= 1.3 - 1e-9)))
json.dump(out, open(RESULTS / "zfactor_check.json", "w"), indent=1)
print(json.dumps(out, indent=1))
