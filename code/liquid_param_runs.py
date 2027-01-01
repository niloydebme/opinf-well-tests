"""
Liquid runs over skin S and storage C (Sec. 4.1). At each design point (S, C) the lifted model at
k_ref = 20 mD and gamma = 1e-3 is run on two schedules, with the rates scaled by min(1, 9/(7 + S))
so that the drawdown stays physical at high skin. The point (2, 0.003) reuses the runs of
liquid_runs.py. The six off-design tests are run with the pressure-form model at k = 50 mD.
Writes data/runs/.
"""
import time
import numpy as np
import fom
from fom import simulate, schedule
from lifted import lifted_K, simulate_lifted, w_input
from progress import Progress
from paths import RUNS as OUT
from liquid_runs import PHI, CT, MU, B, H, RW, P_INIT, L_RES, K_REF, G_REF, TRAIN, TESTS, nodes


def make_case_sc(k, gamma, S, C):
    e = fom.refined_axis(L_RES, L_RES/2, d_min=2.0, growth=1.25, d_max=500.0)
    g = fom.Grid(e, e, H)
    res = fom.Reservoir(g, k, PHI, CT, MU, P_INIT, gamma)
    return res, fom.Well(g.cell_at(L_RES/2, L_RES/2), RW, S, C, B)

DESIGN = [(0.0, 0.001), (0.0, 0.01), (6.0, 0.003), (12.0, 0.001), (12.0, 0.01)]
SCHED = ['tr_dd_1200', 'tr_mr']
OFF = [(1.0, 0.0015), (4.0, 0.002), (9.0, 0.006)]
TEST_NAMES = ['DD-BU', 'MR-BU']
K_TEST, G_TEST = 50.0, 1e-3

if __name__ == "__main__":
    bar = Progress('liquid parametric runs', len(DESIGN) * len(SCHED) + len(OFF) * len(TEST_NAMES))
    for S, C in DESIGN:
        res, well = make_case_sc(K_REF, G_REF, S, C)
        K, _ = lifted_K(res, well)
        for name in SCHED:
            f_out = OUT / f"pd_S{S:g}_C{C:g}_{name}.npz"
            if f_out.exists():
                bar.step(note=f"S={S:g} C={C:g} {name} (exists)"); continue
            rates, tch, t_end = TRAIN[name]
            rates = [q * min(1.0, 9.0 / (7.0 + S)) for q in rates]
            t = nodes(tch, t_end); qf = schedule(rates, tch)
            t0 = time.time()
            o = simulate_lifted(K, t, lambda s: w_input(qf(s), G_REF, B, C))
            np.savez(f_out, t=t, Z=o['Z'], S=S, C=C,
                     WI=well.WI0(res), w=np.array([w_input(qf(s), G_REF, B, C) for s in t]))
            print(f"  S={S:g} C={C:g} {name}: min z_w {o['z_w'].min():.3f}  [{time.time()-t0:.0f} s]", flush=True)
            bar.step(note=f"S={S:g} C={C:g} {name}")
    for S, C in OFF:
        for name in TEST_NAMES:
            rates, tch, t_end = TESTS[name]
            t = nodes(tch, t_end); qf = schedule(rates, tch)
            res, well = make_case_sc(K_TEST, G_TEST, S, C)
            pw = simulate(res, well, t, qf)['p_w']
            np.savez(OUT / f"pt_S{S:g}_C{C:g}_{name}.npz", t=t, p_w=pw, k=K_TEST, gamma=G_TEST, S=S, C=C,
                     WI=well.WI0(res), q=np.array([qf(s) for s in t]))
            bar.step(note=f"test S={S:g} C={C:g} {name}")
    print("done")
