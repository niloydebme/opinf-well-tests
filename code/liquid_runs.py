"""
Liquid runs of Sec. 4.1. Training and validation runs of the lifted model at the reference
permeability k_ref = 20 mD and gamma = 1e-3, with the full lifted states, and the BHP of the
pressure-form model for the 18 reference tests (k = 20 and 100 mD, three values of gamma each).
Writes data/runs/.
"""
import time
import numpy as np
import fom
from fom import simulate, schedule, times_with_changes, log_times
from lifted import lifted_K, simulate_lifted, w_input
from progress import Progress
from paths import RUNS as OUT

PHI, CT, MU, B, H, RW, P_INIT, S, C = 0.18, 12e-6, 1.2, 1.15, 150.0, 0.35, 4500.0, 2.0, 0.003
L_RES, K_REF, G_REF = 20000.0, 20.0, 1e-3

def make_case(k, gamma):
    e = fom.refined_axis(L_RES, L_RES/2, d_min=2.0, growth=1.25, d_max=500.0)
    g = fom.Grid(e, e, H)
    res = fom.Reservoir(g, k, PHI, CT, MU, P_INIT, gamma)
    return res, fom.Well(g.cell_at(L_RES/2, L_RES/2), RW, S, C, B)

# schedules at k_ref (rates STB/d, change times hr, end time hr)
TRAIN = {
    'tr_dd_1200':   ([1200.0], [], 1500.0),
    'tr_dd_300':    ([300.0], [], 1500.0),
    'tr_mr':        ([600.0, 1200.0, 0.0, 800.0], [5.0, 30.0, 200.0], 1500.0),
    'tr_bu':        ([1000.0, 0.0], [50.0], 1500.0),
}
VALID = {
    'va_mr':        ([900.0, 300.0, 0.0], [20.0, 400.0], 1500.0),
}
TESTS = {
    'DD':    ([800.0], [], 200.0),
    'DD-BU': ([800.0, 0.0], [100.0], 200.0),
    'MR-BU': ([800.0, 400.0, 1200.0, 0.0], [50.0, 100.0, 150.0], 250.0),
}
TEST_KG = [(20, 2e-4), (20, 5e-4), (20, 1e-3), (100, 5e-4), (100, 1e-3), (100, 2e-3)]

def nodes(tch, t_end, n=250):
    return times_with_changes(log_times(1e-3, t_end, n), tch, n_after=120, dt_min=1e-3)

if __name__ == "__main__":
    bar = Progress('liquid runs', len(TRAIN) + len(VALID) + len(TESTS) * len(TEST_KG))
    res, well = make_case(K_REF, G_REF)
    K, W = lifted_K(res, well)
    np.savez(OUT / "geometry.npz", W=W, n=res.grid.n, wc=well.cell)
    for name, (rates, tch, t_end) in {**TRAIN, **VALID}.items():
        t = nodes(tch, t_end); qf = schedule(rates, tch)
        t0 = time.time()
        o = simulate_lifted(K, t, lambda s: w_input(qf(s), G_REF, B, C))
        np.savez(OUT / f"{name}.npz", t=t, Z=o['Z'], w=np.array([w_input(qf(s), G_REF, B, C) for s in t]))
        print(f"  {name}: {len(t)} nodes, min z_w {o['z_w'].min():.3f}  [{time.time()-t0:.0f} s]", flush=True)
        bar.step(note=name)
    for name, (rates, tch, t_end) in TESTS.items():
        t = nodes(tch, t_end); qf = schedule(rates, tch)
        for k, g in TEST_KG:
            r2, w2 = make_case(k, g)
            pw = simulate(r2, w2, t, qf)['p_w']
            np.savez(OUT / f"te_{name}_k{k}_g{g:.0e}.npz", t=t, p_w=pw, k=k, gamma=g,
                     q=np.array([qf(s) for s in t]))
            bar.step(note=f"test {name} k={k} gamma={g:.0e}")
    print("done")
