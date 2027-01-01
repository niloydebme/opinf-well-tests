"""
Wall-clock time of the pressure-form liquid model on the 24 tests of Sec. 4.1 (Fig. 7 and Table 1).
The BHP is compared with the stored run as a check. Writes data/results/liquid_fom_timing.json.
"""
import time, json, platform
import numpy as np
from fom import simulate, schedule
from progress import Progress
from paths import RUNS, RESULTS
from liquid_runs import make_case, TESTS, TEST_KG, nodes
from liquid_param_runs import make_case_sc, OFF, TEST_NAMES, K_TEST, G_TEST

jobs = [(f"te_{n}_k{k}_g{g:.0e}", n, lambda k=k, g=g: make_case(k, g)) for n in TESTS for k, g in TEST_KG]
jobs += [(f"pt_S{S:g}_C{C:g}_{n}", n, lambda S=S, C=C: make_case_sc(K_TEST, G_TEST, S, C)) for S, C in OFF for n in TEST_NAMES]

if __name__ == "__main__":
    bar = Progress('Liquid FOM timing', len(jobs))
    rows = []
    for name, sched, mk in jobs:
        rates, tch, t_end = TESTS[sched]
        t = nodes(tch, t_end); qf = schedule(rates, tch)
        res, well = mk()
        t0 = time.perf_counter()
        pw = simulate(res, well, t, qf)['p_w']
        sec = time.perf_counter() - t0
        ref = np.load(RUNS / f"{name}.npz")['p_w']
        rows.append({"case": name, "sec": sec, "nodes": len(t), "cells": res.grid.n,
                     "max_diff_psi": float(np.abs(pw - ref).max())})
        print(f"  {name}: {sec:.1f} s, {len(t)} nodes, diff {rows[-1]['max_diff_psi']:.1e} psi", flush=True)
        bar.step(note=f"{name} {sec:.0f} s")
    s = np.array([r['sec'] for r in rows])
    out = {"machine": platform.processor(), "min": s.min(), "median": float(np.median(s)), "max": s.max(), "runs": rows}
    json.dump(out, open(RESULTS / "liquid_fom_timing.json", "w"), indent=1)
    print(f"done: {s.min():.1f}-{s.max():.1f} s, median {np.median(s):.1f} s")
