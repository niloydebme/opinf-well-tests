"""
Heterogeneous liquid case (Secs. 4.1 and 5.2). The permeability is k f(x), with f a log-normal
field with a Gaussian covariance (correlation length 400 ft, sigma_lnk = 0.8, geometric mean 1) and
k its level. K stays proportional to k, and S and C enter through theta = (WI_ref, WI_ref / C) with
WI_ref at k_ref f(x_w). The script draws the field, runs the lifted training runs at six (S, C) and a
validation run, fits the parametric ROM, runs the pressure-form tests and inverts them by least
squares. Writes data/results/liquid_heterogeneous.json and liquid_heterogeneous_field.npz.
"""
import json, time, glob
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import fom
from fom import simulate, schedule
from lifted import lifted_K, simulate_lifted, w_input, lifted_rhs
from opinf import pod_basis, reduce, fit_param
from progress import Progress
from liquid_runs import PHI, CT, MU, B, H, RW, P_INIT, L_RES, K_REF, G_REF, TRAIN, VALID, TESTS, nodes
from paths import RUNS as DAT, RESULTS

ELL, SIG, SEED = 400.0, 0.8, 3
DESIGN = [(0.0, 0.001), (0.0, 0.01), (2.0, 0.003), (6.0, 0.003), (12.0, 0.001), (12.0, 0.01)]
SCHED = ['tr_dd_1200', 'tr_mr']
VA_SC = (8.0, 0.002)
TEST_KG = [(20.0, 5e-4), (20.0, 1e-3), (100.0, 2e-3)]
OFF = [(4.0, 0.002), (9.0, 0.006)]

def grid():
    e = fom.refined_axis(L_RES, L_RES / 2, d_min=2.0, growth=1.25, d_max=500.0)
    return fom.Grid(e, e, H)

def field(g):
    f_file = RESULTS / "liquid_heterogeneous_field.npz"
    if f_file.exists():
        return np.load(f_file)['f']
    rng = np.random.default_rng(SEED)
    X, Y = np.meshgrid(g.xc, g.yc); X, Y = X.ravel(), Y.ravel()
    M = 800
    w = rng.standard_normal((M, 2)) / ELL               # spectral samples of the Gaussian covariance
    ph = rng.uniform(0, 2 * np.pi, M)
    gfield = np.sqrt(2.0 / M) * np.cos(np.outer(X, w[:, 0]) + np.outer(Y, w[:, 1]) + ph).sum(axis=1)
    lnf = SIG * gfield
    lnf -= np.mean(lnf)
    f = np.exp(lnf)
    np.savez(f_file, f=f)
    return f

G = grid(); F = field(G)
WC = G.cell_at(L_RES / 2, L_RES / 2)
X, Y = np.meshgrid(G.xc - L_RES / 2, G.yc - L_RES / 2)
near = np.sqrt(X ** 2 + Y ** 2).ravel() < 300
F_NEAR = float(np.exp(np.mean(np.log(F[near]))))
RATE_SCALE = min(1.0, F_NEAR)                          # keeps the drawdown physical in tight rock

def make_case(k, gamma, S, C):
    res = fom.Reservoir(G, k * F, PHI, CT, MU, P_INIT, gamma)
    return res, fom.Well(WC, RW, S, C, B)

def theta(S, C):
    res, well = make_case(K_REF, G_REF, S, C)
    wi = well.WI0(res)
    return np.array([wi, wi / C])

def scaled(rates, S=2.0):
    return [q * RATE_SCALE * min(1.0, 9.0 / (7.0 + S)) for q in rates]

if __name__ == "__main__":
    print(f"  field: f at well {F[WC]:.2f}, geometric mean within 300 ft {F_NEAR:.2f}, "
          f"range {F.min():.2f}..{F.max():.2f}; rate scale {RATE_SCALE:.2f}", flush=True)
    n_steps = len(DESIGN) * len(SCHED) + 1 + 1 + len(TEST_KG) * 3 + len(OFF) * 2 + 1 + 2 * (len(TEST_KG) * 3 + len(OFF) * 2) + 1
    bar = Progress('heterogeneous liquid case', n_steps)

    # lifted training and validation runs
    runs = []
    for S, C in DESIGN + [VA_SC]:
        res, well = make_case(K_REF, G_REF, S, C); K, _ = lifted_K(res, well)
        names = SCHED if (S, C) != VA_SC else ['va_mr']
        for name in names:
            f_out = DAT / f"het_S{S:g}_C{C:g}_{name}.npz"
            if not f_out.exists():
                rates, tch, t_end = (TRAIN if name in TRAIN else VALID)[name]
                rates = scaled(rates, S)
                t = nodes(tch, t_end); qf = schedule(rates, tch)
                o = simulate_lifted(K, t, lambda s: w_input(qf(s), G_REF, B, C))
                np.savez(f_out, t=t, Z=o['Z'], w=np.array([w_input(qf(s), G_REF, B, C) for s in t]), S=S, C=C)
            d = np.load(f_out)
            print(f"  lifted run S={S:g} C={C:g} {name}: min z_w {d['Z'][-1].min():.3f}", flush=True)
            if (S, C) == VA_SC:
                va = d
            else:
                runs.append((d, S, C))
            bar.step(note=f"lifted S={S:g} C={C:g} {name}")

    # re-projected parametric ROM, r chosen on the validation run
    n = G.n
    Za = [d['Z'] for d, _, _ in runs]
    Ks = {}
    def Kof(S, C):
        if (S, C) not in Ks: Ks[(S, C)] = lifted_K(*make_case(K_REF, G_REF, S, C))[0]
        return Ks[(S, C)]
    def valid_err(prom):
        rom = prom.at(theta(*VA_SC))
        Zh = rom.simulate(va['t'], lambda s: va['w'][min(np.searchsorted(va['t'], s - 1e-12), len(va['t']) - 1)])
        if Zh is None: return np.inf
        pw = np.log1p(np.clip(Zh[-1], -0.999, None)); pt = np.log1p(va['Z'][-1])
        return np.max(np.abs(pw - pt)) / np.max(np.abs(pt))
    rng = np.random.default_rng(0)
    best = (np.inf,)
    for r in (14, 18, 24):
        V, _ = pod_basis(Za, r, n)
        Vb = np.zeros((n + 1, r + 1)); Vb[:n, :r] = V; Vb[n, r] = 1.0
        Zh = [reduce(d['Z'], V) for d, _, _ in runs]
        sd = np.std(np.hstack(Zh), axis=1, keepdims=True)
        Zs, dZ, ts, ws, TH = [], [], [], [], []
        for (d, S, C), z in zip(runs, Zh):
            for zz in (z, z + 0.1 * sd * rng.standard_normal(z.shape)):
                Zs.append(zz); dZ.append(Vb.T @ lifted_rhs(Kof(S, C), Vb @ zz, d['w']))
                ts.append(d['t']); ws.append(d['w']); TH.append(theta(S, C))
        prom = fit_param(Zs, ts, ws, TH, theta(2.0, 0.003), 1e-14, 1e-14, 0.0, dZ_list=dZ)
        e = valid_err(prom)
        print(f"  ROM r={r}: validation error at (S, C) = (8, 0.002): {e:.2e}", flush=True)
        if e < best[0]: best = (e, r, prom)
        if e < 1e-4: break
    e_va, r_sel, prom = best
    rres, rwell = make_case(K_REF, G_REF, 2.0, 0.003)
    gi, gj = WC % G.nx, WC // G.nx
    np.savez(DAT / "het_rom.npz", As=np.array(prom.As), Hs=np.array(prom.Hs), theta_ref=prom.theta_ref,
             ln_r0_rw=np.log(0.14 * np.sqrt(G.dx[gi] ** 2 + G.dy[gj] ** 2) / RW), k_ref=K_REF, h=H, B=B,
             p_init=P_INIT, f_wc=F[WC], r=r_sel)
    bar.step(note=f"ROM r={r_sel}")

    # pressure-form FOM tests
    cases = [(k, g, 2.0, 0.003, name) for k, g in TEST_KG for name in TESTS] + \
            [(50.0, 1e-3, S, C, name) for S, C in OFF for name in ['DD-BU', 'MR-BU']]
    for k, g, S, C, name in cases:
        f_out = DAT / f"het_test_{name}_k{k:g}_g{g:.0e}_S{S:g}_C{C:g}.npz"
        if not f_out.exists():
            rates, tch, t_end = TESTS[name]; rates = scaled(rates)
            t = nodes(tch, t_end); qf = schedule(rates, tch)
            pw = simulate(*make_case(k, g, S, C), t, qf)['p_w']
            np.savez(f_out, t=t, p_w=pw, q=np.array([qf(s) for s in t]), k=k, gamma=g, S=S, C=C)
        bar.step(note=f"FOM test {name} k={k:g} g={g:.0e} S={S:g} C={C:g}")

    # ROM accuracy and inversion
    from liquid_rom import ForwardROM
    ROM = ForwardROM(DAT / "het_rom.npz")
    LO = np.array([np.log(1.0), np.log(1e-6), 0.0, np.log(1e-4)])
    HI = np.array([np.log(1000.0), np.log(1e-2), 30.0, np.log(0.05)])
    rows = []
    rng = np.random.default_rng(7)
    for f in sorted(glob.glob(str(DAT / "het_test_*.npz"))):
        d = np.load(f); k, g, S, C = (float(d[x]) for x in ('k', 'gamma', 'S', 'C'))
        t1 = time.time(); pw = ROM.bhp(k, g, S, C, d['t'], d['q']); trom = time.time() - t1
        acc = np.max(np.abs(pw - d['p_w'])) / np.max(P_INIT - d['p_w'])
        bar.step(note=f"accuracy {Path(f).stem}")
        row = dict(case=Path(f).stem, rom_error=acc, rom_seconds=trom)
        for sig in (0.0, 1.0):
            y = d['p_w'] + sig * rng.standard_normal(len(d['t']))
            bestf = None
            for fk in (1.0, 0.74, 1.35):
                x0 = np.clip([np.log(k * fk), np.log(1e-4), 0.0, np.log(0.005)], LO + 1e-6, HI - 1e-6)
                def resid(x):
                    p = ROM.bhp(np.exp(x[0]), np.exp(x[1]), x[2], np.exp(x[3]), d['t'], d['q'])
                    return np.where(np.isfinite(p), p - y, 1e4)
                sol = least_squares(resid, x0, bounds=(LO, HI), diff_step=1e-6, xtol=1e-12, ftol=1e-12, max_nfev=400)
                if bestf is None or sol.cost < bestf.cost: bestf = sol
            kh, gh, Sh, Ch = np.exp(bestf.x[0]), np.exp(bestf.x[1]), bestf.x[2], np.exp(bestf.x[3])
            row[f'fit_noise{sig:g}'] = dict(k=kh, gamma=gh, S=Sh, C=Ch)
            print(f"  {Path(f).stem:40s} ROM err {100*acc:5.3f}% | noise {sig:g}: k {100*(kh-k)/k:+6.2f}%  gamma {100*(gh-g)/g:+6.1f}%"
                  f"  S {Sh-S:+5.2f}  C {100*(Ch-C)/C:+5.1f}%", flush=True)
            bar.step(note=f"inversion {Path(f).stem} noise {sig:g}")
        rows.append(row)
    json.dump(dict(field=dict(ell=ELL, sigma=SIG, seed=SEED, f_wc=float(F[WC]), f_near=F_NEAR, rate_scale=RATE_SCALE),
                   rom=dict(r=int(r_sel), valid=float(e_va)), tests=rows),
              open(RESULTS / "liquid_heterogeneous.json", "w"), indent=1, default=float)
    bar.step(note="done")
    print("done")
