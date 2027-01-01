"""
The parametric liquid ROM (Sec. 5.2) and its use as the forward model of the inversion.

build() fits the r = 14 re-projected parametric ROM on all design runs and saves its operators to
data/runs/param_rom_r14.npz. ForwardROM maps (k, gamma, S, C) and a rate schedule to the BHP by

    t_ref = t k / k_ref,  w_ref = gamma q B / C * k_ref / k,
    theta = (WI_ref(S), WI_ref(S) / C),  p_w = p_i + ln(1 + z_w) / gamma,

with WI_ref(S) the Peaceman index at k_ref.
"""
import glob
import numpy as np
from opinf import ParamROM, pod_basis, reduce, fit_param
import fom
from paths import RUNS as DAT

ROM_FILE = DAT / "param_rom_r14.npz"


def build(r=14, eps=0.1, seed=0):
    from liquid_runs import TRAIN, K_REF, G_REF, B
    from liquid_param_runs import make_case_sc
    from lifted import lifted_K, lifted_rhs
    n = int(np.load(DAT / "geometry.npz")['n'])
    runs = [(np.load(DAT / f"{k}.npz"), 2.0, 0.003) for k in TRAIN]
    for f in sorted(glob.glob(str(DAT / "pd_*.npz"))):
        d = np.load(f); runs.append((d, float(d['S']), float(d['C'])))
    res0, well0 = make_case_sc(K_REF, G_REF, 2.0, 0.003)
    g = res0.grid; i, j = well0.cell % g.nx, well0.cell // g.nx
    ln_r0_rw = np.log(0.14 * np.sqrt(g.dx[i] ** 2 + g.dy[j] ** 2) / well0.rw)
    wi = lambda S: fom.ALPHA * 2 * np.pi * K_REF * g.h / (ln_r0_rw + S)
    th = lambda S, C: np.array([wi(S), wi(S) / C])
    V, _ = pod_basis([x['Z'] for x, _, _ in runs], r, n)
    Vb = np.zeros((n + 1, r + 1)); Vb[:n, :r] = V; Vb[n, r] = 1.0
    Zh = [reduce(x['Z'], V) for x, _, _ in runs]
    sd = np.std(np.hstack(Zh), axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    Zs, dZ, ts, ws, TH = [], [], [], [], []
    for (x, S, C), z in zip(runs, Zh):
        res, well = make_case_sc(K_REF, G_REF, S, C); K, _ = lifted_K(res, well)
        for zz in (z, z + eps * sd * rng.standard_normal(z.shape)):
            Zs.append(zz); dZ.append(Vb.T @ lifted_rhs(K, Vb @ zz, x['w']))
            ts.append(x['t']); ws.append(x['w']); TH.append(th(S, C))
    prom = fit_param(Zs, ts, ws, TH, th(2.0, 0.003), 1e-14, 1e-14, 0.0, dZ_list=dZ)
    np.savez(ROM_FILE, As=np.array(prom.As), Hs=np.array(prom.Hs), theta_ref=prom.theta_ref,
             ln_r0_rw=ln_r0_rw, k_ref=K_REF, h=g.h, B=B, p_init=res0.p_init)
    print("saved", ROM_FILE)


class ForwardROM:
    def __init__(self, path=ROM_FILE):
        d = np.load(path)
        self.prom = ParamROM(list(d['As']), list(d['Hs']), d['theta_ref'])
        self.ln_r0_rw, self.k_ref, self.h = float(d['ln_r0_rw']), float(d['k_ref']), float(d['h'])
        self.B, self.p_init = float(d['B']), float(d['p_init'])
        self.f_wc = float(d['f_wc']) if 'f_wc' in d.files else 1.0   # permeability multiplier of the well cell
        self.n_calls = 0

    def theta(self, S, C):
        wi = fom.ALPHA * 2 * np.pi * self.k_ref * self.f_wc * self.h / (self.ln_r0_rw + S)
        return np.array([wi, wi / C])

    def bhp(self, k, gamma, S, C, t_hr, q_STBd):
        """BHP (psia) at t_hr for the piecewise-constant rates q_STBd (value at each node)."""
        self.n_calls += 1
        t_ref = np.asarray(t_hr) * k / self.k_ref
        w_ref = gamma * np.asarray(q_STBd) * self.B / C * self.k_ref / k
        rom = self.prom.at(self.theta(S, C))
        Zh = rom.simulate(t_ref, lambda s: w_ref[min(np.searchsorted(t_ref, s - 1e-12), len(t_ref) - 1)])
        if Zh is None:
            return np.full(len(t_ref), np.nan)
        zw = np.clip(Zh[-1], -0.999999, None)
        return self.p_init + np.log1p(zw) / gamma


if __name__ == "__main__":
    build()
    f = ForwardROM()
    d = np.load(DAT / "te_MR-BU_k20_g1e-03.npz")
    import time; t0 = time.time()
    pw = f.bhp(20.0, 1e-3, 2.0, 0.003, d['t'], d['q'])
    print(f"check MR-BU k20 g1e-3: max err {np.max(abs(pw - d['p_w'])):.2f} psi  [{time.time()-t0:.2f} s]")
