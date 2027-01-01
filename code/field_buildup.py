"""
Field buildup (Sec. 6): the geopressured offshore Texas gas well of Kikani and Pedrosa (1991),
Table 3, after 1584 hr at 18,096 Mscf/d, with a 3 hr buildup of 36 points.

The model is the gas simulator with the published rock and fluid data (gas-filled porosity
phi (1 - Sw), c_f = 8e-6 1/psi, gas gravity 0.67 at 282 F), infinite acting. The measured pressures
lie about 400 psi below the tabulated initial pressure, so the reservoir pressure p* at the start of
the model is fitted with k, the total skin S' (one rate, so S and D cannot be separated), the
wellbore volume and gamma. A field ROM, parametric in all five through known scalars, is used for the
inversion, and the fit is checked with one FOM run. A profile in gamma shows how well the test
constrains stress sensitivity. Writes data/results/field_buildup.json.
"""
import json, time
import numpy as np
from scipy.optimize import least_squares
import fom
from gaspvt import GasPVT
from gasfom import GasModel
from gaslift import LiftedGas, poly_y, param_fit, param_galerkin
from progress import Progress

from paths import RUNS as DATA, RESULTS, FIELD
CACHE = DATA / "field_cache"; CACHE.mkdir(exist_ok=True)
d = np.loadtxt(FIELD / "kikani1991_table3_buildup.csv", delimiter=",", skiprows=4)
T_OBS, P_OBS = d[:, 0], d[:, 2]
TP, Q = 1584.0, 18096.45
PHI, SW, H, RW, CF, GG, T_F, P_TAB = 0.228, 0.168, 126.0, 0.4167, 8e-6, 0.67, 282.0, 12020.0
L_RES, K_REF, RS, Y_LO = 100000.0, 78.0, (14, 20), -0.05
LAMS = [(1e-10, 1e-8, 1e-6), (1e-9, 1e-7, 1e-5), (1e-8, 1e-6, 1e-4)]
BOX = dict(k=(20.0, 300.0), S=(0.0, 80.0), Vw=(5.0, 3000.0), gamma=(0.0, 1.5e-3), pstar=(11450.0, 12100.0))
PVT = GasPVT(GG, T_F, p_max=15000)
e = fom.refined_axis(L_RES, L_RES / 2, d_min=2.0, growth=1.25, d_max=2000.0)
GRID = fom.Grid(e, e, H)
T_SIM = np.r_[fom.log_times(1e-3, TP, 120), T_OBS]
QF = fom.schedule([Q, 0.0], [TP])
IOBS = np.arange(len(T_SIM) - len(T_OBS), len(T_SIM))


def build(c):
    res = fom.Reservoir(GRID, c['k'], PHI * (1 - SW), 1.0, 1.0, c['pstar'])
    well = fom.Well(GRID.cell_at(L_RES / 2, L_RES / 2), RW, c['S'], 0.0, 1.0)
    return GasModel(res, well, PVT, c['pstar'], gamma=c['gamma'], cf=CF, D=0.0, Vw_ft3=c['Vw'])


def sample(rng):
    """Random case in the box, kept only if the test is plausible: a rough drawdown estimate
    (semilog slope 6 psi/cycle at 78 md, 7 cycles plus 0.87 S) of at most 1000 psi, and a
    permeability loss of at most a factor e over that drawdown."""
    lg_ = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    while True:
        c = dict(k=lg_(*BOX['k']), S=float(rng.uniform(*BOX['S'])), Vw=lg_(*BOX['Vw']),
                 gamma=float(rng.uniform(*BOX['gamma'])), pstar=float(rng.uniform(*BOX['pstar'])))
        dp = 6.0 * 78.0 / c['k'] * (7.0 + 0.87 * c['S'])
        if dp <= 1000.0 and c['gamma'] * dp <= 1.0:
            return c


def fom_run(c, tag, keep):
    fn = CACHE / f"{tag}.npz"
    if fn.exists():
        z = np.load(fn)
        r = dict(p_w=z['p_w'], sec=float(z['sec']))
        if keep:
            r['p'] = z['p'].astype(float)
        return r
    t0 = time.time()
    r = build(c).simulate(T_SIM, QF, keep_states=keep)
    r['sec'] = time.time() - t0
    np.savez(fn, p_w=r['p_w'], sec=r['sec'], **({'p': r['p'].astype(np.float32)} if keep else {}))
    return r


def blocks_for(V, tr, y_lo, rng):
    B = []
    for c, lg, Y in tr:
        s = (c['k'] / K_REF) / lg.a_i
        c3, _ = poly_y(lg, y_lo, 3)
        Yh = V.T @ Y
        sc = np.abs(Yh).max(axis=1, keepdims=True)
        # queries: projected states, perturbed states, and states scaled up towards y_lo so that
        # the quadratic and cubic terms are seen (field drawdowns change y by under 1.5%)
        amax = max(1.0, 0.8 * y_lo / (V @ Yh).min())
        for amp, scale in ((0.0, 1.0), (0.05, 1.0), (0.0, np.sqrt(amax)), (0.0, amax)):
            Qy = scale * Yh + (amp * sc * rng.standard_normal(Yh.shape) if amp else 0)
            B.append((Qy, V.T @ lg.interior_rhs(V @ Qy), s, c3))
    return B


def main():
    rng = np.random.default_rng(21)
    train = [sample(rng) for _ in range(14)]
    val = [sample(rng) for _ in range(3)]
    bar = Progress("field buildup", len(train) + len(val) + 6)
    tr = []
    for i, c in enumerate(train):
        r = fom_run(c, f"train{i}", True)
        lg = LiftedGas(build(c))
        tr.append((c, lg, lg.lift(r['p'])[0]))
        bar.step()
    vr = []
    for i, c in enumerate(val):
        vr.append((c, fom_run(c, f"val{i}", False)))
        bar.step()
    # the field drawdowns change the mass variable by under 1.5%, so the potential polynomial is
    # fitted on a fixed range y in [-0.05, 0] (a fit on the tiny sampled range is ill-conditioned)
    y_lo = Y_LO
    U = np.linalg.svd(np.hstack([Y for _, _, Y in tr]), full_matrices=False)[0]
    out = dict(train=train, val=val, y_lo=float(y_lo), val_err={})

    def verr(prom):
        errs = []
        for c, r in vr:
            s = prom.at(LiftedGas(build(c)), c['k']).simulate(T_SIM, QF)
            errs.append(np.inf if s is None else float(np.max(np.abs(s['p_w'] - r['p_w']))))
        return errs

    best, best_e = None, np.inf
    for R in RS:
        V = U[:, :R]
        B = blocks_for(V, tr, y_lo, np.random.default_rng(1))
        out['val_err'][f'r{R}_galerkin'] = verr(param_galerkin(tr[0][1], tr[0][0]['k'], V, K_REF, y_lo))
        for j, lam in enumerate(LAMS):
            prom = param_fit(V, B, K_REF, y_lo, 3, lam)
            e = verr(prom)
            out['val_err'][f'r{R}_l{j}'] = e
            if np.isfinite(max(e)) and max(e) < best_e:
                best, best_e, out['r'], out['lam'] = prom, max(e), R, j
    print('field ROM val err (psi)', json.dumps(out['val_err']), 'chosen r', out['r'], 'lam', out['lam'], flush=True)
    bar.step()

    def unpack(x):
        return dict(k=float(np.exp(x[0])), S=x[1], Vw=float(np.exp(x[2])), gamma=x[3] * 1e-4, pstar=x[4])

    def rom_bhp(c):
        s = best.at(LiftedGas(build(c)), c['k']).simulate(T_SIM, QF)
        return None if s is None else s['p_w'][IOBS]

    def resid(x, gamma_fixed=None):
        c = unpack(x if gamma_fixed is None else np.r_[x[:3], gamma_fixed * 1e4, x[3]])
        p = rom_bhp(c)
        return np.full(len(P_OBS), 1e3) if p is None else p - P_OBS

    lo = [np.log(BOX['k'][0]), BOX['S'][0], np.log(BOX['Vw'][0]), 0.0, BOX['pstar'][0]]
    hi = [np.log(BOX['k'][1]), BOX['S'][1], np.log(BOX['Vw'][1]), BOX['gamma'][1] * 1e4, BOX['pstar'][1]]
    fits = []
    for x0 in ([np.log(78.0), 10.0, np.log(200.0), 2.0, 11650.0], [np.log(40.0), 30.0, np.log(50.0), 8.0, 11700.0],
               [np.log(150.0), 60.0, np.log(800.0), 0.5, 11630.0]):
        t0 = time.time()
        sol = least_squares(resid, x0, bounds=(lo, hi), diff_step=1e-4, x_scale=[0.2, 2, 0.3, 0.3, 10], max_nfev=300)
        J = sol.jac
        try:
            sd = np.sqrt(np.diag(np.linalg.inv(J.T @ J)) * np.mean(sol.fun ** 2))
        except np.linalg.LinAlgError:
            sd = np.full(5, np.nan)
        fits.append(dict(x0=list(map(float, x0)), est=unpack(sol.x), rms=float(np.sqrt(np.mean(sol.fun ** 2))),
                         sd=dict(lnk=float(sd[0]), S=float(sd[1]), lnVw=float(sd[2]), gamma=float(sd[3] * 1e-4), pstar=float(sd[4])),
                         nfev=int(sol.nfev), sec=time.time() - t0))
        print('fit', json.dumps(fits[-1], default=float), flush=True)
    bar.step()
    out['fits'] = fits
    fb = min(fits, key=lambda f: f['rms'])
    # gamma profile: refit k, S, Vw, p* at fixed gamma
    prof = []
    xb = [np.log(fb['est']['k']), fb['est']['S'], np.log(fb['est']['Vw']), fb['est']['pstar']]
    for g in [0.0, 1e-4, 2e-4, 4e-4, 6e-4, 8e-4, 1e-3, 1.25e-3, 1.5e-3]:
        sol = least_squares(lambda x: resid(x, g), xb, bounds=([lo[0], lo[1], lo[2], lo[4]], [hi[0], hi[1], hi[2], hi[4]]),
                            diff_step=1e-4, x_scale=[0.2, 2, 0.3, 10], max_nfev=200)
        est = unpack(np.r_[sol.x[:3], g * 1e4, sol.x[3]])
        prof.append(dict(gamma=g, est=est, rms=float(np.sqrt(np.mean(sol.fun ** 2)))))
        print('profile', g, round(prof[-1]['rms'], 3), {k: round(v, 3) for k, v in est.items()}, flush=True)
    out['profile'] = prof
    bar.step()
    # FOM check at the best fit and at gamma = 0
    chk = {}
    for name, est in (('best', fb['est']), ('gamma0', prof[0]['est'])):
        t0 = time.time()
        r = build(est).simulate(T_SIM, QF)
        p_rom = rom_bhp(est)
        chk[name] = dict(rms_fom=float(np.sqrt(np.mean((r['p_w'][IOBS] - P_OBS) ** 2))),
                         max_rom_fom=float(np.max(np.abs(p_rom - r['p_w'][IOBS]))), fom_sec=time.time() - t0,
                         p_fom=r['p_w'][IOBS].tolist(), p_rom=p_rom.tolist(), pwf_shutin=float(r['p_w'][IOBS[0] - 1]))
        print('FOM check', name, {k: v for k, v in chk[name].items() if not k.startswith('p_')}, flush=True)
        bar.step()
    out['fom_check'] = chk
    # gamma_D in the liquid form gamma 141.2 q Bg mu / (k h) at p*, for comparison
    p_ = fb['est']['pstar']
    Bg = 5.02 * PVT.at('z', p_) * (T_F + 459.67) / p_ / 1000.0 * 1000.0   # rb/Mscf
    out['gammaD_liquid_form'] = float(fb['est']['gamma'] * 141.2 * Q * Bg * PVT.at('mu', p_) / (fb['est']['k'] * H))
    json.dump(out, open(RESULTS / "field_buildup.json", 'w'), indent=1, default=float)
    bar.step()


if __name__ == "__main__":
    main()
