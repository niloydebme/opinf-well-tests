"""
Inversion of the liquid tests with the parametric ROM (Sec. 5.2).
1. Least squares for (ln k, ln gamma, S, ln C) on the 18 reference tests, without noise and with
   1 psi noise, from the starts k = 10, 40 and 160 mD, gamma = 1e-4, S = 0 and C = 0.005, keeping
   the best of the three.
2. Adaptive Metropolis posteriors for the three tests at k = 20 mD and gamma = 5e-4, with 3 chains
   per test of 8000 steps from over-dispersed starts around the least-squares fit, of which the
   first 2000 are discarded. Split R-hat and effective sample size per parameter.
3. Check of each posterior with the full model: 100 pooled samples per test are run with the
   pressure-form FOM, and the ROM error, the importance weights with the FOM likelihood, their
   effective sample size and the shifts of the mean and standard deviation are stored.
Writes data/results/liquid_inversion_lm.json, liquid_inversion_mcmc.json,
liquid_inversion_posteriors.npz and liquid_inversion_reweight.json.
Usage: python liquid_inversion.py [ls] [mcmc] [rw]   (no argument: all)
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, json, glob, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from multiprocessing import Pool
from liquid_rom import ForwardROM
from paths import RUNS as DAT, RESULTS

LO = np.array([np.log(1.0), np.log(1e-6), 0.0, np.log(1e-4)])
HI = np.array([np.log(1000.0), np.log(1e-2), 30.0, np.log(0.05)])
K_STARTS = [10.0, 40.0, 160.0]
SIG = 1.0
N_ITER, N_BURN, N_CH = 8000, 2000, 3
N_RW = 100
_ROM = None


def rom():
    global _ROM
    if _ROM is None:
        _ROM = ForwardROM()
    return _ROM


def unpack(x):
    return np.exp(x[0]), np.exp(x[1]), x[2], np.exp(x[3])


def model(x, d):
    k, g, S, C = unpack(x)
    return rom().bhp(k, g, S, C, d['t'], d['q'])


def fit_uninf(d, y):
    best = None
    for k0 in K_STARTS:
        x0 = np.clip([np.log(k0), np.log(1e-4), 0.0, np.log(0.005)], LO + 1e-6, HI - 1e-6)

        def resid(x):
            p = model(x, d)
            return np.where(np.isfinite(p), p - y, 1e4)
        sol = least_squares(resid, x0, bounds=(LO, HI), x_scale=[1, 1, 1, 1], diff_step=1e-6,
                            xtol=1e-12, ftol=1e-12, max_nfev=400)
        if best is None or sol.cost < best.cost:
            best = sol
    return best


# least squares
def run_ls():
    tests = sorted(glob.glob(str(DAT / "te_*.npz")))
    rng = np.random.default_rng(7)
    rows = []
    t0 = time.time()
    for f in tests:
        d = np.load(f); k, g = float(d['k']), float(d['gamma']); test = Path(f).stem.split('_')[1]
        for sig in [0.0, 1.0]:
            y = d['p_w'] + sig * rng.standard_normal(len(d['t']))
            rom().n_calls = 0; t1 = time.time()
            sol = fit_uninf(d, y)
            kh, gh, Sh, Ch = unpack(sol.x)
            J = sol.jac; rms = np.sqrt(2 * sol.cost / len(y))
            cov = np.linalg.pinv(J.T @ J) * max(rms, 1e-3) ** 2
            rows.append(dict(k=k, gamma=g, test=test, noise=sig, k_hat=kh, g_hat=gh, S_hat=Sh, C_hat=Ch,
                             rms=rms, sd_lnk=float(np.sqrt(cov[0, 0])), sd_lng=float(np.sqrt(cov[1, 1])),
                             calls=rom().n_calls, wall=time.time() - t1))
            print(f"  k={k:3.0f} g={g:.0e} {test:6s} noise={sig:.0f} | k {100*(kh-k)/k:+7.3f}%  g {100*(gh-g)/g:+6.2f}%"
                  f"  S {Sh-2:+6.3f}  C {100*(Ch-0.003)/0.003:+5.2f}%  rms {rms:.3f}  [{rom().n_calls} calls, {time.time()-t1:.0f} s]",
                  flush=True)
    json.dump(dict(rows=rows, k_starts=K_STARTS, total_s=time.time() - t0), open(RESULTS / "liquid_inversion_lm.json", "w"), indent=1)
    print(f"LS done {time.time()-t0:.0f} s", flush=True)


# adaptive Metropolis
def load_test(test):
    d = np.load(DAT / f"te_{test}_k20_g5e-04.npz")
    y = d['p_w'] + SIG * np.random.default_rng(11).standard_normal(len(d['t']))
    return d, y


def logp_fn(d, y):
    def logp(x):
        if np.any(x < LO) or np.any(x > HI):
            return -np.inf
        p = model(x, d)
        if not np.all(np.isfinite(p)):
            return -np.inf
        return -0.5 * np.sum((p - y) ** 2) / SIG ** 2
    return logp


def chain_job(args):
    test, c, x0, cov0 = args
    d, y = load_test(test)
    logp = logp_fn(d, y)
    rng = np.random.default_rng(100 + c)
    dim = len(x0); x = np.array(x0, float); lp = logp(x)
    ch = np.empty((N_ITER, dim)); acc = 0
    cov = cov0.copy(); sd = 2.38 ** 2 / dim
    t0 = time.time()
    for i in range(N_ITER):
        if i >= 500 and i % 100 == 0:
            cov = np.cov(ch[i // 2:i].T) + 1e-10 * np.eye(dim)
        yv = rng.multivariate_normal(x, sd * cov)
        ly = logp(yv)
        if np.log(rng.random()) < ly - lp:
            x, lp = yv, ly; acc += 1
        ch[i] = x
    return test, c, ch, acc / N_ITER, time.time() - t0


def rhat_ess(chains):
    """Split R-hat (Gelman et al. 2013) and a pooled ESS from the initial positive sequence."""
    m, n, dim = chains.shape
    h = n // 2
    sp = np.concatenate([chains[:, :h], chains[:, h:2 * h]], axis=0)
    M, N = sp.shape[0], sp.shape[1]
    out = []
    for j in range(dim):
        x = sp[:, :, j]
        W = x.var(axis=1, ddof=1).mean(); B = N * x.mean(axis=1).var(ddof=1)
        var = (N - 1) / N * W + B / N
        rh = np.sqrt(var / W)
        # ESS: average autocorrelation over the split chains, Geyer initial positive sequence
        xc = x - x.mean(axis=1, keepdims=True)
        ac = np.zeros(N)
        for row in xc:
            f = np.fft.rfft(row, 2 * N); a = np.fft.irfft(f * np.conj(f))[:N]; ac += a / a[0]
        ac /= M
        rho = 1 - (W - ac * W) / var
        s, t = 0.0, 1
        while t + 1 < N and rho[t] + rho[t + 1] > 0:
            s += rho[t] + rho[t + 1]; t += 2
        out.append((float(rh), float(M * N / (1 + 2 * s))))
    return out


def run_mcmc():
    jobs = []
    starts = {}
    for test in ['DD', 'DD-BU', 'MR-BU']:
        d, y = load_test(test)
        sol = fit_uninf(d, y)
        cov0 = np.linalg.pinv(sol.jac.T @ sol.jac) * SIG ** 2 + 1e-8 * np.eye(4)
        L = np.linalg.cholesky(cov0)
        rng = np.random.default_rng(5)
        starts[test] = sol.x.tolist()
        for c in range(N_CH):
            x0 = np.clip(sol.x + 3.0 * L @ rng.standard_normal(4), LO + 1e-6, HI - 1e-6)
            jobs.append((test, c, x0, cov0))
        print(f"  {test}: start {np.round(unpack(sol.x), 6)}", flush=True)
    with Pool(len(jobs)) as pool:
        res = pool.map(chain_job, jobs)
    out, post = {}, {}
    for test in ['DD', 'DD-BU', 'MR-BU']:
        R = sorted([r for r in res if r[0] == test], key=lambda r: r[1])
        ch = np.stack([r[2][N_BURN:] for r in R])
        post[test.replace('-', '_')] = ch.reshape(-1, 4)
        post[test.replace('-', '_') + '_chains'] = ch
        P = np.column_stack([np.exp(ch[..., 0]).ravel(), np.exp(ch[..., 1]).ravel()])
        q = lambda v: np.percentile(v, [2.5, 50, 97.5]).tolist()
        rh = rhat_ess(ch)
        out[test] = dict(acc=[r[3] for r in R], sec=[r[4] for r in R], ls_start=starts[test],
                         k_ci=q(P[:, 0]), g_ci=q(P[:, 1]), S_ci=q(ch[..., 2].ravel()), C_ci=q(np.exp(ch[..., 3]).ravel()),
                         corr_lnk_lng=float(np.corrcoef(ch[..., 0].ravel(), ch[..., 1].ravel())[0, 1]),
                         rhat=[a for a, _ in rh], ess=[b for _, b in rh])
        print(f"  {test}: k {np.round(out[test]['k_ci'], 3)}  g {np.round(np.array(out[test]['g_ci'])*1e4, 3)}e-4  "
              f"corr {out[test]['corr_lnk_lng']:.3f}  R-hat {np.round(out[test]['rhat'], 3)}  ESS {np.round(out[test]['ess'])}", flush=True)
    np.savez(RESULTS / "liquid_inversion_posteriors.npz", **post)
    json.dump(out, open(RESULTS / "liquid_inversion_mcmc.json", "w"), indent=1)


# check with the full model
def fom_job(args):
    test, i, x = args
    import fom
    from liquid_runs import make_case, TESTS, nodes, B, RW
    rates, tch, t_end = TESTS[test]
    t = nodes(tch, t_end); qf = fom.schedule(rates, tch)
    k, g, S, C = unpack(x)
    res, well = make_case(k, g)
    well = fom.Well(well.cell, RW, S, C, B)
    t0 = time.time()
    try:
        pw = fom.simulate(res, well, t, qf)['p_w']
    except Exception as e:
        return test, i, None, str(e), time.time() - t0
    return test, i, pw, None, time.time() - t0


def run_reweight():
    z = np.load(RESULTS / "liquid_inversion_posteriors.npz")
    jobs, samp = [], {}
    for test in ['DD', 'DD-BU', 'MR-BU']:
        X = z[test.replace('-', '_')]
        idx = np.random.default_rng(3).choice(len(X), N_RW, replace=False)
        samp[test] = X[idx]
        jobs += [(test, i, X[j]) for i, j in enumerate(idx)]
    t0 = time.time()
    with Pool(12) as pool:
        res = pool.map(fom_job, jobs, chunksize=1)
    print(f"  {len(jobs)} FOM runs in {time.time()-t0:.0f} s", flush=True)
    out = {}
    for test in ['DD', 'DD-BU', 'MR-BU']:
        d, y = load_test(test)
        X = samp[test]; R = sorted([r for r in res if r[0] == test], key=lambda r: r[1])
        llf, llr, err, wall, fail = [], [], [], [], 0
        for (_, i, pw, e, w), x in zip(R, X):
            pr = model(x, d)
            if pw is None or not np.all(np.isfinite(pw)):
                fail += 1; llf.append(-np.inf); llr.append(-0.5 * np.sum((pr - y) ** 2)); err.append(np.inf); continue
            llf.append(-0.5 * np.sum((pw - y) ** 2) / SIG ** 2)
            llr.append(-0.5 * np.sum((pr - y) ** 2) / SIG ** 2)
            err.append(float(np.max(np.abs(pr - pw)))); wall.append(w)
        lw = np.array(llf) - np.array(llr); lw -= np.max(lw)
        w = np.exp(lw); w /= w.sum()
        ess = 1.0 / np.sum(w ** 2)
        P = np.column_stack([X[:, 0], X[:, 1], X[:, 2], X[:, 3]])
        m0, s0 = P.mean(0), P.std(0)
        m1 = (w[:, None] * P).sum(0); s1 = np.sqrt((w[:, None] * (P - m1) ** 2).sum(0))
        e = np.array([v for v in err if np.isfinite(v)])
        out[test] = dict(n=N_RW, failed=fail, ess=float(ess), err_median=float(np.median(e)), err_max=float(e.max()),
                         shift_over_sd=((m1 - m0) / s1).tolist(), sd_ratio=(s0 / s1).tolist(),
                         mean_rom=m0.tolist(), mean_rw=m1.tolist(), sd_rom=s0.tolist(), sd_rw=s1.tolist(),
                         fom_wall_median=float(np.median(wall)) if wall else None)
        print(f"  {test}: ROM err median {np.median(e):.3f} max {e.max():.3f} psi | ESS {ess:.1f}/{N_RW} | "
              f"shift/sd {np.round(out[test]['shift_over_sd'], 3)} | sd ratio {np.round(out[test]['sd_ratio'], 3)}", flush=True)
    json.dump(out, open(RESULTS / "liquid_inversion_reweight.json", "w"), indent=1)


if __name__ == "__main__":
    what = sys.argv[1:] or ['ls', 'mcmc', 'rw']
    if 'ls' in what:
        run_ls()
    if 'mcmc' in what:
        run_mcmc()
    if 'rw' in what:
        run_reweight()
    print("done", flush=True)
