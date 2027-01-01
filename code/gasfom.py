"""
Finite-volume simulator of single-well transients for a real gas (Sec. 2.1), on the grid of fom.py,
with stress-sensitive permeability k = k0 exp(-gamma (p_i - p)), rock compressibility
phi = phi_i (1 + c_f (p - p_i)), non-Darcy flow as the rate-dependent skin S + D|q| (q in Mscf/d)
and gas wellbore storage V_w d(p_w/z_w)/dt = q_sf - q.

The mass balance per cell, in ft^3 psi/d, is

    V phi_i da/dt = -(BBL/2) L Phi - e_c q_sf,      a(p) = (phi/phi_i) p/z,

with the potential Phi(p) = int_{p_i}^p (k/k0) 2 s/(mu z) ds in psia^2/cp, and the well rate is

    q_sf = (BBL/2) WI0 g(q) (Phi_c - Phi_w),   g = (ln(r0/rw) + S) / (ln(r0/rw) + S + D|q|).

A surface rate q in Mscf/d is 1000 q p_sc T / T_sc in these units. Time stepping is implicit Euler
with Newton iterations in p on the output times.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fom import BBL_FT3

P_SC, T_SC = 14.7, 519.67


class GasModel:
    def __init__(self, res, well, pvt, p_init, gamma=0.0, cf=0.0, D=0.0, Vw_ft3=0.0):
        """res: fom.Reservoir with the geometry, k and phi; well: fom.Well with the cell, rw and skin."""
        self.res, self.well, self.pvt = res, well, pvt
        self.p_i, self.gamma, self.cf, self.D, self.Vw = float(p_init), float(gamma), float(cf), float(D), float(Vw_ft3)
        self.T_R = pvt.T_F + 459.67
        self.qconv = 1000.0 * P_SC * self.T_R / T_SC          # Mscf/d to ft^3 psi/d
        P = pvt.p
        self.tab_p = P
        self.tab_Phi = pvt.potential(self.p_i, gamma)
        self.tab_a = (1 + cf * (P - self.p_i)) * pvt.v
        self.tab_v = pvt.v
        self.L = (res.laplacian()).tocsr()                     # T0 with mu = 1, bbl cp/(d psi)
        self.m = res.grid.vol * res.phi                        # V phi_i, ft^3
        self.wi0 = well.WI0(res)                               # includes S
        g = res.grid
        i, j = well.cell % g.nx, well.cell // g.nx
        r0 = 0.14 * np.sqrt(g.dx[i] ** 2 + g.dy[j] ** 2)
        self.lnr = np.log(r0 / well.rw)

    def _f(self, tab, p):
        return np.interp(p, self.tab_p, tab)

    def _df(self, tab, p, h=0.05):
        return (np.interp(p + h, self.tab_p, tab) - np.interp(p - h, self.tab_p, tab)) / (2 * h)

    def Phi(self, p): return self._f(self.tab_Phi, p)
    def a(self, p): return self._f(self.tab_a, p)
    def v(self, p): return self._f(self.tab_v, p)

    def g(self, q):
        S = self.well.skin
        return (self.lnr + S) / (self.lnr + S + self.D * abs(q))

    def simulate(self, t_hr, q_fn, keep_states=False, tol=1e-9, maxit=40, n_startup=20):
        n = self.res.grid.n
        L, m, c, Vw = self.L, self.m, self.well.cell, self.Vw
        p = np.full(n, self.p_i)
        pw = self.p_i
        t_prev = 0.0
        out_pw, out_q, X = [], [], []
        t_int = np.r_[np.logspace(np.log10(t_hr[0] * 1e-3), np.log10(t_hr[0]), n_startup + 1)[:-1], t_hr]
        for it_t, t in enumerate(t_int):
            dt = (t - t_prev) / 24.0
            qs = q_fn(t)
            Q = qs * self.qconv
            wig = 0.5 * BBL_FT3 * self.wi0 * self.g(qs)
            a0, v0 = self.a(p), self.v(np.array([pw]))[0]
            x = np.r_[p, pw]
            for _ in range(maxit):
                pp, pww = x[:n], x[n]
                Ph, dPh = self.Phi(pp), self._df(self.tab_Phi, pp)
                Phw = self.Phi(np.array([pww]))[0]; dPhw = self._df(self.tab_Phi, np.array([pww]))[0]
                qsf = wig * (Ph[c] - Phw)
                R = m * (self.a(pp) - a0) / dt + 0.5 * BBL_FT3 * (L @ Ph)
                R[c] += qsf
                if Vw > 0:
                    Rw = Vw * (self.v(np.array([pww]))[0] - v0) / dt - qsf + Q
                    dRw_dpw = Vw * self._df(self.tab_v, np.array([pww]))[0] / dt + wig * dPhw
                    dRw_dpc = -wig * dPh[c]
                else:
                    Rw = qsf - Q
                    dRw_dpw = -wig * dPhw
                    dRw_dpc = wig * dPh[c]
                Jr = sp.diags(m * self._df(self.tab_a, pp) / dt) + 0.5 * BBL_FT3 * (L @ sp.diags(dPh))
                J = sp.bmat([[Jr, None], [None, sp.csr_matrix((1, 1))]], format='csr') + sp.csr_matrix(
                    ([wig * dPh[c], -wig * dPhw, dRw_dpc, dRw_dpw], ([c, c, n, n], [c, n, c, n])), shape=(n + 1, n + 1))
                dx = spla.spsolve(J.tocsc(), -np.r_[R, Rw])
                x = x + dx
                if np.max(np.abs(dx)) < tol * self.p_i:
                    break
            p, pw = x[:n], x[n]
            t_prev = t
            if it_t < n_startup:
                continue
            out_pw.append(pw)
            out_q.append(wig * (self.Phi(p[c:c + 1])[0] - self.Phi(np.array([pw]))[0]) / self.qconv)
            if keep_states:
                X.append(np.r_[p, pw])
        out = dict(t_hr=np.asarray(t_hr, float), p_w=np.array(out_pw), q_sf=np.array(out_q))
        if keep_states:
            out['p'] = np.array(X).T
        return out
