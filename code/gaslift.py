"""
Mass lift of the real-gas model and its polynomial reduced models (Secs. 2.3 and 3).

The lifted state is y = a(p)/a_i - 1 in each cell, with a = (phi/phi_i) p/z, and y_w = v(p_w)/v_i - 1
in the wellbore, with v = p/z. The model of gasfom.py becomes

    dy/dt   = -K Phi(y) - e_c q_sf / (m_c a_i),     K = (BBL/2) diag(1/(m a_i)) L,
    dy_w/dt = (q_sf - Q(t)) / (V_w v_i),
    q_sf    = W g(q) (Phi(y_c) - Phi_w(y_w)),

and the only nonlinearity in the reservoir is the scalar potential Phi(y), replaced by the cubic
c1 y + c2 y^2 + c3 y^3 on the operating range. The well term is kept exact. On a POD basis V the
reduced model is

    dyh/dt = A yh + H (yh x yh) + G (yh x yh x yh) - b q_sf,   y_c = v_c . yh,

with b = V^T e_c/(m_c a_i) and v_c the well-cell row of V. A, H and G come from Galerkin projection
or from operator inference. In the parametric model A = s c1 A1, H = s c2 H2 and G = s c3 G3 with
s = (k0/k_ref)/a_i, where A1, H2 and G3 depend only on the grid and the basis.
"""
import numpy as np
import scipy.sparse as sp
from fom import BBL_FT3
from opinf import _ridge

_IDX = {}


def prod_index(d, p):
    key = (d, p)
    if key not in _IDX:
        if p == 2:
            idx = [(i, j) for i in range(d) for j in range(i, d)]
        else:
            idx = [(i, j, l) for i in range(d) for j in range(i, d) for l in range(j, d)]
        _IDX[key] = np.array(idx)
    return _IDX[key]


def feats(Z, p):
    """Unique degree-p monomials of the columns of Z (d x K)."""
    idx = prod_index(Z.shape[0], p)
    out = Z[idx[:, 0]]
    for s in range(1, p):
        out = out * Z[idx[:, s]]
    return out


def dfeats(z, p):
    idx = prod_index(len(z), p)
    nt = len(idx)
    J = np.zeros((nt, len(z)))
    for s in range(p):
        oth = np.prod(z[np.delete(idx, s, axis=1)], axis=1)
        np.add.at(J, (np.arange(nt), idx[:, s]), oth)
    return J


def multiplicity(idx):
    from math import factorial
    m = np.empty(len(idx))
    for k, row in enumerate(idx):
        _, c = np.unique(row, return_counts=True)
        m[k] = factorial(len(row)) / np.prod([factorial(x) for x in c])
    return m


class LiftedGas:
    """Lift of a gasfom.GasModel."""

    def __init__(self, gm):
        self.gm = gm
        P = gm.tab_p
        self.a_i = float(np.interp(gm.p_i, P, gm.tab_a))
        self.v_i = float(np.interp(gm.p_i, P, gm.tab_v))
        self.ya = gm.tab_a / self.a_i - 1
        self.yv = gm.tab_v / self.v_i - 1
        self.Phi = gm.tab_Phi
        self.c = gm.well.cell
        self.mc = gm.m[self.c]
        self.K = (0.5 * BBL_FT3 * sp.diags(1.0 / (gm.m * self.a_i)) @ gm.L).tocsr()
        self.W = 0.5 * BBL_FT3 * gm.wi0
        self.cw = gm.Vw * self.v_i

    def y_cells(self, p): return np.interp(p, self.gm.tab_p, self.ya)
    def y_well(self, pw): return np.interp(pw, self.gm.tab_p, self.yv)
    def p_well(self, yw): return np.interp(yw, self.yv, self.gm.tab_p)
    def Phi_c(self, y): return np.interp(y, self.ya, self.Phi)
    def Phi_w(self, y): return np.interp(y, self.yv, self.Phi)

    def dPhi_c(self, y, h=1e-7): return (self.Phi_c(y + h) - self.Phi_c(y - h)) / (2 * h)
    def dPhi_w(self, y, h=1e-7): return (self.Phi_w(y + h) - self.Phi_w(y - h)) / (2 * h)

    def lift(self, X):
        """Lifted cell states and y_w from the FOM states (n+1 x K, pressures)."""
        return self.y_cells(X[:-1]), self.y_well(X[-1])

    def interior_rhs(self, Y):
        """Right-hand side -K Phi(y) of the reservoir at the cell states Y (n x K)."""
        return -(self.K @ self.Phi_c(Y))

    def poly(self, p_lo, deg=3):
        """Least-squares coefficients c_1..c_deg of Phi(y) on [y(p_lo), 0]."""
        m = (self.gm.tab_p >= p_lo) & (self.gm.tab_p <= self.gm.p_i)
        y, f = self.ya[m], self.Phi[m]
        Z = np.column_stack([y ** j for j in range(1, deg + 1)])
        c = np.linalg.lstsq(Z, f, rcond=None)[0]
        return c, float(np.max(np.abs(Z @ c - f)) / np.max(np.abs(f)))


class GasROM:
    def __init__(self, lg, V, A, H, G=None):
        self.lg, self.A, self.H, self.G = lg, A, H, G
        self.r = V.shape[1]
        self.vc = V[lg.c].copy()
        self.b = V[lg.c] / (lg.mc * lg.a_i)

    def interior(self, yh):
        f = self.A @ yh + self.H @ feats(yh[:, None], 2)[:, 0]
        if self.G is not None:
            f = f + self.G @ feats(yh[:, None], 3)[:, 0]
        return f

    def interior_jac(self, yh):
        J = self.A + self.H @ dfeats(yh, 2)
        if self.G is not None:
            J = J + self.G @ dfeats(yh, 3)
        return J

    def simulate(self, t_hr, q_fn, n_startup=20, tol=1e-11, maxit=30):
        lg, r = self.lg, self.r
        z = np.zeros(r + 1)
        t_int = np.r_[np.logspace(np.log10(t_hr[0] * 1e-3), np.log10(t_hr[0]), n_startup + 1)[:-1], t_hr]
        out, t_prev = [], 0.0
        I = np.eye(r + 1)
        for k, t in enumerate(t_int):
            dt = (t - t_prev) / 24.0
            qs = q_fn(t)
            Q = qs * lg.gm.qconv
            Wg = lg.W * lg.gm.g(qs)
            z0 = z.copy()
            for _ in range(maxit):
                yh, yw = z[:r], z[r]
                yc = self.vc @ yh
                qsf = Wg * (lg.Phi_c(yc) - lg.Phi_w(yw))
                f = np.r_[self.interior(yh) - self.b * qsf, (qsf - Q) / lg.cw]
                dq = np.r_[Wg * lg.dPhi_c(yc) * self.vc, -Wg * lg.dPhi_w(yw)]
                J = np.zeros((r + 1, r + 1))
                J[:r, :r] = self.interior_jac(yh)
                J[:r] -= np.outer(self.b, dq)
                J[r] = dq / lg.cw
                dz = np.linalg.solve(I - dt * J, -(z - z0 - dt * f))
                z = z + dz
                if np.max(np.abs(dz)) < tol:
                    break
            if not np.all(np.isfinite(z)) or np.max(np.abs(z)) > 10:
                return None
            t_prev = t
            if k >= n_startup:
                out.append(z.copy())
        Z = np.array(out).T
        return dict(Z=Z, p_w=lg.p_well(Z[r]))


def galerkin(lg, V, coef):
    """Intrusive operators for the cubic potential c1 y + c2 y^2 + c3 y^3."""
    KV = lg.K @ V
    A = -coef[0] * (V.T @ KV)
    ops = [A]
    for p, cp in zip((2, 3), coef[1:]):
        idx = prod_index(V.shape[1], p)
        P = V[:, idx[:, 0]].copy()
        for s in range(1, p):
            P *= V[:, idx[:, s]]
        P *= multiplicity(idx)
        ops.append(-cp * (V.T @ (lg.K @ P)))
    return GasROM(lg, V, *ops)


def opinf_fit(lg, V, Yh_list, dY_list, deg=3, lam=(1e-10, 1e-8, 1e-6)):
    """
    Ridge least squares for A, H and G from the reduced states Yh (r x K) and the targets dY (r x K)
    without the well term. The feature columns are scaled to unit norm.
    """
    Yh = np.hstack(Yh_list); D = np.hstack(dY_list)
    Fb = [Yh, feats(Yh, 2)] + ([feats(Yh, 3)] if deg == 3 else [])
    F = np.vstack(Fb).T
    sc = np.linalg.norm(F, axis=0); sc[sc == 0] = 1
    lamv = np.concatenate([np.full(f.shape[0], l) for f, l in zip(Fb, lam)])
    O = _ridge(F / sc, D.T, lamv) / sc
    r = V.shape[1]; nq = Fb[1].shape[0]
    A, H = O[:, :r], O[:, r:r + nq]
    G = O[:, r + nq:] if deg == 3 else None
    return GasROM(lg, V, A, H, G)


def poly_y(lg, y_lo, deg=3):
    """Coefficients of Phi(y) on [y_lo, 0] from the table points, and the maximum relative error."""
    m = (lg.ya >= y_lo) & (lg.ya <= 0)
    y, f = lg.ya[m], lg.Phi[m]
    Z = np.column_stack([y ** j for j in range(1, deg + 1)])
    c = np.linalg.lstsq(Z, f, rcond=None)[0]
    return c, float(np.max(np.abs(Z @ c - f)) / np.max(np.abs(f)))


class ParamGasROM:
    def __init__(self, V, A1, H2, G3, k_ref, y_lo):
        self.V, self.A1, self.H2, self.G3, self.k_ref, self.y_lo = V, A1, H2, G3, k_ref, y_lo

    def at(self, lg, k):
        c, _ = poly_y(lg, self.y_lo, 3 if self.G3 is not None else 2)
        s = (k / self.k_ref) / lg.a_i
        G = None if self.G3 is None else s * c[2] * self.G3
        return GasROM(lg, self.V, s * c[0] * self.A1, s * c[1] * self.H2, G)


def param_features(Yh, s, c, deg):
    Fb = [s * c[0] * Yh, s * c[1] * feats(Yh, 2)]
    if deg == 3:
        Fb.append(s * c[2] * feats(Yh, 3))
    return Fb


def param_fit(V, blocks, k_ref, y_lo, deg=3, lam=(1e-10, 1e-8, 1e-6)):
    """Geometric operators from blocks (Yh, target, s, c), with target = V^T(-K Phi(V yh)) at the queries."""
    F = np.vstack([np.vstack(param_features(Yh, s, c, deg)).T for Yh, _, s, c in blocks])
    D = np.vstack([T.T for _, T, _, _ in blocks])
    r = V.shape[1]; nq = r * (r + 1) // 2
    sizes = [r, nq] + ([F.shape[1] - r - nq] if deg == 3 else [])
    sc = np.linalg.norm(F, axis=0); sc[sc == 0] = 1
    lamv = np.concatenate([np.full(n, l) for n, l in zip(sizes, lam)])
    O = _ridge(F / sc, D, lamv) / sc
    A1, H2 = O[:, :r], O[:, r:r + nq]
    G3 = O[:, r + nq:] if deg == 3 else None
    return ParamGasROM(V, A1, H2, G3, k_ref, y_lo)


def param_galerkin(lg_ref, k_lg_ref, V, k_ref, y_lo):
    """Galerkin geometric operators from the K of one case, rescaled to unit s and c."""
    s = (k_lg_ref / k_ref) / lg_ref.a_i
    unit = galerkin(lg_ref, V, np.array([1.0, 1.0, 1.0]))
    return ParamGasROM(V, unit.A / s, unit.H / s, unit.G / s, k_ref, y_lo)
