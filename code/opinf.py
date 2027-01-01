"""
Operator inference for the lifted liquid model (Sec. 3).

The reduced state is zh = [V^T z_cells ; z_w], with the wellbore value kept as its own coordinate
because the BHP is read from it. The input term -w (1 + z_w) e_w is kept exact, and

    dzh/dt = A zh + H (zh x zh)

is learned by ridge least squares, with the unique quadratic products, from backward differences
of the snapshots or from the right-hand side evaluated at the query states (dZ_list). Rows are
weighted by dt^a. Time is in days inside and in hours outside, as in fom.py.
"""
import numpy as np


def pod_basis(Z_list, r, n_cells):
    """POD basis of the cell part of the lifted snapshots."""
    X = np.hstack([Z[:n_cells] for Z in Z_list])
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, :r], s


def reduce(Z, V):
    n = V.shape[0]
    return np.vstack([V.T @ Z[:n], Z[n:n + 1]])


def quad(Zh):
    """Unique quadratic products (rows i <= j) of a vector or of the columns of a matrix."""
    Zh = np.atleast_2d(Zh.T).T if Zh.ndim == 1 else Zh
    i, j = np.triu_indices(Zh.shape[0])
    return Zh[i] * Zh[j]


def _dquad(z):
    """Jacobian of quad(z) with respect to z (m x d)."""
    d = len(z)
    i, j = np.triu_indices(d)
    J = np.zeros((len(i), d))
    J[np.arange(len(i)), i] += z[j]
    J[np.arange(len(i)), j] += z[i]
    return J


class QuadROM:
    def __init__(self, A, H):
        self.A, self.H = A, H
        self.d = d = A.shape[0]
        # symmetric tensor T with H (z x z) = T z z, stored as (d*d, d)
        T = np.zeros((d, d, d))
        for m, (a, b) in enumerate(zip(*np.triu_indices(d))):
            if a == b:
                T[:, a, a] = H[:, m]
            else:
                T[:, a, b] = T[:, b, a] = 0.5 * H[:, m]
        self._T = T.reshape(d * d, d)

    def _M(self, z):
        return (self._T @ z).reshape(self.d, self.d)      # M z = H (z x z)

    def rhs(self, z, w):
        f = self.A @ z + self._M(z) @ z
        f[-1] -= w * (1 + z[-1])
        return f

    def jac(self, z, w):
        J = self.A + 2.0 * self._M(z)
        J[-1, -1] -= w
        return J

    def simulate(self, t_hr, w_fn, n_startup=20, tol=1e-12, maxit=30):
        z = np.zeros(self.d)
        t_int = np.r_[np.logspace(np.log10(t_hr[0] * 1e-3), np.log10(t_hr[0]), n_startup + 1)[:-1], t_hr]
        out, t_prev, ok = [], 0.0, True
        I = np.eye(self.d)
        for k, t in enumerate(t_int):
            dt = (t - t_prev) / 24.0
            w = w_fn(t)
            z0 = z.copy()
            for _ in range(maxit):
                M = self._M(z)
                f = self.A @ z + M @ z; f[-1] -= w * (1 + z[-1])
                J = self.A + 2.0 * M; J[-1, -1] -= w
                R = z - z0 - dt * f
                dz = np.linalg.solve(I - dt * J, -R)
                z = z + dz
                if np.max(np.abs(dz)) < tol:
                    break
            if not np.all(np.isfinite(z)) or np.max(np.abs(z)) > 1e3:
                ok = False
                break
            t_prev = t
            if k >= n_startup:
                out.append(z.copy())
        Zh = np.array(out).T if ok else None
        return Zh


def _ridge(F, D, lam):
    """Ridge least squares solved as an augmented system, without the normal equations."""
    Fa = np.vstack([F, np.diag(np.sqrt(lam))])
    Da = np.vstack([D, np.zeros((F.shape[1], D.shape[1]))])
    return np.linalg.lstsq(Fa, Da, rcond=None)[0].T


def fit(Zh_list, t_list, w_list, lam_A=1e-8, lam_H=1e-6, a=0.0, dZ_list=None):
    """
    Least squares for [A H] from the reduced snapshots Zh (d x K) on the output times t (hr), with
    the input w (1/d) at those times. The known input term is moved to the left-hand side.
    """
    rows_D, rows_F, wts = [], [], []
    for m_, (Zh, t, w) in enumerate(zip(Zh_list, t_list, w_list)):
        dt = np.diff(t) / 24.0
        Z1 = Zh[:, 1:]
        dZ = (Zh[:, 1:] - Zh[:, :-1]) / dt if dZ_list is None else dZ_list[m_][:, 1:]
        known = np.zeros_like(dZ)
        known[-1] = -w[1:] * (1 + Z1[-1])
        rows_D.append((dZ - known).T)
        rows_F.append(np.vstack([Z1, quad(Z1)]).T)
        wts.append(dt ** a)
    D = np.vstack(rows_D); F = np.vstack(rows_F); wv = np.concatenate(wts)[:, None]
    d = Zh_list[0].shape[0]
    nq = d * (d + 1) // 2
    Dw, Fw = D * wv, F * wv
    # columns scaled to unit norm
    sc = np.linalg.norm(Fw, axis=0); sc[sc == 0] = 1.0
    Fs = Fw / sc
    O = _ridge(Fs, Dw, np.r_[np.full(d, lam_A), np.full(nq, lam_H)]) / sc
    return QuadROM(O[:, :d], O[:, d:])


def galerkin(K, V):
    """POD-Galerkin operators of the lifted model on the basis [V ; 1]."""
    n = V.shape[0]
    Vb = np.zeros((n + 1, V.shape[1] + 1)); Vb[:n, :-1] = V; Vb[n, -1] = 1.0
    KV = K @ Vb
    A = -Vb.T @ KV
    d = Vb.shape[1]
    i, j = np.triu_indices(d)
    H = np.zeros((d, len(i)))
    for m, (a, b) in enumerate(zip(i, j)):
        col = Vb[:, a] * KV[:, b]
        if a != b:
            col = col + Vb[:, b] * KV[:, a]
        H[:, m] = -Vb.T @ col
    return QuadROM(A, H)


class ParamROM:
    """Operators affine in theta, A(theta) = A0 + sum_i (theta_i/theta_ref_i) A_i and H likewise."""

    def __init__(self, As, Hs, theta_ref):
        self.As, self.Hs, self.theta_ref = As, Hs, np.asarray(theta_ref, float)

    def at(self, theta):
        c = np.r_[1.0, np.asarray(theta, float) / self.theta_ref]
        return QuadROM(sum(ci * Ai for ci, Ai in zip(c, self.As)),
                       sum(ci * Hi for ci, Hi in zip(c, self.Hs)))


def fit_param(Zh_list, t_list, w_list, theta_list, theta_ref, lam_A=1e-8, lam_H=1e-6, a=0.0, dZ_list=None):
    """
    Least squares for [A0 A1 .. H0 H1 ..], with the features (zh, zh x zh) multiplied by
    (1, theta_1/theta_ref_1, ...) and one theta per trajectory.
    """
    rows_D, rows_F, wts = [], [], []
    p = len(theta_ref)
    for m_, (Zh, t, w, th) in enumerate(zip(Zh_list, t_list, w_list, theta_list)):
        c = np.r_[1.0, np.asarray(th, float) / np.asarray(theta_ref, float)]
        dt = np.diff(t) / 24.0
        Z1 = Zh[:, 1:]
        dZ = (Zh[:, 1:] - Zh[:, :-1]) / dt if dZ_list is None else dZ_list[m_][:, 1:].copy()
        dZ[-1] += w[1:] * (1 + Z1[-1])
        rows_D.append(dZ.T)
        lin, qd = Z1, quad(Z1)
        rows_F.append(np.vstack([ci * lin for ci in c] + [ci * qd for ci in c]).T)
        wts.append(dt ** a)
    D = np.vstack(rows_D); F = np.vstack(rows_F); wv = np.concatenate(wts)[:, None]
    d = Zh_list[0].shape[0]; nq = d * (d + 1) // 2
    Dw, Fw = D * wv, F * wv
    sc = np.linalg.norm(Fw, axis=0); sc[sc == 0] = 1.0
    Fs = Fw / sc
    O = _ridge(Fs, Dw, np.r_[np.full(d * (p + 1), lam_A), np.full(nq * (p + 1), lam_H)]) / sc
    As = [O[:, i * d:(i + 1) * d] for i in range(p + 1)]
    off = d * (p + 1)
    Hs = [O[:, off + i * nq: off + (i + 1) * nq] for i in range(p + 1)]
    return ParamROM(As, Hs, theta_ref)
