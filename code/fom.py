"""
Finite-volume simulator of single-well transients for a slightly compressible liquid (Sec. 2.1).

Single-phase flow on a 2-D rectilinear grid of one layer, with two-point fluxes, a Peaceman well
with skin, wellbore storage and the stress-sensitive permeability

    k(p) = k0 exp(-gamma (p_i - p)).

The flux is written with the potential Phi(p) = (exp(-gamma (p_i - p)) - 1) / gamma, so that every
face flux is T0/mu (Phi_a - Phi_b) and the well rate is WI0/mu (Phi_cell - Phi_w). Wellbore storage
adds the bottomhole pressure p_w as a state,

    C dp_w/dt = q_sf - q B,

with q the surface rate of the schedule. Field units: psia, mD, ft, cp, bbl, STB/d, hr. Time
stepping is implicit Euler on the output times, with Newton iterations when gamma > 0.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ALPHA = 0.001127          # bbl/(d psi) per mD ft^2 / (ft cp)
BBL_FT3 = 5.614583        # ft^3 per bbl


class Grid:
    """Rectilinear grid of one layer with cell edges in ft; cell order i + nx j."""

    def __init__(self, x_edges, y_edges, h_ft):
        self.x_edges = np.asarray(x_edges, float)
        self.y_edges = np.asarray(y_edges, float)
        self.h = float(h_ft)
        self.dx = np.diff(self.x_edges)
        self.dy = np.diff(self.y_edges)
        self.nx, self.ny = len(self.dx), len(self.dy)
        self.n = self.nx * self.ny
        self.xc = 0.5 * (self.x_edges[1:] + self.x_edges[:-1])
        self.yc = 0.5 * (self.y_edges[1:] + self.y_edges[:-1])
        self.vol = (np.outer(self.dy, self.dx) * self.h).ravel()

    def cell(self, i, j):
        return i + self.nx * j

    def cell_at(self, x, y):
        i = int(np.searchsorted(self.x_edges, x) - 1)
        j = int(np.searchsorted(self.y_edges, y) - 1)
        return self.cell(i, j)


def refined_axis(length, center, d_min, growth=1.3, d_max=None, n_uniform=3):
    """
    Cell edges on [0, length] with a cell of width d_min centred on center and n_uniform further
    cells of that width on each side, as Peaceman's well index assumes, then widths growing
    geometrically by growth up to d_max.
    """
    if d_max is None:
        d_max = length / 10
    def side(extent):
        edges = list(d_min * np.arange(1, n_uniform + 1))
        pos, w = (edges[-1] if edges else 0.0), d_min * growth
        while pos + w < extent:
            pos += w
            edges.append(pos)
            w = min(w * growth, d_max)
        if extent - (edges[-1] if edges else 0.0) < 0.3 * w and edges:
            edges[-1] = extent
        else:
            edges.append(extent)
        return np.array(edges)
    left = side(center - d_min / 2)
    right = side(length - center - d_min / 2)
    e = np.r_[center - d_min / 2 - left[::-1], center - d_min / 2,
              center + d_min / 2, center + d_min / 2 + right]
    return np.unique(np.clip(e, 0, length))


class Reservoir:
    def __init__(self, grid, k_mD, phi, ct, mu, p_init, gamma=0.0):
        self.grid = grid
        self.k = np.broadcast_to(np.asarray(k_mD, float), (grid.n,)).copy()
        self.phi = np.broadcast_to(np.asarray(phi, float), (grid.n,)).copy()
        self.ct = float(ct)          # 1/psi
        self.mu = float(mu)          # cp
        self.p_init = float(p_init)  # psia
        self.gamma = float(gamma)    # 1/psi

    def phi_k(self, p):
        if self.gamma == 0.0:
            return p - self.p_init
        return np.expm1(-self.gamma * (self.p_init - p)) / self.gamma

    def dphi_k(self, p):
        if self.gamma == 0.0:
            return np.ones_like(p)
        return np.exp(-self.gamma * (self.p_init - p))

    def p_from_phi(self, phi):
        if self.gamma == 0.0:
            return self.p_init + phi
        return self.p_init + np.log1p(self.gamma * phi) / self.gamma

    def faces(self):
        """Faces (a, b, T0), with T0 in bbl/(d psi) cp from the harmonic mean of the cells."""
        g = self.grid
        k = self.k.reshape(g.ny, g.nx)
        A, B, T = [], [], []
        for j in range(g.ny):
            for i in range(g.nx - 1):
                t1 = k[j, i] * g.dy[j] * g.h / (0.5 * g.dx[i])
                t2 = k[j, i + 1] * g.dy[j] * g.h / (0.5 * g.dx[i + 1])
                A.append(g.cell(i, j)); B.append(g.cell(i + 1, j))
                T.append(ALPHA / (1 / t1 + 1 / t2))
        for j in range(g.ny - 1):
            for i in range(g.nx):
                t1 = k[j, i] * g.dx[i] * g.h / (0.5 * g.dy[j])
                t2 = k[j + 1, i] * g.dx[i] * g.h / (0.5 * g.dy[j + 1])
                A.append(g.cell(i, j)); B.append(g.cell(i, j + 1))
                T.append(ALPHA / (1 / t1 + 1 / t2))
        return np.array(A), np.array(B), np.array(T)

    def laplacian(self):
        """Matrix L with (L x)_a = sum over faces of T0 (x_a - x_b)."""
        a, b, t = self.faces()
        n = self.grid.n
        return sp.coo_matrix((np.r_[t, t, -t, -t],
                              (np.r_[a, b, a, b], np.r_[a, b, b, a])),
                             shape=(n, n)).tocsr()

    def acc(self):
        """Accumulation V phi c_t in bbl/psi."""
        return self.grid.vol * self.phi * self.ct / BBL_FT3


class Well:
    def __init__(self, cell, rw_ft, skin, C_bbl_psi=0.0, B=1.0):
        self.cell = int(cell)
        self.rw = float(rw_ft)
        self.skin = float(skin)
        self.C = float(C_bbl_psi)
        self.B = float(B)

    def WI0(self, res):
        """Peaceman well index at k0 in bbl/(d psi) cp."""
        g = res.grid
        i, j = self.cell % g.nx, self.cell // g.nx
        r0 = 0.14 * np.sqrt(g.dx[i] ** 2 + g.dy[j] ** 2)
        return ALPHA * 2 * np.pi * res.k[self.cell] * g.h / (np.log(r0 / self.rw) + self.skin)


def log_times(t_start=1e-3, t_end=5000.0, n=350):
    return np.logspace(np.log10(t_start), np.log10(t_end), n)


def schedule(rates_STBd, t_change_hr=()):
    """Piecewise-constant surface rate q(t), taken at the end of each step."""
    rates = list(rates_STBd)
    tch = list(t_change_hr)
    def q(t_hr):
        return rates[sum(t_hr > tc for tc in tch)]
    return q


def times_with_changes(t_hr, t_change_hr, n_after=60, dt_min=1e-3):
    """Output times with a node at each rate change and log-spaced nodes after it."""
    t = list(t_hr)
    for tc in t_change_hr:
        t.append(tc)
        t += list(tc + np.logspace(np.log10(dt_min), np.log10(t_hr[-1] - tc), n_after))
    t = np.unique(np.round(t, 12))
    return t[t > 0]


def simulate(res, well, t_hr, q_fn, keep_states=False, tol=1e-10, maxit=30, n_startup=20):
    """
    Implicit Euler from the uniform initial pressure through the times t_hr. Returns t_hr, p_w
    (psia), q_sf (bbl/d) and, with keep_states, the cell pressures (n x K).
    """
    n = res.grid.n
    L = res.laplacian() / res.mu
    m = res.acc()
    wi = well.WI0(res) / res.mu
    wc = well.cell
    C = well.C

    p = np.full(n, res.p_init)
    pw = res.p_init
    t_prev = 0.0
    out_pw, out_q, X = [], [], []
    e_n = np.zeros(n + 1); e_n[n] = 1.0

    # start-up steps before the first output time, not reported
    t_int = np.r_[np.logspace(np.log10(t_hr[0] * 1e-3), np.log10(t_hr[0]), n_startup + 1)[:-1], t_hr]
    n_skip = n_startup

    for it_t, t in enumerate(t_int):
        dt = (t - t_prev) / 24.0
        qB = q_fn(t) * well.B
        x = np.r_[p, pw]
        p0, pw0 = p.copy(), pw
        for it in range(maxit):
            pp, pww = x[:n], x[n]
            ph, dph = res.phi_k(pp), res.dphi_k(pp)
            phw, dphw = res.phi_k(np.array([pww]))[0], res.dphi_k(np.array([pww]))[0]
            qsf = wi * (ph[wc] - phw)
            R = m * (pp - p0) / dt + L @ ph
            R[wc] += qsf
            if C > 0:
                Rw = C * (pww - pw0) / dt - qsf + qB
            else:
                Rw = qsf - qB
            Jr = sp.diags(m / dt) + L @ sp.diags(dph)
            sgn = -1.0 if C > 0 else 1.0
            rows = [wc, wc, n, n]
            cols = [wc, n, wc, n]
            vals = [wi * dph[wc], -wi * dphw, sgn * wi * dph[wc],
                    (C / dt + wi * dphw) if C > 0 else -wi * dphw]
            J = sp.bmat([[Jr, None], [None, sp.csr_matrix((1, 1))]], format='csr') \
                + sp.csr_matrix((vals, (rows, cols)), shape=(n + 1, n + 1))
            dx = spla.spsolve(J.tocsc(), -np.r_[R, Rw])
            x = x + dx
            if np.max(np.abs(dx)) < tol * res.p_init or res.gamma == 0.0:
                break
        p, pw = x[:n], x[n]
        t_prev = t
        if it_t < n_skip:
            continue
        out_pw.append(pw)
        out_q.append(wi * (res.phi_k(p[wc:wc + 1])[0] - res.phi_k(np.array([pw]))[0]))
        if keep_states:
            X.append(p.copy())

    out = dict(t_hr=np.asarray(t_hr, float), p_w=np.array(out_pw), q_sf=np.array(out_q))
    if keep_states:
        out['p'] = np.array(X).T
    return out
