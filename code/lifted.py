"""
Exact quadratic lift of the stress-sensitive liquid model (Sec. 2.2).

With z = exp(-gamma (p_i - p)) - 1 in every cell and in the wellbore (z_w), the model of fom.py

    m dp/dt   = -L Phi(p) - e_c q_sf,        Phi = z / gamma,
    C dp_w/dt =  q_sf - q B,                 q_sf = WI (Phi_c - Phi_w),

becomes, with dz/dt = gamma (1 + z) dp/dt,

    dz/dt = -K z - z * (K z) - w(t) (1 + z_w) e_w,      w = gamma q B / C,

with z(0) = 0 and

    K = [ diag(1/m) (L + WI e_c e_c^T)    -WI/m_c e_c ]
        [ -WI/C e_c^T                       WI/C      ].

gamma enters only through the input w. K is proportional to k0, so in the scaled time k0 t the
trajectory depends on k0 and gamma only through w/k0. The BHP is p_w = p_i + ln(1 + z_w) / gamma.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def lifted_K(res, well):
    """K (n+1 x n+1, 1/d) and the weights diag(m, C)."""
    n = res.grid.n
    L = (res.laplacian() / res.mu).tocsr()
    m = res.acc()
    wi = well.WI0(res) / res.mu
    c, C = well.cell, well.C
    assert C > 0, "the lifted form needs wellbore storage"
    Lc = L + sp.csr_matrix(([wi], ([c], [c])), shape=(n, n))
    top = sp.hstack([sp.diags(1 / m) @ Lc, sp.csr_matrix(([-wi / m[c]], ([c], [0])), shape=(n, 1))])
    bot = sp.csr_matrix(([-wi / C, wi / C], ([0, 0], [c, n])), shape=(1, n + 1))
    K = sp.vstack([top, bot]).tocsr()
    return K, np.r_[m, C]


def w_input(q_STBd, gamma, B, C):
    """Input w = gamma q B / C in 1/day."""
    return gamma * q_STBd * B / C


def simulate_lifted(K, t_hr, w_fn, tol=1e-12, maxit=30, n_startup=20, keep_states=True):
    """
    Implicit Euler with Newton iterations on the time nodes of fom.simulate. w_fn(t_hr) gives w in
    1/d. Returns t_hr, z_w and, with keep_states, Z (n+1 x K).
    """
    N = K.shape[0]
    nw = N - 1
    z = np.zeros(N)
    t_prev = 0.0
    t_int = np.r_[np.logspace(np.log10(t_hr[0] * 1e-3), np.log10(t_hr[0]), n_startup + 1)[:-1], t_hr]
    ew = sp.csr_matrix(([1.0], ([nw], [nw])), shape=(N, N))
    out_zw, Z = [], []
    for it_t, t in enumerate(t_int):
        dt = (t - t_prev) / 24.0
        w = w_fn(t)
        z0 = z.copy()
        for _ in range(maxit):
            Kz = K @ z
            f = -Kz - z * Kz
            f[nw] -= w * (1 + z[nw])
            R = z - z0 - dt * f
            J = sp.identity(N) + dt * (K + sp.diags(Kz) + sp.diags(z) @ K + w * ew)
            dz = spla.spsolve(J.tocsc(), -R)
            z = z + dz
            if np.max(np.abs(dz)) < tol:
                break
        t_prev = t
        if it_t < n_startup:
            continue
        out_zw.append(z[nw])
        if keep_states:
            Z.append(z.copy())
    out = dict(t_hr=np.asarray(t_hr, float), z_w=np.array(out_zw))
    if keep_states:
        out['Z'] = np.array(Z).T
    return out


def bhp_from_z(z_w, gamma, p_init):
    return p_init + np.log1p(z_w) / gamma


def lifted_rhs(K, Z, w):
    """Right-hand side of the lifted model at the states Z (N x K) with inputs w (K,)."""
    KZ = K @ Z
    F = -KZ - Z * KZ
    F[-1] -= w * (1 + Z[-1])
    return F
