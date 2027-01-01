"""
Classical solutions used for verification and for the classical interpretation (Secs. 4.4 and 5.1).

Finite-wellbore solution with storage C_D and skin S (Agarwal et al., 1970) in Laplace space,
inverted with the Stehfest algorithm. Field units:

    t_D = 0.0002637 k t / (phi mu ct rw^2)          (t in hr)
    p_D = k h dp / (141.2 q B mu)
    C_D = 0.8936 C / (phi ct h rw^2)

The zero-order solution of Pedrosa (1986) with stress sensitivity is

    p_D = -ln(1 - gamma_D xi_D) / gamma_D,   gamma_D = gamma q B mu 141.2 / (k h),

where xi_D is the solution for gamma = 0.
"""
import numpy as np
from math import factorial
from scipy.special import k0, k1


def stehfest_weights(N=12):
    V = np.zeros(N)
    for i in range(1, N + 1):
        s = 0.0
        for k in range((i + 1) // 2, min(i, N // 2) + 1):
            s += (k ** (N // 2) * factorial(2 * k)) / (
                factorial(N // 2 - k) * factorial(k) * factorial(k - 1)
                * factorial(i - k) * factorial(2 * k - i))
        V[i - 1] = (-1) ** (N // 2 + i) * s
    return V


def stehfest(F, t, N=12):
    V = stehfest_weights(N)
    t = np.atleast_1d(t).astype(float)
    out = np.zeros_like(t)
    ln2 = np.log(2.0)
    for j, tj in enumerate(t):
        s = np.arange(1, N + 1) * ln2 / tj
        out[j] = ln2 / tj * np.sum(V * F(s))
    return out


def pwD_laplace(s, CD, S):
    rs = np.sqrt(s)
    K0, K1 = k0(rs), k1(rs)
    num = K0 + S * rs * K1
    return num / (s * (rs * K1 + CD * s * num))


def pwD(tD, CD, S, N=12):
    return stehfest(lambda s: pwD_laplace(s, CD, S), tD, N)


def dimensionless(k, phi, mu, ct, rw, h, q, B, C):
    """t_D per hr, p_D per psi and C_D."""
    tD_per_hr = 0.0002637 * k / (phi * mu * ct * rw ** 2)
    pD_per_psi = k * h / (141.2 * q * B * mu)
    CD = 0.8936 * C / (phi * ct * h * rw ** 2)
    return tD_per_hr, pD_per_psi, CD


def dp_drawdown(t_hr, k, S, phi, mu, ct, rw, h, q, B, C):
    """Drawdown dp (psi) for a constant-rate test, infinite acting."""
    a, b, CD = dimensionless(k, phi, mu, ct, rw, h, q, B, C)
    return pwD(a * np.asarray(t_hr), CD, S) / b


def pedrosa_dp(dp_linear, gamma, k, h, q, B, mu):
    """Zero-order Pedrosa transform of a linear drawdown dp (psi)."""
    if gamma == 0.0:
        return dp_linear
    gD = gamma * 141.2 * q * B * mu / (k * h)
    xiD = dp_linear * k * h / (141.2 * q * B * mu)
    return -np.log1p(-gD * xiD) / gD / (k * h / (141.2 * q * B * mu))


def kp_eta(tD):
    """Zero- and first-order line-source terms at r_D = 1 of Kikani and Pedrosa (1991), Eqs. 21 and 23."""
    from scipy.special import exp1
    tD = np.asarray(tD, float)
    z = 1.0 / (4.0 * tD)
    eta0 = 0.5 * exp1(z)
    eta1 = 0.5 * exp1(2 * z) - 0.25 * (1 + np.exp(-z)) * exp1(z)
    return eta0, eta1


def kp_first_order_dp(t, rates, t_change, k, S, gamma, phi, mu, ct, rw, h, B):
    """
    Pressure drop (psi) of the first-order solution of Kikani and Pedrosa (1991), with skin in the
    zero-order term and superposition of each order (their Eqs. 37 and 38). gamma_D is defined with
    the first rate. The solution has no wellbore storage and is used after the storage period.
    """
    t = np.asarray(t, float)
    q0 = rates[0]
    m = 141.2 * q0 * B * mu / (k * h)          # psi per unit p_D
    gD = gamma * m
    tch = np.r_[0.0, np.asarray(t_change, float)]
    dq = np.diff(np.r_[0.0, rates]) / q0
    eta0 = np.zeros_like(t); eta1 = np.zeros_like(t)
    for ti, di in zip(tch, dq):
        on = t > ti
        if not np.any(on):
            continue
        tD = 0.0002637 * k * (t[on] - ti) / (phi * mu * ct * rw ** 2)
        e0, e1 = kp_eta(tD)
        eta0[on] += di * e0
        eta1[on] += di * e1
    qnow = np.array([rates[int(np.sum(tt > tch[1:]))] for tt in t]) / q0
    eta = eta0 + S * qnow + gD * eta1
    arg = 1.0 - gD * eta
    pD = np.where(arg > 0, -np.log(np.maximum(arg, 1e-300)) / max(gD, 1e-300), np.nan) if gD > 0 else eta
    return m * pD
