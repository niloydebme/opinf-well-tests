"""
Dry-gas properties (Sec. 4.2). Pseudo-critical properties from the gas gravity (Sutton, 1985), the
deviation factor of Dranchuk and Abou-Kassem (1975) and the viscosity of Lee, Gonzalez and Eakin
(1966), tabulated once on a pressure grid and interpolated. Field units: psia, deg F, cp, 1/psi.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid

DAK = (0.3265, -1.0700, -0.5339, 0.01569, -0.05165, 0.5475, -0.7361, 0.1844, 0.1056, 0.6134, 0.7210)


def sutton(gg):
    """Pseudo-critical pressure (psia) and temperature (deg R) from the gas gravity."""
    Tpc = 169.2 + 349.5 * gg - 74.0 * gg ** 2
    Ppc = 756.8 - 131.0 * gg - 3.6 * gg ** 2
    return Ppc, Tpc


def z_dak(Ppr, Tpr, tol=1e-12, maxit=100):
    """Dranchuk-Abou-Kassem z factor by Newton iteration on the reduced density."""
    A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11 = DAK
    Ppr = np.atleast_1d(np.asarray(Ppr, float))
    c1 = A1 + A2 / Tpr + A3 / Tpr ** 3 + A4 / Tpr ** 4 + A5 / Tpr ** 5
    c2 = A6 + A7 / Tpr + A8 / Tpr ** 2
    c3 = A9 * (A7 / Tpr + A8 / Tpr ** 2)
    c4 = A10 / Tpr ** 3
    rho = 0.27 * Ppr / Tpr                      # start from z = 1
    for _ in range(maxit):
        e = np.exp(-A11 * rho ** 2)
        z = 1 + c1 * rho + c2 * rho ** 2 - c3 * rho ** 5 + c4 * (1 + A11 * rho ** 2) * rho ** 2 * e
        f = rho * z - 0.27 * Ppr / Tpr
        dz = (c1 + 2 * c2 * rho - 5 * c3 * rho ** 4
              + c4 * e * (2 * rho + 4 * A11 * rho ** 3 - 2 * A11 * rho * (1 + A11 * rho ** 2) * rho ** 2))
        df = z + rho * dz
        step = f / df
        rho = rho - step
        if np.max(np.abs(step)) < tol:
            break
    e = np.exp(-A11 * rho ** 2)
    return 1 + c1 * rho + c2 * rho ** 2 - c3 * rho ** 5 + c4 * (1 + A11 * rho ** 2) * rho ** 2 * e


def mu_lge(p, T_F, z, gg):
    """Lee-Gonzalez-Eakin gas viscosity, cp."""
    T = T_F + 459.67
    M = 28.966 * gg
    rho = 1.4935e-3 * p * M / (z * T)            # g/cm3
    K = (9.379 + 0.01607 * M) * T ** 1.5 / (209.2 + 19.26 * M + T)
    X = 3.448 + 986.4 / T + 0.01009 * M
    Y = 2.447 - 0.2224 * X
    return 1e-4 * K * np.exp(X * rho ** Y)


class GasPVT:
    """
    Tables of z, mu, c_g, v = p/z and the pseudo-pressure psi(p) = 2 int p/(mu z) dp (psia^2/cp) on
    [p_min, p_max]. The potential with stress sensitivity is built by potential().
    """

    def __init__(self, gg=0.65, T_F=200.0, p_min=14.7, p_max=15000.0, n=4000):
        self.gg, self.T_F = gg, T_F
        self.Ppc, self.Tpc = sutton(gg)
        self.Tpr = (T_F + 459.67) / self.Tpc
        self.p = np.linspace(p_min, p_max, n)
        self.z = z_dak(self.p / self.Ppc, self.Tpr)
        self.mu = mu_lge(self.p, T_F, self.z, gg)
        dzdp = np.gradient(self.z, self.p)
        self.cg = 1 / self.p - dzdp / self.z
        self.v = self.p / self.z
        self.psi = np.r_[0, cumulative_trapezoid(2 * self.p / (self.mu * self.z), self.p)]

    def at(self, name, p):
        return np.interp(p, self.p, getattr(self, name))

    def potential(self, p_i, gamma=0.0):
        """Phi(p) = int_{p_i}^{p} exp(-gamma (p_i - s)) 2 s/(mu z) ds, psia^2/cp, on the table."""
        f = np.exp(-gamma * (p_i - self.p)) * 2 * self.p / (self.mu * self.z)
        Phi = np.r_[0, cumulative_trapezoid(f, self.p)]
        return Phi - np.interp(p_i, self.p, Phi)
