"""Collision-induced absorption (CIA) and Rayleigh scattering, band-averaged.

CIA: a binary absorption coefficient alpha(T) [cm5 molecule-2] per gas pair and band, as
in the HITRAN CIA files after band averaging. Layer optical depth:
    tau = alpha * n_a * n_b * dz,  n = x p / (kB T),  dz = dp R T / (p g)
        = alpha * x_a * x_b * p * dp * R / (kB^2 * T * g)

Rayleigh: cross-section per molecule sigma(nu) = sigma_ref * (nu / nu_ref)^4, band-averaged.
Reference values at 532 nm (nu_ref = 18797 cm-1) are approximate (scaled from N2 with
polarisabilities where no measurement was at hand) and should be replaced by proper
refractive-index formulae.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

KB = 1.380649e-23
NU_REF = 1.0e7 / 532.0       # cm-1

# sigma at 532 nm [m2 per molecule], approximate
RAYLEIGH_532 = {
    "N2": 5.1e-31, "O2": 4.5e-31, "Ar": 4.5e-31, "CO2": 12.4e-31, "CO": 6.4e-31,
    "CH4": 11.0e-31, "H2O": 3.5e-31, "NH3": 8.6e-31, "H2": 1.1e-31, "He": 0.07e-31,
}


def band_mean_nu4(edges_cm) -> np.ndarray:
    """Band mean of (nu / nu_ref)^4."""
    lo, hi = np.asarray(edges_cm[:-1]), np.asarray(edges_cm[1:])
    return (hi**5 - lo**5) / (5.0 * (hi - lo)) / NU_REF**4


def rayleigh_cross_section(edges_cm, mole_fractions: dict[str, float]) -> np.ndarray:
    """Mixture Rayleigh cross-section per molecule for each band [m2]."""
    s = sum(x * RAYLEIGH_532.get(g, 0.0) for g, x in mole_fractions.items())
    return s * band_mean_nu4(edges_cm)


@dataclass(frozen=True)
class CIATable:
    pair: tuple[str, str]
    T: np.ndarray            # (nT,) [K]
    alpha: np.ndarray        # (nT, nb) band-mean [cm5 molecule-2]

    def tau(self, x_a, x_b, p, dp, T, R_specific, gravity):
        """Layer optical depth (p, dp, T broadcast together), shape T.shape + (nb,)."""
        tt = jnp.asarray(self.T)
        al = jnp.asarray(self.alpha) * 1e-10                     # cm5 -> m5
        y = jnp.clip(T, tt[0], tt[-1])
        j = jnp.clip(jnp.searchsorted(tt, y) - 1, 0, tt.size - 2) if tt.size > 1 else 0
        if tt.size > 1:
            f = ((y - tt[j]) / (tt[j + 1] - tt[j]))[..., None]
            a = al[j] * (1 - f) + al[j + 1] * f
        else:
            a = al[0] * jnp.ones(T.shape + (al.shape[-1],))
        fac = x_a * x_b * p * dp * R_specific / (KB**2 * T * gravity)
        return a * fac[..., None]


# ------------------------------------------------------------------ MT_CKD water vapour continuum

MTCKD_FILE = "absco-ref_wv-mt-ckd.nc"
C2 = 1.4387769            # second radiation constant hc/k [cm K]


@dataclass(frozen=True, eq=False)
class WaterContinuum:
    """Water vapour self and foreign continuum (MT_CKD, Mlawer et al. 2012; AER, LBLRTM),
    band-averaged, as a gray optical depth per band added to every g-point.

    MT_CKD (mt_ckd_h2o_absco): the absorption coefficient per water molecule [cm2] is
        k = R(nu, T) [C_s(nu) (296/T)^n(nu) x_w + C_f(nu) (1 - x_w)] (p / 1013 hPa) (296 K / T)
    with the radiation term R = nu tanh(c2 nu / 2T), x_w the volume mixing ratio of water
    vapour and C_s, C_f the self and foreign coefficients at 296 K. The tables hold the band
    means of R C_s (296/T)^n and of R C_f on a temperature grid."""
    T: np.ndarray            # (nT,) [K]
    self_coef: np.ndarray    # (nT, nb) [cm2 molecule-1] at the reference density
    foreign_coef: np.ndarray  # (nT, nb)
    version: str = ""

    @classmethod
    def from_file(cls, path, edges_cm, T_grid=None):
        from scipy.io import netcdf_file
        T_grid = np.arange(100.0, 451.0, 10.0) if T_grid is None else np.asarray(T_grid)
        with netcdf_file(str(path), "r", mmap=False) as f:
            nu = np.asarray(f.variables["wavenumbers"][:], float)
            cs = np.asarray(f.variables["self_absco_ref"][:], float)
            cf = np.asarray(f.variables["for_absco_ref"][:], float)
            n = np.asarray(f.variables["self_texp"][:], float)
            title = f._attributes.get("Title", b"")
        title = title.decode() if isinstance(title, bytes) else str(title)
        edges = np.asarray(edges_cm, float)
        nb = edges.size - 1
        S = np.zeros((T_grid.size, nb))
        F = np.zeros((T_grid.size, nb))
        for b in range(nb):
            sel = (nu >= edges[b]) & (nu < edges[b + 1]) & (nu > 0)
            if not sel.any():
                continue
            v = nu[sel][None, :]
            T = T_grid[:, None]
            R = v * np.tanh(C2 * v / (2.0 * T))
            S[:, b] = (R * cs[sel] * (296.0 / T) ** n[sel]).mean(axis=1)
            F[:, b] = (R * cf[sel]).mean(axis=1)
        return cls(T=T_grid, self_coef=S, foreign_coef=F, version=title.strip())

    def tau(self, p, dp, T, q, gravity, molar_mass_dry):
        """Layer optical depth T.shape + (nb,) for specific humidity q [kg/kg]."""
        m_w = 18.015e-3
        x_w = (q / m_w) / (q / m_w + (1.0 - q) / molar_mass_dry)
        tt = jnp.asarray(self.T)
        y = jnp.clip(T, tt[0], tt[-1])
        j = jnp.clip(jnp.searchsorted(tt, y) - 1, 0, tt.size - 2)
        f = ((y - tt[j]) / (tt[j + 1] - tt[j]))[..., None]
        S = jnp.asarray(self.self_coef)
        F = jnp.asarray(self.foreign_coef)
        s = S[j] * (1 - f) + S[j + 1] * f
        fo = F[j] * (1 - f) + F[j + 1] * f
        rho = (p / 101300.0) * (296.0 / T)
        k = (s * x_w[..., None] + fo * (1.0 - x_w)[..., None]) * rho[..., None]   # cm2
        n_w = q * dp / gravity / (m_w / 6.02214076e23)                              # m-2
        return k * 1e-4 * n_w[..., None]
