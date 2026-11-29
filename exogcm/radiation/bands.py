"""Spectral bands, g-point quadrature and band-integrated Planck / stellar weights.

Bands are given by wavenumber edges [cm-1], ascending. Within each band the k-distribution
is sampled at ``ng`` g-points with weights summing to 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

H = 6.62607015e-34
C = 2.99792458e8
KB = 1.380649e-23
SIGMA_SB = 5.670374419e-8


def gauss_g_points(ng: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre points and weights on g in [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(ng)
    return 0.5 * (x + 1.0), 0.5 * w


def planck_wavenumber(nu_cm, T):
    """Spectral radiance B_nu per wavenumber [W m-2 sr-1 (cm-1)-1]."""
    nu = np.asarray(nu_cm) * 100.0                         # m-1
    with np.errstate(over="ignore"):
        x = H * C * nu / (KB * np.asarray(T))
        b = 2.0 * H * C**2 * nu**3 / np.expm1(x)
    return np.nan_to_num(b) * 100.0                         # per cm-1


def band_flux_fraction(edges_cm, T, nsub: int = 400) -> np.ndarray:
    """Fraction of sigma T^4 emitted in each band (Planck integrated over the band)."""
    edges = np.asarray(edges_cm, dtype=np.float64)
    out = np.zeros(edges.size - 1)
    for b in range(edges.size - 1):
        lo, hi = max(edges[b], 1e-3), edges[b + 1]
        nu = np.geomspace(lo, hi, nsub) if hi / lo > 10 else np.linspace(lo, hi, nsub)
        out[b] = np.pi * np.trapezoid(planck_wavenumber(nu, T), nu) / (SIGMA_SB * T**4)
    return out


@dataclass(frozen=True)
class BandSet:
    edges: np.ndarray            # (nb+1,) wavenumber edges [cm-1]
    g: np.ndarray                # (ng,) g-points
    gw: np.ndarray               # (ng,) g weights, sum 1
    t_table: np.ndarray          # temperature grid for the Planck table [K]
    planck_table: np.ndarray     # (nT, nb) band-integrated hemispheric flux pi*B [W m-2]

    @classmethod
    def build(cls, edges_cm, ng: int = 8, t_min: float = 10.0, t_max: float = 2000.0,
              dt: float = 1.0) -> "BandSet":
        edges = np.asarray(edges_cm, dtype=np.float64)
        if np.any(np.diff(edges) <= 0):
            raise ValueError("band edges must be strictly increasing")
        g, gw = gauss_g_points(ng)
        T = np.arange(t_min, t_max + dt, dt)
        table = np.stack([band_flux_fraction(edges, t, nsub=200) * SIGMA_SB * t**4 for t in T])
        return cls(edges=edges, g=g, gw=gw, t_table=T, planck_table=table)

    @property
    def nb(self) -> int:
        return self.edges.size - 1

    @property
    def ng(self) -> int:
        return self.g.size

    @property
    def centres(self) -> np.ndarray:
        return 0.5 * (self.edges[1:] + self.edges[:-1])

    def planck(self, T):
        """Band-integrated hemispheric emission pi*B_band(T) [W m-2], shape T.shape + (nb,)."""
        tt = jnp.asarray(self.t_table, dtype=jnp.result_type(T, jnp.float32))
        tab = jnp.asarray(self.planck_table, dtype=tt.dtype)
        Tc = jnp.clip(T, tt[0], tt[-1])
        i = jnp.clip(jnp.searchsorted(tt, Tc) - 1, 0, tt.size - 2)
        f = (Tc - tt[i]) / (tt[i + 1] - tt[i])
        return tab[i] * (1.0 - f)[..., None] + tab[i + 1] * f[..., None]

    def stellar_fractions(self, t_eff: float) -> np.ndarray:
        """Fraction of a blackbody star's flux in each band."""
        return band_flux_fraction(self.edges, t_eff, nsub=800)


# Default band layouts (wavenumber edges in cm-1).
# Longwave/shortwave split is not imposed: every band carries both thermal emission and
# stellar flux, so cool and hot stars and hot planets are treated alike.
DEFAULT_EDGES = np.array([1e-2, 100, 250, 400, 500, 600, 700, 800, 900, 1000, 1150, 1300,
                          1500, 1800, 2200, 2700, 3300, 4000, 5000, 6500, 8000, 10000, 13000,
                          17000, 22000, 30000, 50000], dtype=np.float64)
