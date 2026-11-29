"""Vertical sigma grid and semi-implicit matrices (PlaSim plasim.f90: initpm, initsi, makebm).

All arrays are level-first, index 0 = top level, like PlaSim's index 1. Computed on the
host in float64. Temperatures here are non-dimensional (divided by ct = cv^2 / R).

Vertical discretisation: Simmons & Burridge (1981) energy/angular-momentum conserving
scheme in sigma coordinates; semi-implicit scheme after Hoskins & Simmons (1975).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sigma_half_levels(nlev: int, kind: str = "plasim") -> np.ndarray:
    """Lower half-level sigma values, (nlev,), the last one is 1.

    kind = "plasim": PlaSim default (neqsig = 0), sigma_h = 0.75 s + 1.75 s^3 - 1.5 s^4
    kind = "equidistant": sigma_h = k / nlev (neqsig = 1)
    """
    s = np.arange(1, nlev + 1, dtype=np.float64) / nlev
    if kind == "plasim":
        return 0.75 * s + 1.75 * s**3 - 1.5 * s**4
    if kind == "equidistant":
        return s
    raise ValueError(f"unknown sigma level kind {kind!r}")


@dataclass(frozen=True)
class VerticalGrid:
    sigmah: np.ndarray   # lower half levels, (nlev,)
    dsigma: np.ndarray   # layer thickness, (nlev,)
    sigma: np.ndarray    # full levels (PlaSim: mid-point of half levels), (nlev,)
    rdsig: np.ndarray    # 0.5 / dsigma

    @classmethod
    def build(cls, nlev: int, kind: str = "plasim") -> "VerticalGrid":
        sigmah = sigma_half_levels(nlev, kind)
        dsigma = np.diff(np.concatenate([[0.0], sigmah]))
        sigma = 0.5 * (np.concatenate([[0.0], sigmah[:-1]]) + sigmah)
        return cls(sigmah=sigmah, dsigma=dsigma, sigma=sigma, rdsig=0.5 / dsigma)

    @property
    def nlev(self) -> int:
        return self.sigmah.size


@dataclass(frozen=True)
class SemiImplicitMatrices:
    """Matrices g, c, tau and the vectors tkp, t01s2 of PlaSim's initsi."""

    g: np.ndarray        # hydrostatic matrix: phi - phi_s = g^T T   (nlev, nlev)
    c: np.ndarray        # (nlev, nlev)
    tau: np.ndarray      # linearised energy conversion  (nlev, nlev)
    tkp: np.ndarray      # kappa * t0, (nlev,)
    t01s2: np.ndarray    # t0[k+1] - t0[k], last = 0, (nlev,)

    @classmethod
    def build(cls, vgrid: VerticalGrid, t0: np.ndarray, kappa: float) -> "SemiImplicitMatrices":
        """Direct transcription of initsi (plasim.f90:1709), 1-based loops kept."""
        N = vgrid.nlev
        sh, ds, rdsig = vgrid.sigmah, vgrid.dsigma, vgrid.rdsig
        t0 = np.asarray(t0, dtype=np.float64)
        tkp = kappa * t0
        t01s2 = np.zeros(N)
        t01s2[: N - 1] = t0[1:] - t0[:-1]

        zalp = np.zeros(N)
        zalp[1:] = np.log(sh[1:]) - np.log(sh[:-1])

        g = np.zeros((N, N))
        g[0, 0] = 1.0
        for j in range(1, N):
            g[j, j] = 1.0 - zalp[j] * sh[j - 1] / ds[j]
            g[j, :j] = zalp[j]

        c = np.zeros((N, N))
        for j in range(N):
            c[j, :] = g[:, j] * (ds[j] / ds)

        tau = np.zeros((N, N))
        zt01s2 = t01s2[0]
        zsig = sh[0]
        tau[0, 0] = 0.5 * zt01s2 * (zsig - 1.0) + tkp[0]
        tau[1:, 0] = 0.5 * zt01s2 * ds[1:]
        for jlev in range(2, N + 1):              # 1-based as in Fortran
            zttm, zsigm = zt01s2, zsig
            zt01s2, zsig = t01s2[jlev - 1], sh[jlev - 1]
            for jlev2 in range(1, N + 1):
                ztm = 1.0 if jlev2 <= jlev else 0.0
                ztmm = 1.0 if jlev2 < jlev else 0.0
                ztau = zttm * (zsigm - ztmm)
                if jlev < N:
                    ztau += zt01s2 * (zsig - ztm)
                ztau *= rdsig[jlev - 1] * ds[jlev2 - 1]
                if jlev2 <= jlev:
                    ztau += tkp[jlev - 1] * c[jlev2 - 1, jlev - 1]
                tau[jlev2 - 1, jlev - 1] = ztau
        return cls(g=g, c=c, tau=tau, tkp=tkp, t01s2=t01s2)


def reference_temperature_profile(vgrid: VerticalGrid, kind: str = "isothermal",
                                  t_surface: float = 250.0) -> np.ndarray:
    """Reference profile t0 [K] for the semi-implicit linearisation, (nlev,).

    PlaSim's default is isothermal 250 K (plasimmod.f90: t0 = 250). For very cold or hot
    atmospheres this must be changed (docs/developer-notes.md).
    """
    if kind == "isothermal":
        return np.full(vgrid.nlev, float(t_surface))
    raise ValueError(f"unknown reference profile {kind!r}")
