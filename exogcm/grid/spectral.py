"""Spherical-harmonic transforms on a Gaussian grid (PlaSim legmod.f90 + fftmod.f90).

Grid fields have shape (..., nlat, nlon): latitudes north to south as in PlaSim,
longitudes lambda_j = 2 pi j / nlon. Spectral fields are complex, shape (..., ncoef),
ordered with zonal wavenumber m outer and total wavenumber n inner.

A real grid field f is represented as

    f(lambda, mu) = sum_{m,n} c_m Re[ s_n^m P_n^m(mu) exp(i m lambda) ],
    c_0 = 1, c_m = 2 for m > 0,

which is what ``numpy.fft.irfft`` of the Fourier coefficients times nlon gives.
Coefficients with m = 0 have a meaningless imaginary part that is kept at zero.

Everything here is non-dimensional (radius 1), like PlaSim's spectral fields.

Open item for the M1 comparison with Fortran: PlaSim's own FFT (fftmod.f90) may
scale the Fourier coefficients differently; the Legendre part matches PlaSim
exactly (same P normalisation, same weights, same ordering).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from exogcm.config import Config
from exogcm.grid.gaussian import gaussian_latitudes
from exogcm.grid.legendre import legendre_tables


def spectral_indices(truncation: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (m, n) integer arrays for each coefficient, in PlaSim order."""
    ms, ns = [], []
    for m in range(truncation + 1):
        for n in range(m, truncation + 1):
            ms.append(m)
            ns.append(n)
    return np.array(ms), np.array(ns)


@dataclass(frozen=True, eq=False)
class SpectralTransform:
    """Precomputed tables and transform operators for one ``Config``.

    Build once per configuration with :meth:`build`; the methods are pure functions
    of their array arguments and can be used inside ``jax.jit`` and ``jax.vmap``.
    """

    config: Config
    mu: jax.Array            # sin(lat), (nlat,)
    weights: jax.Array       # Gaussian weights, (nlat,), sum = 2
    m: jax.Array             # zonal wavenumber per coefficient, (ncoef,)
    n: jax.Array             # total wavenumber per coefficient, (ncoef,)
    P: jax.Array             # P_n^m(mu_l), (nlat, ncoef)
    H: jax.Array             # (1 - mu^2) dP/dmu, (nlat, ncoef)
    _wP: jax.Array = field(repr=False)        # weights * P, for analysis
    _wH_cos2: jax.Array = field(repr=False)   # weights * H / (1 - mu^2)
    _wP_cos2: jax.Array = field(repr=False)   # weights * P / (1 - mu^2)

    @classmethod
    def build(cls, config: Config) -> "SpectralTransform":
        mu, w = gaussian_latitudes(config.nlat)
        P, H = legendre_tables(mu, config.truncation)
        m, n = spectral_indices(config.truncation)
        cos2 = 1.0 - mu * mu
        dt = config.real_dtype
        a = lambda x: jnp.asarray(x, dtype=dt)
        return cls(config=config, mu=a(mu), weights=a(w),
                   m=jnp.asarray(m), n=jnp.asarray(n), P=a(P), H=a(H),
                   _wP=a(w[:, None] * P),
                   _wH_cos2=a((w / cos2)[:, None] * H),
                   _wP_cos2=a((w / cos2)[:, None] * P))

    # ------------------------------------------------------------------ basics

    @property
    def lon(self) -> np.ndarray:
        """Longitudes in radians, (nlon,)."""
        return 2.0 * np.pi * np.arange(self.config.nlon) / self.config.nlon

    @property
    def lat_deg(self) -> np.ndarray:
        """Latitudes in degrees, north to south, (nlat,)."""
        return np.degrees(np.arcsin(np.asarray(self.mu)))

    def _fourier(self, grid: jax.Array) -> jax.Array:
        """Grid (..., nlat, nlon) -> Fourier coefficients (..., nlat, T+1)."""
        fc = jnp.fft.rfft(grid, axis=-1) / self.config.nlon
        return fc[..., : self.config.truncation + 1]

    def _inverse_fourier(self, fc: jax.Array) -> jax.Array:
        """Fourier coefficients (..., nlat, T+1) -> grid (..., nlat, nlon)."""
        nlon = self.config.nlon
        full = jnp.zeros(fc.shape[:-1] + (nlon // 2 + 1,), dtype=fc.dtype)
        full = full.at[..., : fc.shape[-1]].set(fc)
        return jnp.fft.irfft(full * nlon, n=nlon, axis=-1)

    def _scatter_m(self, coef_by_lat: jax.Array) -> jax.Array:
        """(..., nlat, ncoef) per-coefficient Fourier values -> (..., nlat, T+1) by m."""
        T1 = self.config.truncation + 1
        out = jnp.zeros(coef_by_lat.shape[:-1] + (T1,), dtype=coef_by_lat.dtype)
        return out.at[..., self.m].add(coef_by_lat)

    def _zero_m0_imag(self, spec: jax.Array) -> jax.Array:
        return jnp.where(self.m == 0, spec.real.astype(spec.dtype), spec)

    # -------------------------------------------------------------- transforms

    def grid_to_spec(self, grid: jax.Array) -> jax.Array:
        """Analysis: real grid (..., nlat, nlon) -> spectral (..., ncoef). (PlaSim gp2fc + fc2sp)"""
        fc = self._fourier(grid)[..., self.m]                    # (..., nlat, ncoef)
        spec = jnp.einsum("...lk,lk->...k", fc, self._wP)
        return self._zero_m0_imag(spec)

    def spec_to_grid(self, spec: jax.Array) -> jax.Array:
        """Synthesis: spectral (..., ncoef) -> real grid (..., nlat, nlon). (PlaSim sp2fc + fc2gp)"""
        per_coef = spec[..., None, :] * self.P                   # (..., nlat, ncoef)
        return self._inverse_fourier(self._scatter_m(per_coef))

    def spec_to_grid_dmu(self, spec: jax.Array) -> jax.Array:
        """Grid of (1 - mu^2) d/dmu of a spectral field. (PlaSim sp2fcdmu + fc2gp)"""
        per_coef = spec[..., None, :] * self.H
        return self._inverse_fourier(self._scatter_m(per_coef))

    def spec_to_grid_dlon(self, spec: jax.Array) -> jax.Array:
        """Grid of d/dlambda of a spectral field."""
        return self.spec_to_grid(1j * self.m * spec)

    # ------------------------------------------------------- spectral operators

    @property
    def laplacian_eigenvalues(self) -> jax.Array:
        """-n(n+1) for each coefficient (unit sphere)."""
        n = self.n.astype(self.config.real_dtype)
        return -n * (n + 1.0)

    def laplacian(self, spec: jax.Array) -> jax.Array:
        return spec * self.laplacian_eigenvalues

    def inverse_laplacian(self, spec: jax.Array) -> jax.Array:
        """Inverse Laplacian; the global mean (n = 0) is set to zero."""
        ev = self.laplacian_eigenvalues
        safe = jnp.where(self.n == 0, 1.0, ev)
        return jnp.where(self.n == 0, 0.0, spec / safe)

    # ------------------------------------------------------ wind <-> vort/div

    def vortdiv_to_uv(self, vort: jax.Array, div: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Relative vorticity and divergence (spectral) -> U = u cos(phi), V = v cos(phi) (grid).

        U = d chi/d lambda - (1 - mu^2) d psi/d mu,
        V = d psi/d lambda + (1 - mu^2) d chi/d mu,
        with psi = inverse_laplacian(vort), chi = inverse_laplacian(div). (PlaSim dv2uv)
        """
        psi = self.inverse_laplacian(vort)
        chi = self.inverse_laplacian(div)
        U = self.spec_to_grid_dlon(chi) - self.spec_to_grid_dmu(psi)
        V = self.spec_to_grid_dlon(psi) + self.spec_to_grid_dmu(chi)
        return U, V

    def uv_to_vortdiv(self, U: jax.Array, V: jax.Array) -> tuple[jax.Array, jax.Array]:
        """U = u cos(phi), V = v cos(phi) (grid) -> relative vorticity and divergence (spectral).

        vort = 1/(1-mu^2) [dV/dlambda - (1-mu^2) dU/dmu],
        div  = 1/(1-mu^2) [dU/dlambda + (1-mu^2) dV/dmu];
        the mu-derivatives are moved onto P by integration by parts. (PlaSim uv2dv)
        """
        fU = self._fourier(U)[..., self.m]
        fV = self._fourier(V)[..., self.m]
        im = 1j * self.m
        vort = (jnp.einsum("...lk,lk->...k", im * fV, self._wP_cos2)
                + jnp.einsum("...lk,lk->...k", fU, self._wH_cos2))
        div = (jnp.einsum("...lk,lk->...k", im * fU, self._wP_cos2)
               - jnp.einsum("...lk,lk->...k", fV, self._wH_cos2))
        return self._zero_m0_imag(vort), self._zero_m0_imag(div)
