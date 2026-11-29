"""Gray radiation (radiation stage R0, docs/developer-notes.md).

Shortwave: the atmosphere is transparent; stellar flux is absorbed at the surface
according to the surface albedo.

Longwave: one gray band, two-stream Schwarzschild equations with layer transmissivity
exp(-d_tau) (Frierson, Held & Zurita-Gotor 2006 style). The optical depth at a half
level is tau(sigma) = tau_surface * sigma**pressure_exponent, where an exponent of 2
mimics pressure broadening. tau_surface can scale with surface pressure to the power
``tau_ps_exponent`` relative to ``tau_ps_ref`` (so that a collapsing atmosphere loses
its greenhouse effect).

With a water cycle (M5 step 4b), water vapour can add optical depth,
d_tau = ``vapour_absorption`` q dp / g (a gray mass absorption coefficient [m2/kg], 0 by
default), and clouds act on both streams:

* longwave: the cloudy part c of a layer has the emissivity 1 - exp(-1.66 kappa W)
  (PlaSim), i.e. the layer transmissivity is multiplied by 1 - c (1 - exp(-1.66 kappa W));
* shortwave: the clear atmosphere stays transparent, the clouds reflect and absorb by the
  delta-Eddington adding solver in the five bands of CloudOptics.gray (one thermal band and
  Slingo's four stellar bands), weighted by the star's flux fractions.

This is a development scheme for testing the dynamics, surface and freeze-out without
spectral data. It is not meant to be quantitatively right for any real atmosphere.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from exogcm.radiation.solver import cloud_transmissivity, shortwave_fluxes

SIGMA_SB = 5.670374419e-8
CLOUD_DIFFUSIVITY = 1.66            # PlaSim's longwave cloud emissivity uses D = 1.66


@dataclass(frozen=True)
class GrayRadiation:
    tau_surface: float = 1.0
    pressure_exponent: float = 2.0
    tau_ps_ref: float = 1.0e5        # [Pa]
    tau_ps_exponent: float = 0.0     # 0: fixed optical depth; 1: proportional to ps
    vapour_absorption: float = 0.0   # [m2/kg] gray absorption of water vapour

    def longwave(self, sigmah, T, Ts, ps, q=None, gravity=None, clouds=None):
        """Return (up, down) longwave fluxes on half levels (nlev+1, nlat, nlon), index 0 = TOA.

        sigmah: lower half levels (nlev,); T: layer temperatures (nlev, nlat, nlon);
        Ts: surface temperature (nlat, nlon); ps: surface pressure (nlat, nlon).
        q, gravity: water vapour [kg/kg], for vapour_absorption; clouds: optional
        (optics, cover, path) with the cover and the in-cloud water path [kg m-2] per layer.
        """
        nlev = T.shape[0]
        sh = jnp.concatenate([jnp.zeros(1, T.dtype), jnp.asarray(sigmah, T.dtype)])
        tau0 = self.tau_surface * (ps / self.tau_ps_ref) ** self.tau_ps_exponent
        tau = sh[:, None, None] ** self.pressure_exponent * tau0[None]     # (nlev+1, ...)
        dtau = tau[1:] - tau[:-1]
        if self.vapour_absorption > 0 and q is not None:
            dp = (sh[1:] - sh[:-1])[:, None, None] * ps[None]
            dtau = dtau + self.vapour_absorption * q * dp / gravity
        trans = jnp.exp(-dtau)                                             # layer transmissivity
        if clouds is not None:
            optics, cover, path, *rest = clouds
            ice = rest[0] if rest else None
            lw_tau = optics.layer(path, ice)[3][..., 0]                    # the thermal band
            trans = trans * cloud_transmissivity(cover, lw_tau, CLOUD_DIFFUSIVITY)
        b = SIGMA_SB * T**4
        down = [jnp.zeros_like(Ts)]
        for k in range(nlev):
            down.append(down[-1] * trans[k] + (1.0 - trans[k]) * b[k])
        up = [SIGMA_SB * Ts**4]
        for k in range(nlev - 1, -1, -1):
            up.append(up[-1] * trans[k] + (1.0 - trans[k]) * b[k])
        return jnp.stack(up[::-1]), jnp.stack(down)

    def heating(self, sigmah, dsigma, T, Ts, ps, cp, gravity, q=None, clouds=None):
        """Longwave heating rate [K/s] per layer and the surface downward longwave flux.

        Returns (dT, lw_down_surface, olr).
        """
        up, down = self.longwave(sigmah, T, Ts, ps, q, gravity, clouds)
        net_down = down - up                                               # (nlev+1, ...)
        dp = jnp.asarray(dsigma, T.dtype)[:, None, None] * ps[None]
        dT = gravity / cp * (net_down[:-1] - net_down[1:]) / dp
        return dT, down[-1], up[0]

    @staticmethod
    def cloud_shortwave(clouds, mu0, flux_toa, albedo):
        """Stellar fluxes (down, up) on half levels [W m-2] through clouds in an otherwise
        transparent atmosphere. clouds = (optics, cover, path) as in longwave; mu0,
        flux_toa (normal to the beam), albedo: (nlat, nlon)."""
        optics, cover, path, *rest = clouds
        ice = rest[0] if rest else None
        dt = cover.dtype
        lit = mu0 > 0
        mu = jnp.where(lit, mu0, 1.0)[..., None]
        top = (jnp.where(lit, flux_toa * mu0, 0.0)[..., None]
               * jnp.asarray(optics.stellar_fractions, dt))                # (..., nb)
        tau_c, ssa, asym, _ = optics.layer(path, ice)                       # (nlev, ..., nb)
        zero = jnp.zeros_like(tau_c)
        cloud = (cover[..., None], tau_c, ssa, asym)
        d_dir, d_dif, up = shortwave_fluxes(zero, zero, zero, mu, albedo[..., None], top, cloud)
        return (d_dir + d_dif).sum(-1), up.sum(-1)
