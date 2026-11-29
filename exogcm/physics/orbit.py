"""Orbit and top-of-atmosphere insolation (simplified version of PlaSim radmod solang/orb_*).

Keplerian orbit with eccentricity, obliquity and the solar longitude of perihelion, and a
diurnal cycle from the planet's rotation. Optionally tidally locked (fixed substellar
point). Time t is in seconds since the start of the run, which starts at solar longitude
``ls0`` (degrees; 0 = northern spring equinox).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class Orbit:
    flux: float = 1367.0              # stellar flux at the semi-major axis [W m-2]
    year: float = 360.0 * 86400.0     # orbital period [s]
    eccentricity: float = 0.0
    obliquity: float = 23.44          # [deg]
    ls_perihelion: float = 282.9      # solar longitude of perihelion [deg] (Earth ~283)
    ls0: float = 0.0                  # solar longitude at t = 0 [deg]
    synchronous: bool = False         # tidally locked: substellar point fixed
    substellar_lon: float = 180.0     # [deg], used if synchronous
    diurnal_cycle: bool = True        # False: daily-mean insolation

    # -------------------------------------------------------------- orbit
    def _mean_anomaly_at(self, ls_deg: float) -> float:
        e = self.eccentricity
        nu = math.radians(ls_deg - self.ls_perihelion)
        E = 2.0 * math.atan(math.sqrt((1 - e) / (1 + e)) * math.tan(nu / 2.0))
        return E - e * math.sin(E)

    def position(self, t):
        """(solar longitude [rad], distance / semi-major axis) at time t [s]."""
        e = self.eccentricity
        M = self._mean_anomaly_at(self.ls0) + 2.0 * jnp.pi * t / self.year
        E = M
        for _ in range(8):                                 # Newton for Kepler's equation
            E = E - (E - e * jnp.sin(E) - M) / (1.0 - e * jnp.cos(E))
        nu = 2.0 * jnp.arctan2(jnp.sqrt(1 + e) * jnp.sin(E / 2), jnp.sqrt(1 - e) * jnp.cos(E / 2))
        r = 1.0 - e * jnp.cos(E)
        return nu + math.radians(self.ls_perihelion), r

    def declination(self, t):
        ls, _ = self.position(t)
        return jnp.arcsin(jnp.sin(math.radians(self.obliquity)) * jnp.sin(ls))

    # --------------------------------------------------------- insolation
    def geometry(self, t, mu, lon, sidereal_day: float):
        """(flux normal to the beam S/r^2, cosine of the zenith angle >= 0) on the grid.

        For daily-mean insolation the zenith cosine is set to 0.5 and the flux is scaled so
        that flux * cosz equals the daily-mean insolation.
        """
        q = self.insolation(t, mu, lon, sidereal_day)
        if self.synchronous or self.diurnal_cycle:
            _, r = self.position(t)
            s = self.flux / r**2
            return s * jnp.ones_like(q), q / s
        return 2.0 * q, jnp.where(q > 0, 0.5, 0.0)

    def insolation(self, t, mu, lon, sidereal_day: float):
        """TOA downward stellar flux [W m-2] on the grid (nlat, nlon).

        mu: sin(latitude) (nlat,); lon: longitude in radians (nlon,).
        """
        ls, r = self.position(t)
        dec = jnp.arcsin(jnp.sin(math.radians(self.obliquity)) * jnp.sin(ls))
        s = self.flux / r**2
        sinlat = mu[:, None]
        coslat = jnp.sqrt(1.0 - mu**2)[:, None]
        if self.synchronous:
            h = lon[None, :] - math.radians(self.substellar_lon)
            cosz = sinlat * jnp.sin(dec) + coslat * jnp.cos(dec) * jnp.cos(h)
            return s * jnp.maximum(cosz, 0.0)
        if not self.diurnal_cycle:
            tan_prod = jnp.clip(-jnp.tan(jnp.arcsin(mu))[:, None] * jnp.tan(dec), -1.0, 1.0)
            h0 = jnp.arccos(tan_prod)                    # half day length
            mean = (h0 * sinlat * jnp.sin(dec) + coslat * jnp.cos(dec) * jnp.sin(h0)) / jnp.pi
            return s * jnp.maximum(mean, 0.0) * jnp.ones((1, lon.size))
        solar_day = 1.0 / (1.0 / sidereal_day - 1.0 / self.year)
        # hour angle: noon at longitude 0 at t = 0
        h = lon[None, :] + 2.0 * jnp.pi * t / solar_day
        cosz = sinlat * jnp.sin(dec) + coslat * jnp.cos(dec) * jnp.cos(h)
        return s * jnp.maximum(cosz, 0.0)
