"""Held & Suarez (1994) idealised forcing for testing dry dynamical cores.

Held, I. M., Suarez, M. J. (1994): A proposal for the intercomparison of the dynamical
cores of atmospheric general circulation models. Bull. Amer. Meteor. Soc. 75, 1825-1830.

Newtonian relaxation of temperature towards a zonally symmetric equilibrium profile and
Rayleigh friction in the boundary layer (sigma > 0.7). Not a physical parameterisation:
it exists only to check the dynamical core (docs/developer-notes.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from exogcm.dycore.core import Dycore, GridFields, GridTendencies

DAY = 86400.0


@dataclass(frozen=True)
class HeldSuarez:
    k_f: float = 1.0 / DAY          # boundary-layer friction rate
    k_a: float = 1.0 / (40 * DAY)   # free-atmosphere relaxation rate
    k_s: float = 1.0 / (4 * DAY)    # surface relaxation rate at the equator
    sigma_b: float = 0.7
    delta_T_y: float = 60.0         # equator-pole temperature difference [K]
    delta_theta_z: float = 10.0     # static stability parameter [K]
    T_surface_eq: float = 315.0     # [K]
    T_min: float = 200.0            # [K]
    p0: float = 1.0e5               # [Pa]

    def equilibrium_temperature(self, dc: Dycore, ps):
        sigma = jnp.asarray(dc.vgrid.sigma, dtype=ps.dtype)[:, None, None]
        mu = dc.tr.mu[None, :, None]
        p = sigma * ps[None]
        x = p / self.p0
        teq = (self.T_surface_eq - self.delta_T_y * mu**2
               - self.delta_theta_z * jnp.log(x) * (1.0 - mu**2)) * x ** dc.params.kappa
        return jnp.maximum(self.T_min, teq)

    def __call__(self, dc: Dycore, g: GridFields) -> GridTendencies:
        sigma = jnp.asarray(dc.vgrid.sigma, dtype=g.T.dtype)[:, None, None]
        cos2 = (1.0 - dc.tr.mu**2)[None, :, None]
        ramp = jnp.maximum(0.0, (sigma - self.sigma_b) / (1.0 - self.sigma_b))
        k_v = self.k_f * ramp
        k_t = self.k_a + (self.k_s - self.k_a) * ramp * cos2**2
        teq = self.equilibrium_temperature(dc, g.ps)
        return GridTendencies(du=-k_v * g.u, dv=-k_v * g.v, dT=-k_t * (g.T - teq))
