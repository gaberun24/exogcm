"""Exchange of atmospheric mass with the surface or with condensates (docs/developer-notes.md).

When a gas condenses in layer k (or sublimates from the surface) the column mass, and
with it the surface pressure, changes. In sigma coordinates every layer holds the fixed
fraction dsigma_k of the column, so the remaining air has to be redistributed over the
new layers. This module does that redistribution conservatively, column by column:

1. Layer k changes its mass by dm_k [kg m-2]. Mass that leaves takes its own u, v and T
   with it (intensive values of the remaining air are unchanged). Mass that is added
   arrives at rest (u = v = 0) with a given temperature (e.g. the surface temperature).
2. The surface pressure becomes ps' = ps + g * sum(dm).
3. The column is remapped onto the new layer masses dsigma_k ps' / g with a
   piecewise-constant conservative remap in the mass coordinate (top to bottom).

Conserved exactly (up to round-off): total mass, momentum sum(m u), sum(m v) and
sum(m T) apart from what the exchanged mass carries in or out. With a single specific
heat this is enthalpy conservation. The change of potential energy from moving air
vertically is not accounted for (small for the thin layers involved; revisit for very
large exchanges).

Latent heat is NOT handled here; the condensation scheme (M4) adds it separately.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp

from exogcm.dycore.core import Dycore, GridFields, GridTendencies


def _remap_column(edges_old, values, edges_new):
    """Conservative remap of a piecewise-constant profile (1 column).

    edges_*: (nlev+1,) cumulative mass from the top; values: (nvar, nlev).
    Returns layer means on the new layers, (nvar, nlev).
    """
    dm_old = jnp.diff(edges_old)
    cum = jnp.concatenate([jnp.zeros((values.shape[0], 1), values.dtype),
                           jnp.cumsum(values * dm_old[None], axis=1)], axis=1)
    F = jax.vmap(lambda c: jnp.interp(edges_new, edges_old, c))(cum)
    dm_new = jnp.diff(edges_new)
    return jnp.diff(F, axis=1) / dm_new[None]


def exchange_mass(dc: Dycore, g: GridFields, dm: jax.Array, t_source: jax.Array | None = None):
    """Apply layer mass changes dm (nlev, nlat, nlon) [kg m-2] to the grid state.

    Returns (u, v, T, ps) after the exchange and remap. Removal is limited to 99 % of a
    layer's mass.
    """
    grav = dc.params.gravity
    ds = jnp.asarray(dc.vgrid.dsigma, dtype=g.T.dtype)[:, None, None]
    m = ds * g.ps[None] / grav                                    # layer masses
    dm = jnp.maximum(dm, -0.99 * m)
    gain = jnp.maximum(dm, 0.0)
    m_after = m + dm
    t_src = g.T if t_source is None else jnp.broadcast_to(t_source, g.T.shape)
    # mixing of incoming mass (at rest, temperature t_src) with the remaining air
    u = (jnp.minimum(m, m_after) * g.u) / m_after
    v = (jnp.minimum(m, m_after) * g.v) / m_after
    T = (jnp.minimum(m, m_after) * g.T + gain * t_src) / m_after
    ps_new = g.ps + grav * dm.sum(0)

    nlev, nlat, nlon = g.T.shape
    flat = lambda x: x.reshape(x.shape[0], nlat * nlon).T         # (ncol, nlev)
    zero = jnp.zeros((nlat * nlon, 1), g.T.dtype)
    edges_old = jnp.concatenate([zero, jnp.cumsum(flat(m_after), axis=1)], axis=1)
    m_new = ds * ps_new[None] / grav
    edges_new = jnp.concatenate([zero, jnp.cumsum(flat(m_new), axis=1)], axis=1)
    vals = jnp.stack([flat(u), flat(v), flat(T)], axis=1)          # (ncol, 3, nlev)
    out = jax.vmap(_remap_column)(edges_old, vals, edges_new)      # (ncol, 3, nlev)
    back = lambda x: x.T.reshape(nlev, nlat, nlon)
    return back(out[:, 0]), back(out[:, 1]), back(out[:, 2]), ps_new


def exchange_tendencies(dc: Dycore, g: GridFields, dm: jax.Array,
                        t_source: jax.Array | None = None) -> GridTendencies:
    """The same exchange expressed as tendencies over one physics interval (2 dt, leapfrog)."""
    tau = dc.physics_interval
    u, v, T, ps = exchange_mass(dc, g, dm, t_source)
    return GridTendencies(du=(u - g.u) / tau, dv=(v - g.v) / tau, dT=(T - g.T) / tau,
                          dps=(ps - g.ps) / tau)


@dataclass(frozen=True)
class PrescribedMassSource:
    """Test physics: a prescribed layer mass source rate [kg m-2 s-1], (nlev, nlat, nlon)
    or broadcastable to it. Negative = condensation/removal."""

    rate: Callable[[Dycore, GridFields], jax.Array]
    t_source: float | None = None

    def __call__(self, dc: Dycore, g: GridFields) -> GridTendencies:
        dm = jnp.broadcast_to(self.rate(dc, g), g.T.shape) * dc.physics_interval
        ts = None if self.t_source is None else jnp.asarray(self.t_source, g.T.dtype)
        return exchange_tendencies(dc, g, dm, ts)
