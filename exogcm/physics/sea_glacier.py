"""Sea glaciers: the flow of thick floating sea ice (M5), after Goodman and Pierrehumbert
(2003, JGR 108, 3313) and Tziperman et al. (2012).

Ice thicker than ``flow_thickness`` (default 20 m) spreads under its own weight like a
floating ice shelf: with Glen's flow law (n = 3) a freely floating slab of thickness h
spreads at the strain rate

    div u = A (rho' g h / 4)^n,      rho' = rho_i (1 - rho_i / rho_w)

(Weertman 1957; rho' g h is the weight of the part standing out of the water). The ice
velocity is taken as irrotational, u = grad phi with lap phi = div u, solved spectrally on
the sphere. The spreading ice goes where there is no thick ice: the sea cells with open
water or pack ice take it up evenly (div u < 0 there, so that the divergence integrates to
zero over the sphere, as the Poisson equation requires). So the ice flows towards the open
sea, the faster the softer and thicker the ice it leaves behind, and melts there or piles
up; the stiff ice of a cold night side is not pushed about. Where the ice is thick
everywhere, the mean spreading is removed instead (it can go nowhere). The thickness then
moves with that velocity, upwind and in flux form on the model's cells, only between sea
cells (so the ice volume is conserved by the flow).
Thin pack ice (below ``flow_thickness``) does not flow; ocean drift of sea ice is not
included.

The rate factor A depends strongly on the ice temperature (Cuffey and Paterson 2010:
3.5e-25 Pa^-3 s^-1 at -10 C, an Arrhenius law with 60 kJ/mol below and 115 kJ/mol above
it; ten times stiffer at -30 C, a hundred thousand times at -95 C). The slab is as cold as
the surface at its top and at the freezing point at its base; with a linear temperature
profile between them the flow follows the depth-mean stiffness, mean(A^(-1/n))^(-n)
(``rate``; as in Goodman and Pierrehumbert). So the ice of a warm coast is soft and that of
the night side of a tidally locked planet (-95 C, say) hardly flows: with the
-10 C value everywhere a 1.7 km sheet would spread by more than its width in a year. The
law gives realistic rates for ice shelves (a 250 m shelf at -10 C spreads by about 2e-3 per
year, like the Ross Ice Shelf). The thickness of a sea glacier is set by this flow against
the freezing at its base. Speeds are capped at ``max_speed`` (default 0.05 m/s) for
numerical safety only.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True, eq=False)
class SeaGlacier:
    mask: np.ndarray                 # (nlat, nlon) True on sea cells
    area: np.ndarray                 # (nlat, nlon) cell areas [m2]
    lx: np.ndarray                   # (nlat, 1) length of the zonal faces [m]
    ly: np.ndarray                   # (nlat-1, 1) length of the meridional faces [m]
    open_x: np.ndarray               # (nlat, nlon) sea on both sides of the east face
    open_y: np.ndarray               # (nlat-1, nlon) sea on both sides of the south face
    radius: float
    gravity: float
    flow_thickness: float = 20.0     # m
    rate_factor: float = 3.5e-25     # Pa^-3 s^-1, at the reference temperature
    reference_temperature: float = 263.15
    activation_cold: float = 6.0e4   # J/mol below the reference temperature
    activation_warm: float = 11.5e4  # ... above it
    base_temperature: float = 271.25  # K, the freezing point at the base of the ice
    n: int = 3
    ice_density: float = 917.0
    water_density: float = 1025.0
    max_speed: float = 0.05          # m/s, a numerical safety cap (1600 km per year)

    @staticmethod
    def build(mask, lat_edges_deg, radius, gravity, **kw):
        mask = np.asarray(mask, bool)
        nlat, nlon = mask.shape
        e = np.radians(np.asarray(lat_edges_deg, float))          # north to south
        dl = 2 * np.pi / nlon
        area = (radius**2 * dl * (np.sin(e[:-1]) - np.sin(e[1:])))[:, None] * np.ones(nlon)
        lx = (radius * (e[:-1] - e[1:]))[:, None]
        ly = (radius * np.cos(e[1:-1]) * dl)[:, None]
        open_x = mask & np.roll(mask, -1, axis=1)
        open_y = mask[:-1] & mask[1:]
        return SeaGlacier(mask, area, lx, ly, open_x, open_y, float(radius), float(gravity), **kw)

    def rate(self, Ts):
        """Depth-mean rate factor [Pa^-n s^-1] of ice with the surface temperature Ts [K] and
        its base at the freezing point (linear profile; the mean is of the stiffness
        A^(-1/n)). Ts None: the reference value everywhere."""
        if Ts is None:
            return self.rate_factor
        x, w = np.polynomial.legendre.leggauss(8)
        x, w = 0.5 * (x + 1.0), 0.5 * w                           # nodes and weights on [0, 1]
        Tb, T0 = self.base_temperature, self.reference_temperature
        top = jnp.clip(Ts, 50.0, Tb)
        stiff = 0.0
        for xi, wi in zip(x, w):
            T = top + (Tb - top) * float(xi)
            Q = jnp.where(T < T0, self.activation_cold, self.activation_warm)
            A = self.rate_factor * jnp.exp(-Q / 8.314462618 * (1.0 / T - 1.0 / T0))
            stiff = stiff + float(wi) * A ** (-1.0 / self.n)
        return stiff ** (-float(self.n))

    def spreading_rate(self, h, Ts=None):
        """Strain rate div u [1/s] of ice thicker than the flow threshold (Ts: the surface
        temperature of the ice, for its stiffness; None: ice at the reference temperature)."""
        rho_p = self.ice_density * (1.0 - self.ice_density / self.water_density)
        thick = jnp.where(jnp.asarray(self.mask) & (h > self.flow_thickness), h, 0.0)
        return self.rate(Ts) * (rho_p * self.gravity * thick / 4.0) ** self.n

    def velocity(self, h, tr, Ts=None):
        """Ice velocity (u east, v north) [m/s] on the model grid (tr: SpectralTransform)."""
        rate = self.spreading_rate(h, Ts)
        area = jnp.asarray(self.area, h.dtype)
        free = jnp.asarray(self.mask) & ~(h > self.flow_thickness)   # sea without thick ice
        a_free, a_all, source = (area * free).sum(), area.sum(), (area * rate).sum()
        sink = jnp.where(a_free > 1e-3 * a_all, jnp.where(free, source / jnp.maximum(a_free, 1.0), 0.0),
                         source / a_all)
        div = tr.grid_to_spec(rate - sink)
        U, V = tr.vortdiv_to_uv(jnp.zeros_like(div), div)          # u cos(lat) on a unit sphere
        cos = jnp.sqrt(1.0 - jnp.asarray(tr.mu, h.dtype) ** 2)[:, None]
        u, v = self.radius * U / cos, self.radius * V / cos
        speed = jnp.sqrt(u**2 + v**2)
        f = jnp.minimum(1.0, self.max_speed / jnp.maximum(speed, 1e-30))
        return u * f, v * f

    def advect(self, h, u, v, dt):
        """Move the thickness [m] with the ice velocity over dt (upwind, flux form)."""
        hf = jnp.where(jnp.asarray(self.mask) & (h > self.flow_thickness), h, 0.0)
        # east faces
        ue = 0.5 * (u + jnp.roll(u, -1, axis=1))
        Fx = jnp.where(jnp.asarray(self.open_x),
                       ue * jnp.where(ue > 0, hf, jnp.roll(hf, -1, axis=1)), 0.0) \
            * jnp.asarray(self.lx, h.dtype)
        # faces between row j and j+1 (rows north to south): northward v carries row j+1 up
        vn = 0.5 * (v[:-1] + v[1:])
        Fy = jnp.where(jnp.asarray(self.open_y), vn * jnp.where(vn > 0, hf[1:], hf[:-1]), 0.0) \
            * jnp.asarray(self.ly, h.dtype)
        net = jnp.roll(Fx, 1, axis=1) - Fx
        net = net.at[:-1].add(Fy).at[1:].add(-Fy)
        dh = dt * net / jnp.asarray(self.area, h.dtype)
        return jnp.where(jnp.asarray(self.mask), jnp.maximum(h + dh, 0.0), h)
