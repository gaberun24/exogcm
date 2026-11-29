"""Two-layer slab ocean with Ekman heat transport and diffusion (M5), after Codron (2012,
Clim. Dyn. 38, 379) and the dynamical slab ocean of the Generic-PCM (Bhatnagar et al. 2026,
arXiv:2604.14342; without its Gent-McWilliams and Sverdrup terms).

On the ocean cells the slab is split into a **surface (mixed) layer** (default 50 m), which
exchanges heat with the atmosphere and the sea ice, and a **deep layer** (default 150 m)
below it. Per time step:

* **Ekman mass transport** of the surface layer from the surface wind stress tau
  (the drag the atmosphere feels), with a linear friction eps that removes the
  singularity at the equator (Codron eq. 3):
      M_x = (eps tau_x + f tau_y) / (eps^2 + f^2),  M_y = (eps tau_y - f tau_x) / (eps^2 + f^2)
  [kg m-1 s-1], eps = 1e-5 s-1 (the transition where f = eps is at 4 deg on Earth; on a
  slowly rotating planet the transport is frictional, along the wind). The deep layer
  carries the opposite return flow, and the divergence of the surface flow is an
  up- or downwelling W between the layers. Surface heat is carried at the surface
  temperature, the return flow at the deep one, the vertical flux upstream (upwelling
  brings deep water, downwelling takes surface water). Interface temperatures: upstream
  in longitude, centred in latitude (Codron). Nothing crosses a coast.
* **Horizontal diffusion** of both layers, D = 25000 m2 s-1 x 50 m / (total depth) (Codron:
  the vertically integrated transport is then about independent of the layer depths).
* **Convective adjustment**: where the surface layer is colder than the deep one, the two
  mix (this also brings deep heat up under the sea ice, where it melts the ice).

The result is a heat flux into the surface layer [W m-2], which the sea ice step (or the
slab update) adds like a flux from below, and the new deep temperature. In shallow seas
the layers are thinner (surface layer at most the depth, deep layer what is left); with
less than 10 m of deep layer a cell has no Ekman transport. Heat is conserved exactly by
the transport (flux form on the model's Gaussian cells).

The liquid (density, heat capacity, freezing point) is a parameter: sea water now; a
methane sea (Titan) would need its own sea ice (solid methane sinks) and water cycle.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

LIQUIDS = {
    # sea water at 35 psu (PlaSim TFREEZE); density and heat capacity as for the slab
    "water": {"density": 1025.0, "heat_capacity": 3990.0, "freezing_point": 271.25},
}
MIN_DEEP = 10.0          # m: a cell needs this much deep layer for Ekman transport


@dataclass(frozen=True, eq=False)
class Ocean:
    mask: np.ndarray                 # (nlat, nlon) True on ocean cells
    surface_depth: np.ndarray        # (nlat, nlon) m, surface layer thickness
    deep_depth: np.ndarray           # (nlat, nlon) m, deep layer thickness (0: none)
    lat: np.ndarray                  # (nlat,) rad, cell centres (north to south)
    lat_edges: np.ndarray            # (nlat+1,) rad, cell edges with the Gaussian areas
    radius: float                    # m
    rotation: float                  # Omega [s-1]
    diffusivity: float = 6250.0      # m2 s-1
    damping: float = 1.0e-5          # eps [s-1]
    density: float = 1025.0
    heat_capacity: float = 3990.0
    freezing_point: float = 271.25
    geometry: dict = field(default_factory=dict, repr=False)

    @staticmethod
    def build(mask, depth, lat_edges_deg, lat_deg, radius, rotation, surface_m=50.0,
              deep_m=150.0, diffusivity=None, damping=1.0e-5, liquid="water"):
        """Ocean on the model grid; depth: mean ocean depth of each cell [m] (0 or less:
        unknown, taken as deep)."""
        mask = np.asarray(mask, bool)
        d = np.asarray(depth, float)
        d = np.where(d > 0, d, np.inf)
        hs = np.where(mask, np.minimum(surface_m, d), 0.0)
        hd = np.where(mask, np.clip(d - surface_m, 0.0, deep_m), 0.0)
        if diffusivity is None:
            diffusivity = 25000.0 * 50.0 / (surface_m + deep_m)
        props = LIQUIDS[liquid]
        o = Ocean(mask=mask, surface_depth=hs, deep_depth=hd,
                  lat=np.radians(np.asarray(lat_deg, float)),
                  lat_edges=np.radians(np.asarray(lat_edges_deg, float)), radius=float(radius),
                  rotation=float(rotation), diffusivity=float(diffusivity),
                  damping=float(damping), **props)
        o.geometry.update(o._geometry())
        return o

    # ------------------------------------------------------------ grid geometry

    def _geometry(self):
        nlat, nlon = self.mask.shape
        R, dl = self.radius, 2.0 * np.pi / nlon
        phi_e = self.lat_edges                                   # north to south
        area = (R**2 * dl * (np.sin(phi_e[:-1]) - np.sin(phi_e[1:])))[:, None] * np.ones(nlon)
        # zonal interfaces: between (j, i) and (j, i+1)
        lx = (R * (phi_e[:-1] - phi_e[1:]))[:, None] * np.ones(nlon)
        dx = (R * np.cos(self.lat) * dl)[:, None] * np.ones(nlon)
        wet = self.mask
        open_x = wet & np.roll(wet, -1, axis=1)
        # meridional interfaces: between row j and j+1 (to the south), at phi_e[j+1]
        ly = (R * np.cos(phi_e[1:-1]) * dl)[:, None] * np.ones(nlon)
        dy = (R * (self.lat[:-1] - self.lat[1:]))[:, None] * np.ones(nlon)
        open_y = wet[:-1] & wet[1:]
        deep = self.deep_depth >= MIN_DEEP
        ek_x = open_x & deep & np.roll(deep, -1, axis=1)
        ek_y = open_y & deep[:-1] & deep[1:]
        f_c = 2.0 * self.rotation * np.sin(self.lat)             # rows
        f_e = 2.0 * self.rotation * np.sin(phi_e[1:-1])          # meridional interfaces
        hs, hd = self.surface_depth, self.deep_depth
        # diffusive conductance [m3 s-1] per layer (thinner side of each interface)
        D = self.diffusivity
        kx_s = np.where(open_x, D * np.minimum(hs, np.roll(hs, -1, 1)) * lx / dx, 0.0)
        kx_d = np.where(open_x, D * np.minimum(hd, np.roll(hd, -1, 1)) * lx / dx, 0.0)
        ky_s = np.where(open_y, D * np.minimum(hs[:-1], hs[1:]) * ly / dy, 0.0)
        ky_d = np.where(open_y, D * np.minimum(hd[:-1], hd[1:]) * ly / dy, 0.0)
        return dict(area=area, lx=lx, ly=ly, ek_x=ek_x, ek_y=ek_y, f_c=f_c, f_e=f_e,
                    kx_s=kx_s, kx_d=kx_d, ky_s=ky_s, ky_d=ky_d)

    def stability(self, dt):
        """Largest explicit diffusion number D dt / dx^2 (< 0.25 needed)."""
        g = self.geometry
        cap_s = np.maximum(self.surface_depth * g["area"], 1e-30)
        num = (g["kx_s"] + np.roll(g["kx_s"], 1, 1)) * dt / cap_s
        return float(np.max(np.where(self.mask, num, 0.0)))

    def capacity(self):
        """Heat capacities [J m-2 K-1] of the two layers."""
        rc = self.density * self.heat_capacity
        return rc * self.surface_depth, rc * self.deep_depth

    # ------------------------------------------------------------ transports

    def mass_flux(self, taux, tauy):
        """Ekman mass flux of the surface layer at the interfaces [kg m-1 s-1]:
        (eastward through the zonal interfaces (nlat, nlon), northward through the
        meridional ones (nlat-1, nlon))."""
        g, eps = self.geometry, self.damping
        tx = 0.5 * (taux + jnp.roll(taux, -1, axis=1))
        ty = 0.5 * (tauy + jnp.roll(tauy, -1, axis=1))
        f = jnp.asarray(g["f_c"], taux.dtype)[:, None]
        Mx = (eps * tx + f * ty) / (eps**2 + f**2)
        tx2 = 0.5 * (taux[:-1] + taux[1:])
        ty2 = 0.5 * (tauy[:-1] + tauy[1:])
        f2 = jnp.asarray(g["f_e"], taux.dtype)[:, None]
        My = (eps * ty2 - f2 * tx2) / (eps**2 + f2**2)
        return (jnp.where(jnp.asarray(g["ek_x"]), Mx, 0.0),
                jnp.where(jnp.asarray(g["ek_y"]), My, 0.0))

    def currents(self, taux, tauy):
        """Surface-layer Ekman current at the cell centres [m s-1] (eastward, northward) and
        the vertical velocity between the layers [m s-1] (positive: upwelling). The deep
        layer flows back with the opposite mass flux (velocity scaled by its thickness)."""
        g = self.geometry
        Mx, My = self.mass_flux(taux, tauy)
        rho = self.density
        hs = jnp.asarray(np.maximum(self.surface_depth, 1e-9), taux.dtype)
        u = 0.5 * (Mx + jnp.roll(Mx, 1, axis=1)) / (rho * hs)
        vs = jnp.zeros_like(taux)
        vs = vs.at[:-1].add(0.5 * My).at[1:].add(0.5 * My)        # edges south and north
        v = vs / (rho * hs)
        Fx, Fy = Mx * jnp.asarray(g["lx"]), My * jnp.asarray(g["ly"])
        div = (Fx - jnp.roll(Fx, 1, axis=1))
        div = div.at[:-1].add(-Fy).at[1:].add(Fy)
        w = div / jnp.asarray(g["area"]) / rho
        mask = jnp.asarray(self.mask)
        return (jnp.where(mask, u, 0.0), jnp.where(mask, v, 0.0), jnp.where(mask, w, 0.0))

    def tendencies(self, Ts, Td, taux, tauy):
        """Heat flux into the surface and the deep layer [W m-2] from Ekman transport and
        diffusion (before the convective adjustment), and the northward heat transport
        across the meridional interfaces [W] (nlat-1, nlon)."""
        g = self.geometry
        c = self.heat_capacity
        Mx, My = self.mass_flux(taux, tauy)
        lx, ly = jnp.asarray(g["lx"]), jnp.asarray(g["ly"])
        Fx, Fy = Mx * lx, My * ly                                  # kg s-1 through faces
        # interface temperatures: upstream in longitude, centred in latitude
        Ts_e, Td_e = jnp.roll(Ts, -1, axis=1), jnp.roll(Td, -1, axis=1)
        hx_s = c * Fx * jnp.where(Fx > 0, Ts, Ts_e)                # eastward heat, surface
        hx_d = -c * Fx * jnp.where(Fx > 0, Td_e, Td)               # return flow westward
        hy_s = c * Fy * 0.5 * (Ts[:-1] + Ts[1:])                   # northward (row j+1 -> j)
        hy_d = -c * Fy * 0.5 * (Td[:-1] + Td[1:])
        # diffusion (down-gradient), in W
        rho = self.density
        dx_s = -rho * c * jnp.asarray(g["kx_s"]) * (Ts_e - Ts)
        dx_d = -rho * c * jnp.asarray(g["kx_d"]) * (Td_e - Td)
        dy_s = -rho * c * jnp.asarray(g["ky_s"]) * (Ts[:-1] - Ts[1:])   # northward
        dy_d = -rho * c * jnp.asarray(g["ky_d"]) * (Td[:-1] - Td[1:])

        def converge(hx, hy):
            """Net heat into each cell [W] from eastward hx and northward hy."""
            net = jnp.roll(hx, 1, axis=1) - hx
            net = net.at[:-1].add(hy)          # row j gains what crosses its southern edge
            net = net.at[1:].add(-hy)          # row j+1 loses it
            return net

        area = jnp.asarray(g["area"])
        # vertical mass flux from the surface layer's divergence (W > 0: upwelling)
        div = (Fx - jnp.roll(Fx, 1, axis=1))
        div = div.at[:-1].add(-Fy).at[1:].add(Fy)
        W = div / area                                             # kg m-2 s-1
        vert = c * W * jnp.where(W > 0, Td, Ts)                    # W m-2 into the surface
        Qs = (converge(hx_s, hy_s) + converge(dx_s, dy_s)) / area + vert
        Qd = (converge(hx_d, hy_d) + converge(dx_d, dy_d)) / area - vert
        mask = jnp.asarray(self.mask)
        oht = hy_s + hy_d + dy_s + dy_d                            # W, northward
        return jnp.where(mask, Qs, 0.0), jnp.where(mask, Qd, 0.0), oht

    def step(self, Ts, Td, taux, tauy, dt):
        """Ocean transport for one step. Ts: surface-layer temperature (the sea ice step
        keeps it at the freezing point under ice), Td: deep layer. Returns the heat flux
        into the surface layer [W m-2] (transport plus convective adjustment; to be added
        by the sea ice / slab update) and the new deep temperature."""
        Qs, Qd, _ = self.tendencies(Ts, Td, taux, tauy)
        Cs, Cd = self.capacity()
        Cs, Cd = jnp.asarray(Cs, Ts.dtype), jnp.asarray(Cd, Ts.dtype)
        Ts1 = Ts + dt * Qs / jnp.maximum(Cs, 1.0)
        Td1 = Td + dt * Qd / jnp.maximum(Cd, 1.0)
        # convective adjustment: a colder surface layer sinks, the layers mix
        unstable = (Ts1 < Td1) & (Cd > 0)
        Tmix = (Cs * Ts1 + Cd * Td1) / jnp.maximum(Cs + Cd, 1.0)
        Fc = jnp.where(unstable, Cs * (Tmix - Ts1) / dt, 0.0)
        Td2 = jnp.where(unstable, Tmix, Td1)
        mask = jnp.asarray(self.mask)
        return jnp.where(mask, Qs + Fc, 0.0), jnp.where(mask, Td2, Td)
