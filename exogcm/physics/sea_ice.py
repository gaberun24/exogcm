"""Thermodynamic sea ice (M5), after PlaSim icemod.f90 / seamod.f90 (zero-layer ice).

On ocean cells the slab ocean (mixed layer, heat capacity C per m2) can freeze:

* **Open water** (ice thinner than 0.1 m, PlaSim xmind): the surface is the water. The
  water, the thin ice and any snow on it are one heat budget: its enthalpy relative to
  water at the freezing point, H = C (T_w - T_f) - rho_i L h - L S, changes by the
  surface flux. Where H < 0 the water is at T_f = 271.25 K (sea water, PlaSim TFREEZE)
  and H is ice, h = -H / (rho_i L) (the snow melted into the water and froze with it);
  where H >= 0 there is no ice and the water is warmer. So the ocean can no longer cool
  below the freezing point: the heat it loses there makes ice.
* **Ice-covered** (h >= 0.1 m): the surface is the ice (or the snow on it), with the
  heat capacity of 0.1 m of ice (PlaSim skintemp), implicit in the heat conducted through
  the ice and the snow from the water below at T_f, G (T_f - T_s),
  G = 1 / (h / k_i + h_s / k_s) (series; PlaSim averages the conductivities instead), and
  linearised in sigma T^4. Above 273.16 K the surface stays at 273.16 K and the extra heat
  melts the snow, then the ice from the top. The heat conducted up through the ice
  freezes water at its bottom (or, if the surface is warmer than T_f, melts it). Snow on
  the ice: snowfall (its fusion heat released at the surface, as on land), sublimation
  (then the ice); snow heavy enough to push the ice below the waterline turns into ice
  (PlaSim subsnow). Above 9 m (PlaSim xmaxd) no more ice grows at the bottom.
* **Albedo** of ice-covered cells: min(0.7, 0.5 + 0.025 (273 - T_s)) (PlaSim seamod).
* **Heat from below** (geothermal, optional): warms the open water, melts the ice from
  below. With it the ice has an equilibrium thickness k dT / F (about 2 km for 68 mW m-2
  under a 200 K surface); the 9 m limit can be raised for such worlds.

The water under the ice stays at T_f. Ice cover is all or nothing per cell (PlaSim makes a
mask from its compactness). The latent heat of fusion is the same for snow and ice (energy
is conserved exactly). Melt water and sea ice mass do not change the ocean (a fixed slab).
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from exogcm.physics.land import L_FUSION, TMELT


@dataclass(frozen=True, eq=False)
class SeaIce:
    mask: np.ndarray                      # (nlat, nlon) True on ocean cells
    freezing_point: float = 271.25        # K, sea water (PlaSim TFREEZE)
    min_thickness: float = 0.1            # m: thinner ice is open water (PlaSim xmind)
    max_thickness: float = 9.0            # m: no growth at the bottom above (xmaxd)
    # the wind stress on the ice reaches the water below by exp(-thickness / stress_depth):
    # pack ice (1-3 m) drifts with the wind and passes most of it on, a sea glacier or an ice
    # shelf does not move with the wind (an assumption; 10 m)
    stress_depth: float = 10.0
    ice_density: float = 920.0            # kg m-3
    sea_water_density: float = 1030.0
    snow_density: float = 330.0
    ice_heat_capacity: float = 2070.0     # J kg-1 K-1
    ice_conductivity: float = 2.03        # W m-1 K-1
    snow_conductivity: float = 0.31
    albedo_warm: float = 0.5              # at 273 K
    albedo_max: float = 0.7
    albedo_slope: float = 0.025           # per K below 273 K

    def covered(self, h):
        return jnp.asarray(self.mask) & (h >= self.min_thickness)

    def albedo(self, Ts):
        return jnp.minimum(self.albedo_max, self.albedo_warm + self.albedo_slope * (273.0 - Ts))

    def step(self, Ts, sst, h, snow, flux, dflux, snowfall, evap, C, dt, bottom_flux=0.0):
        """Advance the ocean cells by dt [s] (computed everywhere; the caller keeps ocean
        cells). Ts: surface temperature (the ice's where covered, else the water's); sst:
        mixed-layer temperature; h: ice thickness [m]; snow [kg m-2] on the ice; flux: net
        heat flux into the surface at Ts [W m-2], dflux its decrease per K (4 sigma Ts^3);
        snowfall, evap: water this step [kg m-2] (evap positive upward); C: mixed-layer heat
        capacity [J m-2 K-1]; bottom_flux: heat from below into the water [W m-2].
        Returns Ts, sst, h, snow and the surface heat capacity of the step [J m-2 K-1]."""
        rho_i, L, Tf = self.ice_density, L_FUSION, self.freezing_point
        rL = rho_i * L
        covered = self.covered(h)

        # ---------------- ice-covered cells
        F = flux + L * snowfall / dt                     # fusion heat of the falling snow
        s1 = snow + snowfall - evap                      # snow: fall, sublimation, frost
        h1 = h + jnp.minimum(s1, 0.0) / rho_i            # sublimation beyond the snow: ice
        s1 = jnp.maximum(s1, 0.0)
        hs = s1 / self.snow_density
        G = 1.0 / (jnp.maximum(h1, 1e-6) / self.ice_conductivity + hs / self.snow_conductivity)
        G_bottom = jnp.where(h1 >= self.max_thickness, 0.0, G)
        Ci = rho_i * self.ice_heat_capacity * self.min_thickness
        T0 = jnp.minimum(Ts, TMELT)
        Ti = (Ci / dt * T0 + F + dflux * Ts + G * Tf) / (Ci / dt + dflux + G)
        qmelt = jnp.where(Ti > TMELT, F - dflux * (TMELT - Ts) + G * (Tf - TMELT)
                          - Ci * (TMELT - T0) / dt, 0.0)
        Ti = jnp.minimum(Ti, TMELT)
        melt_s = jnp.minimum(s1, jnp.maximum(qmelt, 0.0) * dt / L)
        s2 = s1 - melt_s
        h2 = h1 - (jnp.maximum(qmelt, 0.0) * dt - melt_s * L) / rL     # top melt
        h2 = h2 + (G_bottom * (Tf - Ti) - bottom_flux) * dt / rL     # bottom growth/melt
        # heat in the water above freezing melts the ice from below
        h2 = h2 - C * jnp.maximum(sst - Tf, 0.0) / rL
        # snow heavy enough to push the ice under water turns into ice
        sink = s2 > (self.sea_water_density - rho_i) * h2
        h_new = (s2 + rho_i * h2) / self.sea_water_density
        s2 = jnp.where(sink, s2 - (h_new - h2) * rho_i, s2)
        h2 = jnp.where(sink, h_new, h2)
        # over-melted: the rest of the heat warms the water
        sst_ice = Tf + jnp.maximum(-h2, 0.0) * rL / C
        h2 = jnp.maximum(h2, 0.0)

        # ---------------- open water (thin ice and its snow are melted into one budget)
        sst_star = sst + dt * (flux + bottom_flux) / (C + dt * dflux)
        H = C * (sst_star - Tf) - rL * h - L * snow
        sst_w = jnp.where(H >= 0, Tf + H / C, Tf)
        h_w = jnp.where(H >= 0, 0.0, -H / rL)

        Ts_new = jnp.where(covered, Ti, sst_w)
        sst_new = jnp.where(covered, sst_ice, sst_w)
        h_new = jnp.where(covered, h2, h_w)
        snow_new = jnp.where(covered, s2, 0.0)
        cap = jnp.where(covered, Ci, C)
        return Ts_new, sst_new, h_new, snow_new, cap
