"""Land surface (M5): soil temperature, snow and soil water, after PlaSim landmod.f90.

Land cells (the surface map's land mask) get, instead of the ocean's slab:

* **Soil temperature** in five layers of 0.4, 0.8, 1.6, 3.2 and 6.4 m (12.4 m in all), with
  no heat flux through the bottom (PlaSim dsoilz, mktsoil). Heat capacity 2.4 MJ m-3 K-1,
  conductivity 1.8 W m-1 K-1 (soilcap, soildiff); on glaciers those of ice (2.07 MJ, 2.03 W).
  Optionally a geothermal heat flux enters the deepest layer.
  The layers are solved implicitly (tridiagonal) every step.
* **Surface temperature** Ts is that of a 0.2 m top layer (PlaSim dztop) of soil or snow,
  implicit in the heat flux into the first soil layer, 2 k1/z1 (Ts - T1), and, unlike
  PlaSim, also linearised in the emitted sigma Ts^4 (as the ocean's slab).
* **Snow** [kg m-2 = mm water equivalent]: precipitation is snow where the lowest model
  level is at or below 273.16 K (PlaSim's rule); evaporation from a snow cover takes snow.
  Snow mixes into the top layer (density 330 kg m-3, capacity 0.69 MJ m-3 K-1,
  conductivity 0.31 W m-1 K-1) and up to 1 m more into the first soil layer, which insulates
  the soil. At Ts > 273.16 K the snow melts with the heat available at 273.16 K; what melts
  goes into the soil. Snow beyond 5000 kg m-2 (5 m of water) runs off (PlaSim dsmax). The
  latent heat of fusion of falling snow is released at the surface (so that melting it
  later conserves energy; PlaSim does not count it).
* **Snow albedo** from 0.8 at or below 263.16 K to 0.4 at 273.16 K, mixed with the ground
  albedo as S / (S + 10 kg m-2) (PlaSim albsmax, albsmin); glaciers 0.8 to 0.6.
* **Soil water** (bucket): rain, melt water and dew fill it, evaporation empties it; above
  the field capacity (0.5 m of water by default, or PlaSim's map) it runs off. The
  evaporation efficiency is min(1, W / (0.4 W_max)) (drhsfull), 1 on snow and glaciers.
  Runoff leaves the model (no rivers; the ocean is a fixed slab).
* **Latent heat** over land at or below 273.16 K is that of sublimation (PlaSim fluxmod).

Initial state (PlaSim soilini): soil and snow at the initial temperature, no snow except
5000 kg m-2 on glaciers, soil water 0.25 * 0.4 * W_max.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from exogcm.species import SPECIES

TMELT = 273.16
L_FUSION = SPECIES["H2O"].l_sublimation - SPECIES["H2O"].l_vaporisation   # J kg-1
COLD_SNOW = 263.16              # K: snow at its brightest at or below this
SNOW_ALBEDO_SCALE = 10.0        # kg m-2: albedo weight S / (S + this) (PlaSim 0.01 m)


@dataclass(frozen=True, eq=False)
class Land:
    mask: np.ndarray                         # (nlat, nlon) True on land cells
    glacier: np.ndarray                      # (nlat, nlon) True on glaciers (land only)
    ground_albedo: np.ndarray                # (nlat, nlon) snow-free land albedo
    field_capacity: np.ndarray               # (nlat, nlon) W_max [kg m-2]
    layers: tuple = (0.4, 0.8, 1.6, 3.2, 6.4)  # soil layer thickness [m]
    top: float = 0.2                         # surface (skin) layer [m]
    soil_capacity: float = 2.4e6             # J m-3 K-1
    soil_conductivity: float = 1.8           # W m-1 K-1
    ice_capacity: float = 2.07e6
    ice_conductivity: float = 2.03
    snow_capacity: float = 0.6897e6
    snow_conductivity: float = 0.31
    snow_density: float = 330.0              # kg m-3
    snow_in_first_layer: float = 1.0         # m of snow blended into soil layer 1 (zsnowmax)
    snow_albedo: tuple = (0.4, 0.8)          # (warm, cold)
    glacier_albedo: tuple = (0.6, 0.8)
    max_snow: float = 5000.0                 # kg m-2 (5 m water); None: no limit
    wet_fraction: float = 0.4                # W / W_max above which evaporation is unhindered
    initial_wetness: float = 0.25            # PlaSim drhsland

    @property
    def nlayers(self) -> int:
        return len(self.layers)

    def initial(self, Ts, shape, dtype):
        """(soil temperatures (nlayers, nlat, nlon), snow, soil water) at the start; Ts a
        number or a (nlat, nlon) field (glacier soil at most 273.16 K)."""
        Ts = jnp.broadcast_to(jnp.asarray(Ts, dtype), tuple(shape))
        Ts = jnp.where(jnp.asarray(self.glacier), jnp.minimum(Ts, TMELT), Ts)
        soil_T = jnp.broadcast_to(Ts[None], (self.nlayers,) + tuple(shape))
        snow = jnp.asarray(np.where(self.glacier, self.max_snow or 0.0, 0.0), dtype)
        water = jnp.asarray(np.where(self.mask, self.initial_wetness * self.wet_fraction
                                     * self.field_capacity, 0.0), dtype)
        return soil_T, snow, water

    # ------------------------------------------------------------ surface properties

    def wetness(self, snow, water):
        """Evaporation efficiency of the land cells (PlaSim drhs)."""
        cap = jnp.asarray(self.wet_fraction * self.field_capacity, water.dtype)
        wet = jnp.where(cap > 0, jnp.minimum(1.0, water / jnp.maximum(cap, 1e-30)), 0.0)
        return jnp.where((snow > 0) | jnp.asarray(self.glacier), 1.0, wet)

    def albedo(self, Ts, snow):
        """Land albedo with snow and glaciers."""
        x = (Ts - COLD_SNOW) / (TMELT - COLD_SNOW)
        lo, hi = self.snow_albedo
        a_snow = jnp.clip(hi - (hi - lo) * x, lo, hi)
        bg = jnp.asarray(self.ground_albedo, Ts.dtype)
        a = bg + (a_snow - bg) * snow / (snow + SNOW_ALBEDO_SCALE)
        lo, hi = self.glacier_albedo
        return jnp.where(jnp.asarray(self.glacier), jnp.clip(hi - (hi - lo) * x, lo, hi), a)

    def latent_heat(self, Ts, l_vap):
        """Latent heat of evaporation: sublimation at or below the melting point."""
        return jnp.where(Ts <= TMELT, l_vap + L_FUSION, l_vap)

    def _material(self, dtype):
        g = np.asarray(self.glacier, bool)
        cap = jnp.asarray(np.where(g, self.ice_capacity, self.soil_capacity), dtype)
        cond = jnp.asarray(np.where(g, self.ice_conductivity, self.soil_conductivity), dtype)
        return cap, cond

    def _with_snow(self, snow, cap, cond):
        """Top layer heat capacity per volume and the first soil layer (thickness,
        conductivity, capacity per volume) with snow mixed in (PlaSim tands)."""
        cs, ks = self.snow_capacity, self.snow_conductivity
        depth = snow / self.snow_density                                # m of snow
        s_top = jnp.minimum(depth, self.top)
        c_top = cap * cs * self.top / (cap * s_top + cs * (self.top - s_top))
        s1 = jnp.minimum(depth, self.snow_in_first_layer) - s_top
        z0 = self.layers[0]
        z1 = z0 + s1
        k1 = cond * ks * z1 / (ks * z0 + cond * s1)
        c1 = cap * cs * z1 / (cap * s1 + cs * z0)
        return c_top, z1, k1, c1

    # ------------------------------------------------------------ one step

    def step(self, Ts, soil_T, snow, water, flux, dflux, precip, snowfall, evap, dt,
             bottom_flux=0.0):
        """Advance the land by dt [s] (computed on every cell; the caller keeps land cells).

        flux: net heat flux into the surface at the old Ts [W m-2] (radiation, sensible and
        latent heat; the fusion heat of the snowfall is added here); dflux: its decrease
        per kelvin of Ts (4 sigma Ts^3); precip, snowfall, evap: water this step [kg m-2]
        (snowfall is part of precip; evap positive upward); bottom_flux: heat from below
        into the deepest layer (geothermal) [W m-2].
        Returns Ts, soil_T, snow, water, runoff [kg m-2], melt [kg m-2], C_top [J m-2 K-1].
        """
        dtype = Ts.dtype
        cap, cond = self._material(dtype)
        flux = flux + L_FUSION * snowfall / dt
        # --- snow and water budgets (PlaSim tands: precipitation distribution)
        snow1 = jnp.maximum(snow + snowfall - jnp.where(snow > 0, evap, 0.0), 0.0)
        to_soil = precip - evap - (snow1 - snow)
        # --- surface temperature, implicit in the conduction and in sigma Ts^4
        c_top, z1, k1, _ = self._with_snow(snow1, cap, cond)
        C = c_top * self.top
        G = 2.0 * k1 / z1
        T1 = soil_T[0]
        Ts1 = (C / dt * Ts + flux + dflux * Ts + G * T1) / (C / dt + dflux + G)
        # --- snow melt at 273.16 K with the heat available there
        melting = (snow1 > 0) & (Ts1 > TMELT)
        heat = jnp.maximum(flux - dflux * (TMELT - Ts) - C * (TMELT - Ts) / dt
                           + G * (T1 - TMELT), 0.0)
        melt = jnp.where(melting, jnp.minimum(snow1, heat * dt / L_FUSION), 0.0)
        snow2 = snow1 - melt
        to_soil = to_soil + melt
        c_top, z1, k1, c1 = self._with_snow(snow2, cap, cond)
        C = c_top * self.top
        G = 2.0 * k1 / z1
        Ts2 = jnp.where(melting, TMELT, Ts1)
        # all snow gone: the rest of the heat warms the surface
        gone = melting & (snow2 <= 0)
        Ts_re = (C / dt * Ts + flux - melt * L_FUSION / dt + dflux * Ts + G * T1) \
            / (C / dt + dflux + G)
        Ts2 = jnp.where(gone, Ts_re, Ts2)
        # --- soil layers (snow-blended first layer), zero flux at the bottom
        z = [z1] + [jnp.full_like(Ts, d) for d in self.layers[1:]]
        c = [c1] + [cap] * (self.nlayers - 1)
        k = [k1] + [cond] * (self.nlayers - 1)
        soil = self._conduct(soil_T, G * (Ts2 - T1), z, c, k, dt, bottom_flux)
        soil = jnp.where(jnp.asarray(self.glacier)[None], jnp.minimum(soil, TMELT), soil)
        # --- snow beyond the limit runs off; its fusion heat cools the surface (PlaSim)
        if self.max_snow:
            excess = jnp.maximum(snow2 - self.max_snow, 0.0)
            snow2 = snow2 - excess
            to_soil = to_soil + excess
            melt = melt + excess
            Ts2 = Ts2 - excess * L_FUSION / C
        # --- soil water bucket
        cap_w = jnp.asarray(self.field_capacity, dtype)
        w = water + to_soil
        runoff = jnp.maximum(w - cap_w, 0.0)
        w = jnp.clip(w, 0.0, cap_w)
        return Ts2, soil, snow2, w, runoff, melt, C

    @staticmethod
    def _conduct(T, top_flux, z, c, k, dt, bottom_flux=0.0):
        """Implicit heat conduction through the layers (Thomas algorithm):
        c_j z_j (T'_j - T_j)/dt = D_{j-1} (T'_{j-1} - T'_j) + D_j (T'_{j+1} - T'_j)
        (+ top_flux in layer 0, + bottom_flux in the last), D_j = 2 k_j k_{j+1} / (k_{j+1} z_j + k_j z_{j+1})."""
        n = len(z)
        D = [2.0 * k[j] * k[j + 1] / (k[j + 1] * z[j] + k[j] * z[j + 1]) for j in range(n - 1)]
        a = [None] * n          # sub-diagonal, b diagonal, cc super-diagonal, d right side
        b, cc, d = [None] * n, [None] * n, [None] * n
        for j in range(n):
            m = c[j] * z[j] / dt
            lo = D[j - 1] if j > 0 else 0.0
            hi = D[j] if j < n - 1 else 0.0
            a[j], b[j], cc[j] = -lo, m + lo + hi, -hi
            d[j] = m * T[j] + (top_flux if j == 0 else 0.0) + (bottom_flux if j == n - 1 else 0.0)
        cp, dp = [None] * n, [None] * n
        cp[0], dp[0] = cc[0] / b[0], d[0] / b[0]
        for j in range(1, n):
            den = b[j] - a[j] * cp[j - 1]
            cp[j] = cc[j] / den
            dp[j] = (d[j] - a[j] * dp[j - 1]) / den
        out = [None] * n
        out[-1] = dp[-1]
        for j in range(n - 2, -1, -1):
            out[j] = dp[j] - cp[j] * out[j + 1]
        return jnp.stack(out)
