"""A minimal complete physics package for a dry rocky planet with one condensable gas.

Order (like PlaSim gridpointd): surface fluxes and drag -> radiation -> dry convection ->
condensation/freeze-out -> surface update. Stateful: it carries the surface temperature
and the surface ice reservoir (:class:`SurfaceState`).

Pieces: orbit/insolation (orbit.py), gray radiation R0 (gray_radiation.py) or band
radiation (exogcm.radiation), slab surface with bulk sensible heat flux and drag, dry
convective adjustment (convection.py), condensation (condensation.py) and conservative mass
exchange (mass_exchange.py); with water (M5): evaporation, Kuo convection (kuo.py),
large-scale rain (moisture.py) and clouds (clouds.py), which the radiation of the next step
sees through ``cloud_optics`` (exogcm.radiation.cloud_optics). With a surface map,
the land cells can have soil layers, snow and soil water (land.py) instead of the slab.
These are development-grade versions of milestone M3/M4 components.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from exogcm.dycore.core import Dycore, GridFields, GridTendencies
from exogcm.physics.boundary_layer import BoundaryLayer
from exogcm.physics.clouds import cloud_cover, cloud_water
from exogcm.physics.condensation import Condensable
from exogcm.physics.convection import dry_adjustment
from exogcm.physics.gray_radiation import SIGMA_SB, GrayRadiation
from exogcm.physics.kuo import kuo
from exogcm.physics.land import L_FUSION, TMELT, Land
from exogcm.physics.mass_exchange import exchange_mass
from exogcm.physics.ocean import Ocean
from exogcm.physics.ocean_coupling import SWCoupler
from exogcm.physics.sea_glacier import SeaGlacier
from exogcm.physics.sw_ocean import SWState
from exogcm.physics.sw_ocean import initial_state as sw_initial_state
from exogcm.physics.moisture import R_V, Water
from exogcm.physics.orbit import Orbit
from exogcm.physics.sea_ice import SeaIce
from exogcm.radiation.cloud_optics import MAX_PATH, CloudOptics


def _hold(x):
    """Keep the values of a physics component as stored arrays (an XLA optimisation barrier;
    the values are unchanged). Without it the GPU compiler may merge a deep element-wise
    computation (the Kuo scheme, level after level) with a reduction of a neighbouring
    component into one reduction kernel, whose code expands the shared sub-expressions
    over and over: one such kernel took 15 s per step at T42 and 12 s for a tidally locked
    ocean planet (2026-11-28, RTX 4070; 10 and 25 ms without it). See docs/developer-notes.md; the
    package also switches that fusion pass off (exogcm/__init__.py)."""
    return jax.lax.optimization_barrier(x)


RAD_FIELDS = ("dT", "sw_abs_surface", "lw_down_surface", "olr", "sw_up_toa", "sw_down_toa")


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class RadiationState:
    """The radiation of the last radiation step, held between two of them
    (PlanetPhysics.radiation_every > 1)."""
    dT: jax.Array               # heating rate [K s-1], (nlev, nlat, nlon)
    sw_abs_surface: jax.Array   # [W m-2], (nlat, nlon), as the others
    lw_down_surface: jax.Array
    olr: jax.Array
    sw_up_toa: jax.Array
    sw_down_toa: jax.Array
    valid: jax.Array            # scalar, 0 until the first radiation step


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SurfaceState:
    Ts: jax.Array      # surface temperature [K], (nlat, nlon)
    ice: jax.Array     # ice of the condensable [kg m-2], (nlat, nlon)
    # precipitation of water since the start [kg m-2 = mm], with a water cycle only:
    # convective (Kuo) and large-scale; the rate is the difference between two outputs
    precip_conv: jax.Array | None = None
    precip_ls: jax.Array | None = None
    # cloud cover of each level [0..1] and in-cloud liquid water [kg/kg], (nlev, nlat, nlon),
    # diagnosed at the end of the last step (clouds.py) and seen by the radiation of the
    # next step (PlaSim's order); with a water cycle only
    cloud: jax.Array | None = None
    cloud_water: jax.Array | None = None
    # land model (land.py), on land cells: soil temperatures (nlayers, nlat, nlon) [K], snow
    # and soil water [kg m-2 = mm], and since the start the runoff and the snowfall
    # (everywhere) [kg m-2]
    soil_T: jax.Array | None = None
    snow: jax.Array | None = None             # also the snow on sea ice (ocean cells)
    soil_water: jax.Array | None = None
    runoff: jax.Array | None = None
    snowfall: jax.Array | None = None
    # sea ice (sea_ice.py), on ocean cells: mixed-layer temperature [K] (Ts is the ice's
    # where there is ice) and ice thickness [m]
    sst: jax.Array | None = None
    sea_ice: jax.Array | None = None
    # two-layer ocean (ocean.py): temperature of the deep layer [K] on ocean cells
    deep_T: jax.Array | None = None
    # shallow-water ocean (sw_ocean.py) on its own grid
    sw: SWState | None = None
    # the last radiation, when it is not computed every step
    rad: RadiationState | None = None


@dataclass(frozen=True, eq=False)
class PlanetPhysics:
    orbit: Orbit = field(default_factory=Orbit)
    radiation: GrayRadiation = field(default_factory=GrayRadiation)
    condensable: Condensable | None = None
    water: Water | None = None                # water vapour cycle (M5); needs a moist state
    cloud_optics: CloudOptics | None = None   # None: clouds are not radiatively active
    # ground albedo and slab heat capacity: numbers, or (nlat, nlon) arrays with a map
    ground_albedo: float = 0.25
    surface_heat_capacity: float = 3.0e5      # J m-2 K-1 (slab)
    surface_map: object = None                # planets.surface_map.SurfaceMap (for output)
    land: Land | None = None                  # soil/snow model on the land cells (land.py)
    sea_ice: SeaIce | None = None             # thermodynamic sea ice on the ocean cells
    geothermal_flux: float = 0.0              # heat from the interior [W m-2]
    ocean: Ocean | None = None                # two-layer ocean with Ekman transport
    sw_ocean: SWCoupler | None = None         # multi-layer shallow-water ocean (own grid)
    sea_glacier: SeaGlacier | None = None     # flow of thick floating sea ice
    # boundary layer (boundary_layer.py): stability-dependent exchange and vertical
    # diffusion; None: a constant bulk coefficient on the lowest level only
    boundary_layer: BoundaryLayer | None = None
    # the radiation is computed every this many steps and its heating rate and fluxes are
    # held in between (the surface's own emission follows its temperature every step).
    # Safe where the stellar light does not move within that time: a tidally locked planet,
    # or a time step much shorter than the day
    radiation_every: int = 1
    # the band radiation of grids with more columns than this runs in blocks of latitude
    # rows of at most this many columns (memory: T85 with water vapour needs 11 GB at once)
    radiation_block_columns: int = 8192
    drag_coefficient: float = 3.0e-3          # bulk C_D = C_H
    min_wind: float = 1.0                     # m/s, gustiness floor
    convection: bool = True
    stateful = True

    def initial_surface(self, dc: Dycore, Ts, sea_ice=None) -> SurfaceState:
        """Initial surface state; Ts: a number or a (nlat, nlon) field (warm start). The sea
        starts at Ts but not below its freezing point, the deep ocean layer 5 K colder (not
        below freezing), the soil at Ts. sea_ice: optional initial ice thickness [m] (the sea
        under it at the freezing point)."""
        shape = (dc.config.nlat, dc.config.nlon)
        dt = dc.config.real_dtype
        Ts = jnp.broadcast_to(jnp.asarray(Ts, dt), shape)
        moist = self.water is not None
        rain = jnp.zeros(shape, dt) if moist else None
        cloud = jnp.zeros((dc.config.nlev,) + shape, dt) if moist else None
        land = {}
        if self.land is not None:
            soil_T, snow, water = self.land.initial(Ts, shape, dt)
            land = dict(soil_T=soil_T, snow=snow, soil_water=water,
                        runoff=jnp.zeros(shape, dt), snowfall=jnp.zeros(shape, dt))
        T_sea = Ts
        if self.sea_ice is not None:
            T_sea = jnp.maximum(Ts, self.sea_ice.freezing_point)
            land.setdefault("snow", jnp.zeros(shape, dt))
            land.setdefault("snowfall", jnp.zeros(shape, dt))
            h0 = jnp.zeros(shape, dt) if sea_ice is None else jnp.where(
                jnp.asarray(self.sea_ice.mask), jnp.asarray(sea_ice, dt), 0.0)
            under = h0 >= self.sea_ice.min_thickness
            T_sea = jnp.where(under, self.sea_ice.freezing_point, T_sea)
            land.update(sst=T_sea, sea_ice=h0)
        if self.ocean is not None:
            land.update(deep_T=jnp.maximum(T_sea - 5.0, self.ocean.freezing_point))
        if self.sw_ocean is not None:
            c = self.sw_ocean
            T_top = np.maximum(np.asarray(c.to_ocean(T_sea)), c.params.T_freeze)
            land.update(sw=sw_initial_state(c.grid, c.params, T_top=T_top, dtype=dt))
        if self.sea_ice is not None:                   # the surface of the sea is the water
            ice_top = land["sea_ice"] >= self.sea_ice.min_thickness
            Ts = jnp.where(jnp.asarray(self.sea_ice.mask),
                           jnp.where(ice_top, jnp.minimum(Ts, TMELT), T_sea), Ts)
        if self.radiation_every > 1:
            z2 = jnp.zeros(shape, dt)
            land.update(rad=RadiationState(dT=jnp.zeros((dc.config.nlev,) + shape, dt),
                                           sw_abs_surface=z2, lw_down_surface=z2, olr=z2,
                                           sw_up_toa=z2, sw_down_toa=z2, valid=jnp.zeros((), dt)))
        return SurfaceState(Ts=Ts, ice=jnp.zeros(shape, dt),
                            precip_conv=rain, precip_ls=rain, cloud=cloud, cloud_water=cloud,
                            **land)

    def _wetness(self, surf: SurfaceState):
        """Evaporation efficiency: the soil water's on land (land model), else the fixed one."""
        if self.land is None or surf.snow is None:
            return self.water.wetness
        return jnp.where(jnp.asarray(self.land.mask), self.land.wetness(surf.snow, surf.soil_water),
                         jnp.asarray(self.water.wetness, surf.Ts.dtype))

    def _surface_fluxes(self, dc: Dycore, g: GridFields, surf: SurfaceState):
        """Surface exchange: momentum and heat coefficients, upward sensible heat [W m-2],
        evaporation [kg m-2 s-1] and the derivatives of sensible and latent heat with
        respect to Ts [W m-2 K-1].

        With the boundary layer the sensible heat and the evaporation are implicit in the
        lowest level's temperature and humidity over the leapfrog interval (PlaSim mkshfl,
        mkevap), and the surface temperature update uses their derivatives (so very rough
        land, where the exchange is strong, stays stable). On land the evaporation is at
        most the water there is (soil water and snow) per step."""
        p = dc.params
        cp = p.gas_constant / p.kappa
        dt = dc.settings.timestep
        cm, ch, T_air = self._exchange(dc, g, surf)
        implicit = self.boundary_layer is not None
        m_low = float(dc.vgrid.dsigma[-1]) * g.ps / p.gravity
        tau = dc.physics_interval
        f = 1.0 / (1.0 + tau * ch / m_low) if implicit else 1.0
        out = {"cm": cm, "ch": ch, "sh": cp * ch * f * (surf.Ts - T_air),
               "dsh": cp * ch * f if implicit else 0.0,
               "evap": jnp.zeros_like(g.ps), "dlh": 0.0}
        if self.water is not None and g.q is not None:
            wet = self._wetness(surf)
            fe = 1.0 / (1.0 + tau * wet * ch / m_low) if implicit else 1.0
            evap = self.water.evaporation(g.q[-1], surf.Ts, g.ps, ch * fe, p.gas_constant, wet)
            if self.land is not None and surf.snow is not None:
                avail = (surf.soil_water + surf.snow) / dt
                evap = jnp.where(jnp.asarray(self.land.mask), jnp.minimum(evap, avail), evap)
            out["evap"] = evap
            if implicit:
                L = self._latent_heat(surf)
                qs = self.water.q_sat(surf.Ts, g.ps, p.gas_constant)
                dqs = qs * self.water.latent_heat(surf.Ts) / (R_V * surf.Ts**2)
                out["dlh"] = L * wet * ch * fe * dqs
        return out

    def _ice_covered(self, surf: SurfaceState):
        if self.sea_ice is None or surf.sea_ice is None:
            return None
        return self.sea_ice.covered(surf.sea_ice)

    def _latent_heat(self, surf: SurfaceState):
        """Latent heat of the surface moisture flux: sublimation over frozen land and over
        sea ice at or below the melting point."""
        L = self.water.latent_heat(surf.Ts)
        if self.land is not None:
            L = jnp.where(jnp.asarray(self.land.mask), self.land.latent_heat(surf.Ts, L), L)
        covered = self._ice_covered(surf)
        if covered is not None:
            L = jnp.where(covered & (surf.Ts <= TMELT), L + L_FUSION, L)
        return L

    def _exchange(self, dc: Dycore, g: GridFields, surf: SurfaceState):
        """Surface exchange coefficients rho C |v| [kg m-2 s-1] for momentum and for heat and
        moisture, and the surface air temperature (the lowest level brought to the surface
        pressure along its dry adiabat)."""
        p = dc.params
        sigma_low = float(dc.vgrid.sigma[-1])
        if self.boundary_layer is None:
            rho = g.ps / (p.gas_constant * surf.Ts)
            wind = jnp.sqrt(g.u[-1] ** 2 + g.v[-1] ** 2 + self.min_wind**2)
            c = self.drag_coefficient * wind * rho
            return c, c, g.T[-1] * (1.0 / sigma_low) ** p.kappa
        return self.boundary_layer.surface(g.u[-1], g.v[-1], g.T[-1], sigma_low, p.kappa,
                                           p.gas_constant, p.gravity, surf.Ts, g.ps,
                                           self._ice_covered(surf))

    def _sensible_heat(self, dc: Dycore, g: GridFields, surf: SurfaceState, cp):
        """Exchange coefficient for heat [kg m-2 s-1] and upward sensible heat [W m-2]."""
        _, ch, T_air = self._exchange(dc, g, surf)
        return ch, cp * ch * (surf.Ts - T_air)

    def surface_stress(self, dc: Dycore, g: GridFields, surf: SurfaceState):
        """Wind stress on the surface [N m-2] (eastward, northward): with the boundary layer
        implicit over the leapfrog interval (PlaSim mkstress)."""
        cm, _, _ = self._exchange(dc, g, surf)
        if self.boundary_layer is None:
            return cm * g.u[-1], cm * g.v[-1]
        m_low = float(dc.vgrid.dsigma[-1]) * g.ps / dc.params.gravity
        f = 1.0 / (1.0 + dc.physics_interval * cm / m_low)
        return cm * g.u[-1] * f, cm * g.v[-1] * f

    def _albedo(self, g: GridFields, surf: SurfaceState):
        albedo = self.ground_albedo * jnp.ones_like(g.ps)
        if self.land is not None and surf.snow is not None:
            albedo = jnp.where(jnp.asarray(self.land.mask),
                               self.land.albedo(surf.Ts, surf.snow), albedo)
        covered = self._ice_covered(surf)
        if covered is not None:
            albedo = jnp.where(covered, self.sea_ice.albedo(surf.Ts), albedo)
        if self.condensable is not None:
            albedo = self.condensable.albedo(albedo, surf.ice)
        return albedo

    def _ice_shield(self, surf: SurfaceState):
        """Share of the wind stress that reaches the sea water through the sea ice (1 over
        open water; SeaIce.stress_depth)."""
        if self.sea_ice is None or surf.sea_ice is None:
            return 1.0
        return jnp.exp(-surf.sea_ice / self.sea_ice.stress_depth)

    def _clouds(self, dc: Dycore, g: GridFields, surf: SurfaceState):
        """(optics, cover, in-cloud condensate path [kg m-2], ice fraction) per layer for the
        radiation, or None. The condensate is ice by the mixed-phase fraction of the layer's
        temperature (Water.ice_fraction)."""
        if self.cloud_optics is None or surf.cloud is None or surf.cloud_water is None:
            return None
        ds = jnp.asarray(dc.vgrid.dsigma, g.T.dtype)[:, None, None]
        path = jnp.minimum(surf.cloud_water * ds * g.ps[None] / dc.params.gravity, MAX_PATH)
        return self.cloud_optics, surf.cloud, path, Water.ice_fraction(g.T)

    def _radiation(self, dc: Dycore, g: GridFields, surf: SurfaceState, t, cp, grav,
                   clear_sky: bool = False):
        """Radiative heating and fluxes [W m-2]: dT, sw_abs_surface, lw_down_surface, olr,
        sw_down_toa, sw_up_toa. clear_sky: without the clouds (for diagnostics)."""
        p = dc.params
        lon = jnp.asarray(dc.tr.lon, g.T.dtype)
        albedo = self._albedo(g, surf)
        clouds = None if clear_sky else self._clouds(dc, g, surf)
        if getattr(self.radiation, "band", False):          # correlated-k scheme (R2)
            flux, mu0 = self.orbit.geometry(t, dc.tr.mu, lon, p.sidereal_day)
            args = (dc.vgrid.sigmah, dc.vgrid.dsigma, g.T, surf.Ts, g.ps, cp, grav, mu0, flux,
                    albedo, clouds, g.q)
            nlat, nlon = g.ps.shape
            if nlat * nlon > self.radiation_block_columns:        # fine grids: block by block
                rows = max(r for r in range(1, nlat + 1)
                           if nlat % r == 0 and r * nlon <= max(self.radiation_block_columns, nlon))
                if rows < nlat:
                    return self.radiation.compute_in_blocks(rows, *args)
            return self.radiation.compute(*args)
        # gray scheme (R0): the clear atmosphere is transparent to stellar light
        dT_lw, lw_down, olr = self.radiation.heating(dc.vgrid.sigmah, dc.vgrid.dsigma, g.T,
                                                     surf.Ts, g.ps, cp, grav, g.q, clouds)
        if clouds is None:
            sw_down = self.orbit.insolation(t, dc.tr.mu, lon, p.sidereal_day)
            return {"dT": dT_lw, "sw_abs_surface": (1.0 - albedo) * sw_down,
                    "lw_down_surface": lw_down, "olr": olr, "sw_down_toa": sw_down,
                    "sw_up_toa": albedo * sw_down}
        flux, mu0 = self.orbit.geometry(t, dc.tr.mu, lon, p.sidereal_day)
        sw_dn, sw_up = self.radiation.cloud_shortwave(clouds, mu0, flux, albedo)
        net = sw_dn - sw_up
        dp = jnp.asarray(dc.vgrid.dsigma, g.T.dtype)[:, None, None] * g.ps[None]
        dT_sw = grav / cp * (net[:-1] - net[1:]) / dp
        return {"dT": dT_lw + dT_sw, "sw_abs_surface": net[-1], "lw_down_surface": lw_down,
                "olr": olr, "sw_down_toa": sw_dn[0], "sw_up_toa": sw_up[0]}

    def energy_budget(self, dc: Dycore, g: GridFields, surf: SurfaceState, t) -> dict:
        """Energy budget maps [W m-2] for output (positive = into the planet / surface).

        toa_in: stellar flux at the top; toa_out: reflected stellar flux; olr: outgoing
        longwave; toa_net = toa_in - toa_out - olr. Surface: sfc_sw (absorbed stellar),
        sfc_lw_dn, sfc_lw_up (sigma Ts^4), sfc_sh (sensible heat, upward), sfc_lh (latent
        heat of evaporation, upward); sfc_net = sfc_sw + sfc_lw_dn - sfc_lw_up - sfc_sh - sfc_lh.
        With radiatively active clouds also the cloud radiative effect at the top,
        cre_sw = clear-sky minus all-sky reflected flux (negative: the clouds cool) and
        cre_lw = clear-sky minus all-sky OLR (positive: they warm)."""
        p = dc.params
        cp = p.gas_constant / p.kappa
        r = self._radiation(dc, g, surf, t, cp, p.gravity)
        fl = self._surface_fluxes(dc, g, surf)
        sh = fl["sh"]
        lh = jnp.zeros_like(sh)
        if self.water is not None and g.q is not None:
            lh = self._latent_heat(surf) * fl["evap"]
        lw_up = SIGMA_SB * surf.Ts**4
        out = {"toa_in": r["sw_down_toa"], "toa_out": r["sw_up_toa"], "olr": r["olr"],
               "toa_net": r["sw_down_toa"] - r["sw_up_toa"] - r["olr"],
               "sfc_sw": r["sw_abs_surface"], "sfc_lw_dn": r["lw_down_surface"],
               "sfc_lw_up": lw_up, "sfc_sh": sh, "sfc_lh": lh,
               "sfc_net": r["sw_abs_surface"] + r["lw_down_surface"] - lw_up - sh - lh}
        if self._clouds(dc, g, surf) is not None:
            c = self._radiation(dc, g, surf, t, cp, p.gravity, clear_sky=True)
            out["cre_sw"] = c["sw_up_toa"] - r["sw_up_toa"]
            out["cre_lw"] = c["olr"] - r["olr"]
        return out

    def __call__(self, dc: Dycore, g: GridFields, surf: SurfaceState, t):
        p = dc.params
        cp = p.gas_constant / p.kappa
        grav = p.gravity
        tau = dc.physics_interval               # tendencies act over 2 dt (leapfrog)
        dt = dc.settings.timestep               # surface advances by dt per step
        sigma = jnp.asarray(dc.vgrid.sigma, g.T.dtype)
        ds = jnp.asarray(dc.vgrid.dsigma, g.T.dtype)[:, None, None]
        m = ds * g.ps[None] / grav                                    # layer masses
        p_lay = sigma[:, None, None] * g.ps[None]

        # --- surface fluxes and drag (lowest layer)
        fl = self._surface_fluxes(dc, g, surf)
        sh = fl["sh"]
        dT = jnp.zeros_like(g.T).at[-1].add(sh / (cp * m[-1]))
        taux, tauy = self.surface_stress(dc, g, surf)
        du = jnp.zeros_like(g.u).at[-1].add(-taux / m[-1])
        dv = jnp.zeros_like(g.v).at[-1].add(-tauy / m[-1])
        moist = self.water is not None and g.q is not None
        evap = jnp.zeros_like(g.ps)
        dq = None
        if moist:
            evap = fl["evap"]
            dq = jnp.zeros_like(g.q).at[-1].add(evap / m[-1])

        # --- vertical diffusion in the boundary layer (PlaSim vdiff), on the state with the
        # surface fluxes: carries the drag, heat and moisture up from the lowest level
        bl = self.boundary_layer
        if bl is not None and bl.diffusion:
            u1, v1, T1 = g.u + tau * du, g.v + tau * dv, g.T + tau * dT
            q1 = g.q + tau * dq if moist else None
            ratio = 461.5 / p.gas_constant - 1.0                    # R_v / R_d - 1
            u2, v2, T2, q2 = bl.diffuse(u1, v1, T1, q1, dc.vgrid.sigma, dc.vgrid.sigmah,
                                        dc.vgrid.dsigma, p.kappa, p.gas_constant, grav, tau,
                                        ratio)
            du, dv, dT = du + (u2 - u1) / tau, dv + (v2 - v1) / tau, dT + (T2 - T1) / tau
            if moist:
                dq = dq + (q2 - q1) / tau
            du, dv, dT, dq = _hold((du, dv, dT, dq))

        # --- radiation
        rad_new = None
        if surf.rad is None:
            r = self._radiation(dc, g, surf, t, cp, grav)
        else:
            # every radiation_every-th step (and until there is a stored one); in between
            # the stored heating rate and fluxes act
            shape2 = g.ps.shape

            def fresh():
                x = self._radiation(dc, g, surf, t, cp, grav)
                two = {n: jnp.broadcast_to(jnp.asarray(x[n], g.T.dtype), shape2)
                       for n in RAD_FIELDS[1:]}
                return RadiationState(dT=jnp.asarray(x["dT"], g.T.dtype),
                                      valid=jnp.ones((), g.T.dtype), **two)

            k = jnp.round(t / dt).astype(jnp.int32)
            due = (k % self.radiation_every == 0) | (surf.rad.valid < 0.5)
            rad_new = jax.lax.cond(due, fresh, lambda: surf.rad)
            r = {n: getattr(rad_new, n) for n in RAD_FIELDS}
        r = _hold(r)
        sw_abs, lw_down = r["sw_abs_surface"], r["lw_down_surface"]
        dT = dT + r["dT"]

        T_new = g.T + tau * dT

        # --- water vapour: remove negatives, then moist (Kuo) convection, which uses the
        # moisture that flowed into the column in this step (dynamics + evaporation)
        rain_conv = rain_ls = jnp.zeros_like(g.ps)
        rain_levels = jnp.zeros(g.T.shape, jnp.int32)
        if moist:
            q_new = self.water.fix_negative(g.q + tau * dq, m)
            if self.water.convection and g.dq_adv is not None:
                # the scheme is one deep element-wise computation: its inputs are held too,
                # so that it cannot be merged into a reduction kernel of its neighbours
                T_new, q_new, acc, Ts_k, ps_k = _hold(
                    (T_new, q_new, tau * (g.dq_adv + dq), surf.Ts, g.ps))
                T_new, q_new, rain_conv, rain_levels = kuo(
                    self.water, T_new, q_new, acc, Ts_k, ps_k, dc.vgrid.sigma,
                    dc.vgrid.dsigma, p.kappa, cp, p.gas_constant, grav)
                q_new = self.water.fix_negative(q_new, m)
                T_new, q_new, rain_conv, rain_levels = _hold(
                    (T_new, q_new, rain_conv, rain_levels))

        # --- dry convection on the state including the tendencies so far
        if self.convection:
            T_new = _hold(dry_adjustment(T_new, sigma, dc.vgrid.dsigma, p.kappa))

        # --- condensation in the atmosphere
        dm = jnp.zeros_like(g.T)
        fallout = jnp.zeros_like(g.ps)
        if self.condensable is not None:
            heat, cond = self.condensable.atmosphere(T_new, p_lay, m, cp)
            T_new = T_new + heat
            dm = dm - cond
            fallout = cond.sum(0) * (dt / tau)        # per-step share (amount was over 2 dt)

        # --- water vapour: large-scale condensation (the rain falls out at once), then
        # the cloud cover diagnosed from the result (PlaSim mklsp, mkclouds)
        cloud = ql = None
        if moist:
            heat, dqc, rain_ls = self.water.condensation(T_new, q_new, p_lay, m, cp,
                                                         p.gas_constant)
            T_new = T_new + heat
            q_new = q_new + dqc
            if self.water.rain_evaporation > 0:
                # precipitation falling through drier layers below evaporates (PlaSim mkrain):
                # large-scale rain forms where it condensed, Kuo rain in the convective
                # levels (by mass)
                src_ls = -dqc * m
                cl = (rain_levels > 0).astype(m.dtype) * m
                tot = cl.sum(0)
                src_cv = jnp.where(tot > 0, rain_conv * cl / jnp.maximum(tot, 1e-30), 0.0)
                src_cv = src_cv.at[-1].add(jnp.where(tot > 0, 0.0, rain_conv))
                dTe, dqe, P_sfc = self.water.evaporate_precipitation(
                    T_new, q_new, p_lay, m, cp, p.gas_constant, src_ls + src_cv)
                T_new, q_new = T_new + dTe, q_new + dqe
                P0 = rain_ls + rain_conv
                keep = jnp.where(P0 > 0, P_sfc / jnp.maximum(P0, 1e-30), 0.0)
                rain_ls, rain_conv = rain_ls * keep, rain_conv * keep
            T_new, q_new, rain_ls, rain_conv = _hold((T_new, q_new, rain_ls, rain_conv))
            dq = (q_new - g.q) / tau
            cloud = cloud_cover(T_new, q_new, g.ps, dc.vgrid.sigma, p.gas_constant,
                                rain_levels, rain_conv / tau * 86400.0)
            ql = cloud_water(T_new, q_new, g.ps, dc.vgrid.sigma, dc.vgrid.sigmah,
                             p.gas_constant, grav, cloud)
            cloud, ql = _hold((cloud, ql))
        dT = (T_new - g.T) / tau

        # --- surface energy budget (semi-implicit in sigma T^4): the ocean's slab, and on
        # land the soil/snow model
        C = self.surface_heat_capacity
        net = sw_abs + lw_down - SIGMA_SB * surf.Ts**4 - sh
        if moist:
            net = net - self._latent_heat(surf) * evap
        # decrease of the net flux per kelvin of Ts: emission, and with the boundary layer
        # also sensible and latent heat (implicit surface temperature)
        dflux = 4.0 * SIGMA_SB * surf.Ts**3 + fl["dsh"] + (fl["dlh"] if moist else 0.0)
        Fg = self.geothermal_flux
        extra = {}
        if self.ocean is not None and surf.deep_T is not None:
            # ocean heat transport into the surface layer (from the wind stress the
            # atmosphere feels), added below like a heat flux from beneath
            T_ml = surf.sst if surf.sst is not None else surf.Ts
            shield = self._ice_shield(surf)
            Q_ocean, deep_T = self.ocean.step(T_ml, surf.deep_T, taux * shield, tauy * shield, dt)
            Fg = Fg + Q_ocean
            extra["deep_T"] = deep_T
        Ts_star = surf.Ts + dt * (net + Fg) / (C + dt * dflux)
        if surf.precip_conv is not None:          # per-step share (amounts were over 2 dt)
            extra.update(precip_conv=surf.precip_conv + rain_conv * (dt / tau),
                         precip_ls=surf.precip_ls + rain_ls * (dt / tau),
                         cloud=cloud, cloud_water=ql)
        if surf.snow is not None:                 # land model and/or sea ice
            precip = (rain_conv + rain_ls) * (dt / tau)
            snowfall = jnp.where(T_new[-1] <= TMELT, precip, 0.0)
            snow_new = jnp.zeros_like(surf.snow)
            extra["snowfall"] = surf.snowfall + snowfall
        if self.land is not None and surf.soil_T is not None:
            mask = jnp.asarray(self.land.mask)
            TsL, soil, snow, water, runoff, _, C_top = self.land.step(
                surf.Ts, surf.soil_T, surf.snow, surf.soil_water, net, dflux, precip,
                snowfall, evap * dt, dt, Fg)
            Ts_star = jnp.where(mask, TsL, Ts_star)
            C = jnp.where(mask, C_top, C)
            snow_new = jnp.where(mask, snow, snow_new)
            extra.update(soil_T=jnp.where(mask[None], soil, surf.soil_T),
                         soil_water=jnp.where(mask, water, 0.0),
                         runoff=surf.runoff + jnp.where(mask, runoff, 0.0))
        if self.sea_ice is not None and surf.sea_ice is not None:
            ocean = jnp.asarray(self.sea_ice.mask)
            C_sea = self.surface_heat_capacity * jnp.ones_like(surf.Ts)
            sw_c = self.sw_ocean if surf.sw is not None else None
            if sw_c is not None:                  # the mixed layer is the ocean's top layer
                C_sea = sw_c.mixed_layer_capacity(surf.sw, C_sea)
            TsO, sst, hi, snow, C_ice = self.sea_ice.step(
                surf.Ts, surf.sst, surf.sea_ice, surf.snow, net, dflux, snowfall,
                evap * dt, C_sea, dt, Fg)
            if sw_c is not None:
                # the heat the mixed layer kept drives the ocean; its new top layer is the
                # sea temperature, its frazil heat freezes into sea ice (ocean_coupling.py)
                Q_ml = jnp.where(ocean, C_sea * (sst - surf.sst) / dt, 0.0)
                # the ice shields the water from the wind; under thick ice its base brakes it
                shield = self._ice_shield(surf)
                sw_new, T1, frazil = sw_c.step(surf.sw, taux * shield, tauy * shield, Q_ml, dt,
                                               lid=1.0 - shield)
                cov = jnp.asarray(sw_c.covered)
                open_water = cov & (hi < self.sea_ice.min_thickness)
                TsO = jnp.where(open_water, T1, TsO)
                # under ice too: water warmer than freezing melts the ice from below next step
                sst = jnp.where(cov, T1, sst)
                hi = hi + jnp.where(cov, frazil / (self.sea_ice.ice_density * L_FUSION), 0.0)
                extra["sw"] = sw_new
            if self.sea_glacier is not None:      # thick ice spreads under its own weight
                ui, vi = self.sea_glacier.velocity(hi, dc.tr, surf.Ts)   # cold ice is stiff
                hi = self.sea_glacier.advect(hi, ui, vi, dt)
            Ts_star = jnp.where(ocean, TsO, Ts_star)
            C = jnp.where(ocean, C_ice, C)
            snow_new = jnp.where(ocean, snow, snow_new)
            extra.update(sst=jnp.where(ocean, sst, Ts_star), sea_ice=jnp.where(ocean, hi, 0.0))
        if surf.snow is not None:
            extra["snow"] = snow_new
        ice = surf.ice + fallout
        Ts = Ts_star
        if self.condensable is not None:
            Ts, ice, flux = self.condensable.surface(Ts_star, ice, g.ps, C)
            # surface condensation (flux > 0) removes mass from the lowest layer,
            # sublimation (flux < 0) adds mass at the frost point
            dm = dm.at[-1].add(-flux * (tau / dt))
        if rad_new is not None:
            extra["rad"] = rad_new
        new_surf = SurfaceState(Ts=Ts, ice=ice, **extra)

        # --- mass exchange (conservative remap), on top of the other tendencies
        tend = GridTendencies(du=du, dv=dv, dT=dT, dq=dq)
        if self.condensable is not None:
            t_src = self.condensable.frost_point(g.ps)[None] * jnp.ones_like(g.T)
            g2 = GridFields(u=g.u, v=g.v, T=T_new, ps=g.ps)
            u2, v2, T2, ps2 = exchange_mass(dc, g2, dm, t_src)
            tend = GridTendencies(du=du + (u2 - g.u) / tau, dv=dv + (v2 - g.v) / tau,
                                  dT=(T2 - g.T) / tau, dps=(ps2 - g.ps) / tau, dq=dq)
        return tend, new_surf
