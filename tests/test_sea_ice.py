"""Thermodynamic sea ice (physics/sea_ice.py): freezing, growth, melt, snow, albedo."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm.dycore import run, startup, to_grid
from exogcm.physics.land import L_FUSION, TMELT
from exogcm.physics.sea_ice import SeaIce

jax.config.update("jax_enable_x64", True)

PLASIM_T21 = Path(__file__).resolve().parents[1] / "data" / "maps" / "plasim" / "T21"
C50 = 1025.0 * 3990.0 * 50.0              # 50 m mixed layer
DT = 1800.0


def a(x):
    return jnp.full((1, 1), float(x))


def ice():
    return SeaIce(mask=np.ones((1, 1), bool))


def step(si, Ts, sst, h, snow, flux, snowfall=0.0, evap=0.0, dflux=0.0, C=C50, dt=DT):
    out = si.step(a(Ts), a(sst), a(h), a(snow), a(flux), a(dflux), a(snowfall), a(evap),
                  a(C), dt)
    return [float(x[0, 0]) for x in out]


def test_open_water_above_freezing_is_the_old_slab():
    si = ice()
    Ts, sst, h, snow, cap = step(si, 285.0, 285.0, 0.0, 0.0, -150.0, dflux=5.0)
    assert sst == pytest.approx(285.0 + DT * -150.0 / (C50 + DT * 5.0))
    assert Ts == sst and h == 0.0 and snow == 0.0 and cap == C50


def test_water_cooling_below_freezing_makes_ice_with_its_heat():
    si = ice()
    Tf = si.freezing_point
    C = 1025.0 * 3990.0 * 10.0
    Ts, sst, h, snow, _ = step(si, Tf + 0.01, Tf + 0.01, 0.0, 0.0, -400.0, C=C)
    deficit = -400.0 * DT + C * 0.01                       # J m-2 beyond the freezing point
    assert deficit < 0
    assert sst == pytest.approx(Tf) and Ts == pytest.approx(Tf)
    assert h == pytest.approx(-deficit / (si.ice_density * L_FUSION), rel=1e-12)


def test_ice_grows_at_the_bottom_with_the_conducted_heat():
    si = ice()
    Tf = si.freezing_point
    Ts0, h0 = 250.0, 1.0
    Ts, sst, h, snow, cap = step(si, Ts0, Tf, h0, 0.0, -100.0)
    Ci = si.ice_density * si.ice_heat_capacity * si.min_thickness
    # energy: what the surface lost = the skin's cooling + the latent heat of new ice
    assert -100.0 * DT == pytest.approx(Ci * (Ts - Ts0) - si.ice_density * L_FUSION * (h - h0),
                                        rel=1e-10)
    assert h > h0 and sst == pytest.approx(Tf) and cap == pytest.approx(Ci)
    # snow insulates: less growth under 50 kg m-2 of snow (light enough not to sink the ice)
    h_snowy = step(si, Ts0, Tf, h0, 50.0, -100.0)[2]
    assert 0 < h_snowy - h0 < h - h0


def test_surface_melt_takes_snow_then_ice():
    si = ice()
    Tf = si.freezing_point
    F = 300.0
    Ts, sst, h, snow, _ = step(si, TMELT, Tf, 1.0, 1.0, F)
    assert Ts == pytest.approx(TMELT)
    G = 1.0 / (1.0 / si.ice_conductivity + (1.0 / si.snow_density) / si.snow_conductivity)
    q = (F + G * (Tf - TMELT)) * DT                          # J m-2 available for melting
    assert snow == 0.0                                       # 1 kg m-2 needs only 0.33 MJ
    rL = si.ice_density * L_FUSION
    top = (q - 1.0 * L_FUSION) / rL
    bottom = G * (Tf - TMELT) * DT / rL                     # warm surface: melts below too
    assert bottom < 0
    assert h == pytest.approx(1.0 - top + bottom, rel=1e-12)


def test_snow_on_ice_and_snow_ice():
    si = ice()
    Tf = si.freezing_point
    # snowfall stays on the ice; sublimation takes snow first
    Ts, sst, h, snow, _ = step(si, 250.0, Tf, 0.5, 10.0, 0.0, snowfall=2.0, evap=0.5)
    assert snow == pytest.approx(11.5)
    # heavy snow on thin ice turns into ice (the snow/ice interface below the waterline)
    Ts, sst, h, snow, _ = step(si, 250.0, Tf, 0.2, 100.0, 0.0)
    total = snow + si.ice_density * h
    assert total == pytest.approx(100.0 + si.ice_density * 0.2, rel=1e-3)   # + bottom growth
    assert snow == pytest.approx((si.sea_water_density - si.ice_density) * h, rel=1e-9)


def test_thin_ice_and_snow_melt_into_warming_water():
    si = ice()
    Tf = si.freezing_point
    C = C50
    Ts, sst, h, snow, _ = step(si, Tf, Tf, 0.05, 5.0, 2000.0, C=C)
    H = 2000.0 * DT - si.ice_density * L_FUSION * 0.05 - L_FUSION * 5.0
    if H >= 0:
        assert h == 0.0 and snow == 0.0 and sst == pytest.approx(Tf + H / C)
    else:
        assert sst == pytest.approx(Tf) and h == pytest.approx(-H / (si.ice_density * L_FUSION))


def test_albedo():
    si = ice()
    np.testing.assert_allclose(np.asarray(si.albedo(jnp.array([273.0, 269.0, 250.0]))),
                               [0.5, 0.6, 0.7])


def test_seasonal_cycle_freezes_and_thaws():
    """A column under a yearly flux cycle: ice in winter, open water in summer, the water
    never colder than the freezing point."""
    si = ice()
    C = 1025.0 * 3990.0 * 30.0
    dt = 86400.0
    d = 4 * 5.67e-8 * 273**3

    def body(carry, it):
        Ts, sst, h, snow = carry
        F = -10.0 + 160.0 * jnp.sin(2 * np.pi * it / 360.0) - d * (Ts - 273.0)
        Ts, sst, h, snow, _ = si.step(Ts, sst, h, snow, F, a(d), a(0.0), a(0.0), a(C), dt)
        return (Ts, sst, h, snow), jnp.stack([Ts[0, 0], sst[0, 0], h[0, 0]])

    _, rec = jax.jit(lambda c: jax.lax.scan(body, c, jnp.arange(3 * 360)))(
        (a(275.0), a(275.0), a(0.0), a(0.0)))
    rec = np.asarray(rec)[-360:]
    assert rec[:, 1].min() >= si.freezing_point - 1e-9
    assert rec[:, 2].max() > 0.3 and rec[:, 2].min() == 0.0
    assert rec[:, 0].min() < si.freezing_point - 5.0         # cold ice surface in winter


def test_earth_preset_sea_ice():
    if not (PLASIM_T21 / "N032_surf_0129.sra").exists():
        pytest.skip("PlaSim T21 surface files not downloaded (tools/fetch_maps.sh)")
    from exogcm.planets.builder import build, merge, preset
    cfg = merge(preset("Earth with continents (PlaSim T21 map, water cycle)"),
                {"run": {"duration_days": 4.0}, "atmosphere": {"initial_temperature": 265.0}})
    dc, phys, s, *_ = build(cfg)
    si = phys.sea_ice
    assert si is not None
    np.testing.assert_array_equal(si.mask, ~phys.surface_map.land_mask)
    s = jax.jit(lambda x: run(dc, x, 48 * 4, phys))(jax.jit(lambda x: startup(dc, x, phys))(s))
    assert np.all(np.isfinite(np.asarray(to_grid(dc, s.current).T)))
    su = s.surface
    sst = np.asarray(su.sst)[si.mask]
    assert sst.min() >= si.freezing_point - 1e-9
    assert float(jnp.max(su.sea_ice)) > 0.0                   # the cold start freezes
    assert float(jnp.max(jnp.where(jnp.asarray(si.mask), 0.0, su.sea_ice))) == 0.0
    # off without a water cycle, and on request
    _, p2, *_ = build(merge(cfg, {"atmosphere": {"water": False}}))
    assert p2.sea_ice is None
    _, p3, *_ = build(merge(cfg, {"atmosphere": {"water": False}, "surface": {"sea_ice": True}}))
    assert p3.sea_ice is not None
    _, p4, *_ = build(merge(cfg, {"surface": {"sea_ice": False}}))
    assert p4.sea_ice is None


def test_heat_from_below_warms_water_and_melts_ice():
    si = ice()
    Tf = si.freezing_point
    out = si.step(a(280.0), a(280.0), a(0.0), a(0.0), a(0.0), a(0.0), a(0.0), a(0.0),
                  a(C50), DT, 0.5)
    assert float(out[1][0, 0]) == pytest.approx(280.0 + 0.5 * DT / C50)
    # under ice at the freezing point (no conduction): the heat melts the ice from below
    out = si.step(a(Tf), a(Tf), a(1.0), a(0.0), a(0.0), a(0.0), a(0.0), a(0.0),
                  a(C50), DT, 0.5)
    assert float(out[2][0, 0]) == pytest.approx(1.0 - 0.5 * DT / (si.ice_density * L_FUSION),
                                                rel=1e-12)
    # the limit stops growth at the bottom
    thick = SeaIce(mask=np.ones((1, 1), bool), max_thickness=2.0)
    out = thick.step(a(240.0), a(Tf), a(2.5), a(0.0), a(0.0), a(0.0), a(0.0), a(0.0),
                     a(C50), DT)
    assert float(out[2][0, 0]) == pytest.approx(2.5)
