"""Land model (physics/land.py): soil conduction, snow, soil water, albedo; Earth preset."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm.dycore import run, startup, to_grid
from exogcm.physics.land import L_FUSION, TMELT, Land

jax.config.update("jax_enable_x64", True)

PLASIM_T21 = Path(__file__).resolve().parents[1] / "data" / "maps" / "plasim" / "T21"
SB = 5.670374419e-8


def column(n=1, glacier=False, cap=500.0, albedo=0.2):
    shape = (1, n)
    return Land(mask=np.ones(shape, bool), glacier=np.full(shape, glacier),
                ground_albedo=np.full(shape, albedo), field_capacity=np.full(shape, cap))


def a(x, n=1):
    return jnp.full((1, n), float(x))


def heat_content(land, Ts, soil, snow, water_unused=None):
    """Soil heat (layers, no snow blending) relative to 0 K, for snow-free columns."""
    z = np.array(land.layers)[:, None, None]
    return float((land.soil_capacity * z * np.asarray(soil)).sum()
                 + land.soil_capacity * land.top * float(np.asarray(Ts).sum()))


def test_conduction_conserves_heat_and_damps_with_depth():
    land = column()
    T = jnp.full((5, 1, 1), 280.0)
    z = [jnp.full((1, 1), d) for d in land.layers]
    c = [jnp.full((1, 1), land.soil_capacity)] * 5
    k = [jnp.full((1, 1), land.soil_conductivity)] * 5
    F, dt = 50.0, 3600.0
    Tn = land._conduct(T, jnp.full((1, 1), F), z, c, k, dt)
    gained = float(sum(land.soil_capacity * land.layers[j] * (Tn[j] - T[j])[0, 0]
                       for j in range(5)))
    assert gained == pytest.approx(F * dt, rel=1e-9)             # no flux through the bottom
    assert np.all(np.diff(np.asarray(Tn[:, 0, 0])) < 0)          # warmed from the top
    # uniform temperature and no flux: unchanged
    Tz = land._conduct(T, jnp.zeros((1, 1)), z, c, k, dt)
    np.testing.assert_allclose(np.asarray(Tz), 280.0, rtol=0, atol=1e-10)


def test_seasonal_wave_is_damped_and_delayed_in_the_soil():
    """A yearly sinusoidal surface flux: the deeper the layer, the smaller and later its
    temperature wave (skin depth sqrt(2 kappa / omega) ~ 2.7 m)."""
    land = column()
    year, dt = 360 * 86400.0, 86400.0
    Ts, soil = a(280.0), jnp.full((5, 1, 1), 280.0)
    d = 4 * SB * 280.0**3          # emission linearised around 280 K (net = F - d (Ts - 280))

    def body(carry, it):
        Ts, soil = carry
        F = 100.0 * jnp.sin(2 * np.pi * it * dt / year)
        out = land.step(Ts, soil, a(0.0), a(100.0), F - d * (Ts - 280.0), a(d), a(0.0), a(0.0),
                        a(0.0), dt)
        return (out[0], out[1]), jnp.concatenate([out[0].reshape(1), out[1][:, 0, 0]])

    _, rec = jax.jit(lambda c: jax.lax.scan(body, c, jnp.arange(3 * 360)))((Ts, soil))
    rec = np.asarray(rec)[2 * 360:]
    amp = (rec.max(0) - rec.min(0)) / 2
    assert np.all(np.diff(amp) < 0)
    assert amp[5] < 0.2 * amp[1]
    peak = rec.argmax(0)
    assert peak[3] > peak[1]                                    # later at depth


def test_rain_soil_water_and_runoff_conserve_water():
    land = column(cap=100.0)
    Ts, soil = a(290.0), jnp.full((5, 1, 1), 290.0)
    out = land.step(Ts, soil, a(0.0), a(80.0), a(0.0), a(4 * SB * 290.0**3),
                    a(30.0), a(0.0), a(-1.0), 1800.0)         # 30 mm rain, 1 mm dew
    _, _, snow, water, runoff, melt, _ = out
    assert float(snow[0, 0]) == 0.0 and float(melt[0, 0]) == 0.0
    assert float(water[0, 0]) == pytest.approx(100.0)
    assert float(runoff[0, 0]) == pytest.approx(80.0 + 31.0 - 100.0)


def test_snowfall_accumulates_and_evaporation_takes_snow():
    land = column()
    Ts, soil = a(260.0), jnp.full((5, 1, 1), 260.0)
    out = land.step(Ts, soil, a(20.0), a(50.0), a(0.0), a(4 * SB * 260.0**3),
                    a(5.0), a(5.0), a(0.5), 1800.0)
    _, _, snow, water, runoff, melt, _ = out
    assert float(snow[0, 0]) == pytest.approx(20.0 + 5.0 - 0.5)
    assert float(water[0, 0]) == pytest.approx(50.0)                  # soil untouched
    assert float(runoff[0, 0]) == 0.0


def test_snow_melts_at_the_melting_point_with_the_available_heat():
    land = column()
    dt = 1800.0
    Ts, soil = a(TMELT), jnp.full((5, 1, 1), TMELT)
    F = 400.0                                               # W m-2 into the surface
    out = land.step(Ts, soil, a(50.0), a(0.0), a(F), a(0.0), a(0.0), a(0.0), a(0.0), dt)
    Ts1, soil1, snow, water, runoff, melt, _ = out
    assert float(Ts1[0, 0]) == pytest.approx(TMELT)
    assert float(melt[0, 0]) == pytest.approx(F * dt / L_FUSION, rel=1e-10)  # soil stays at TMELT
    assert float(snow[0, 0]) + float(water[0, 0]) == pytest.approx(50.0)
    np.testing.assert_allclose(np.asarray(soil1), TMELT, atol=1e-9)
    # a thin snow cover melts completely and the rest of the heat warms the surface
    out = land.step(Ts, soil, a(0.5), a(0.0), a(F), a(0.0), a(0.0), a(0.0), a(0.0), dt)
    Ts2, soil2, snow2, water2, *_ , C = out
    assert float(snow2[0, 0]) == 0.0 and float(water2[0, 0]) == pytest.approx(0.5)
    used = 0.5 * L_FUSION + float(C[0, 0]) * (float(Ts2[0, 0]) - TMELT) \
        + land.soil_capacity * sum(land.layers[j] * (float(soil2[j, 0, 0]) - TMELT)
                                   for j in range(5))
    assert used == pytest.approx(F * dt, rel=1e-9)
    assert float(Ts2[0, 0]) > TMELT


def test_snow_insulates_the_soil():
    """A cold surface flux over a snow-covered column cools the soil less than over bare
    ground (snow conductivity 0.31 vs 1.8 W m-1 K-1)."""
    land = column()
    res = {}
    def body(carry, _):
        Ts, soil, snow = carry
        out = land.step(Ts, soil, snow, a(0.0), a(-80.0), 4 * SB * Ts**3, a(0.0), a(0.0),
                        a(0.0), 3600.0)
        return (out[0], out[1], out[2]), None

    run = jax.jit(lambda c: jax.lax.scan(body, c, None, length=240)[0])
    for snow0 in (0.0, 200.0):
        Ts, soil, snow = run((a(270.0), jnp.full((5, 1, 1), 270.0), a(snow0)))
        res[snow0] = (float(Ts[0, 0]), float(soil[1, 0, 0]))
    assert res[200.0][1] > res[0.0][1] + 1.0                     # warmer soil under snow
    assert res[200.0][0] < res[0.0][0]                           # colder snow surface


def test_albedo_and_wetness():
    land = column(n=3, albedo=0.15)
    Ts = jnp.array([[260.0, 268.16, 275.0]])
    deep = land.albedo(Ts, jnp.full((1, 3), 1e5))
    np.testing.assert_allclose(np.asarray(deep), [[0.8, 0.6, 0.4]], atol=1e-3)
    np.testing.assert_allclose(np.asarray(land.albedo(Ts, jnp.zeros((1, 3)))), 0.15)
    ten = land.albedo(jnp.full((1, 3), 250.0), jnp.full((1, 3), 10.0))
    np.testing.assert_allclose(np.asarray(ten), 0.15 + 0.5 * (0.8 - 0.15))
    g = column(glacier=True)
    assert float(g.albedo(a(250.0), a(0.0))[0, 0]) == pytest.approx(0.8)
    assert float(g.albedo(a(280.0), a(0.0))[0, 0]) == pytest.approx(0.6)
    wet = land.wetness(jnp.array([[0.0, 0.0, 1.0]]), jnp.array([[50.0, 400.0, 0.0]]))
    np.testing.assert_allclose(np.asarray(wet), [[0.25, 1.0, 1.0]])
    assert float(land.latent_heat(a(270.0), 2.5e6)[0, 0]) == pytest.approx(2.5e6 + L_FUSION)


def test_snow_limit_runs_off():
    land = column()
    out = land.step(a(250.0), jnp.full((5, 1, 1), 250.0), a(4999.0), a(0.0), a(0.0), a(0.0),
                    a(10.0), a(10.0), a(0.0), 1800.0)
    _, _, snow, water, runoff, *_ = out
    assert float(snow[0, 0]) == pytest.approx(5000.0)
    assert float(water[0, 0]) + float(runoff[0, 0]) == pytest.approx(9.0)


def test_earth_preset_land_model():
    if not (PLASIM_T21 / "N032_surf_0232.sra").exists():
        pytest.skip("PlaSim T21 surface files not downloaded (tools/fetch_maps.sh)")
    from exogcm.planets.builder import build, merge, preset
    cfg = merge(preset("Earth with continents (PlaSim T21 map, water cycle)"),
                {"run": {"duration_days": 4.0}})
    dc, phys, s, *_ = build(cfg)
    land = phys.land
    assert land is not None
    lat = np.degrees(np.arcsin(np.asarray(dc.tr.mu)))
    assert land.glacier[lat < -75].mean() > 0.8                  # Antarctica
    assert land.glacier[np.abs(lat) < 40].sum() == 0
    assert float(s.surface.snow[land.glacier].min()) == pytest.approx(5000.0)
    alb = land.ground_albedo[land.mask & ~land.glacier]
    assert 0.08 < alb.min() and alb.max() < 0.75                 # PlaSim background albedo
    s = jax.jit(lambda x: run(dc, x, 48 * 4, phys))(jax.jit(lambda x: startup(dc, x, phys))(s))
    g = to_grid(dc, s.current)
    assert np.all(np.isfinite(np.asarray(g.T)))
    su = s.surface
    for f in (su.Ts, su.soil_T, su.snow, su.soil_water, su.runoff, su.snowfall):
        assert np.all(np.isfinite(np.asarray(f)))
    assert float(jnp.min(su.soil_water)) >= 0.0
    assert np.all(np.asarray(su.soil_water) <= land.field_capacity + 1e-9)
    assert float(jnp.max(jnp.where(jnp.asarray(land.mask), 0.0, su.snow))) == 0.0
    # slab land is still available
    dc2, phys2, *_ = build(merge(cfg, {"surface": {"map": {"land_model": "slab"}}}))
    assert phys2.land is None


def test_geothermal_heat_enters_the_deepest_layer():
    land = column()
    T = jnp.full((5, 1, 1), 280.0)
    z = [jnp.full((1, 1), d) for d in land.layers]
    c = [jnp.full((1, 1), land.soil_capacity)] * 5
    k = [jnp.full((1, 1), land.soil_conductivity)] * 5
    Tn = land._conduct(T, jnp.zeros((1, 1)), z, c, k, 86400.0, 0.087)
    gained = float(sum(land.soil_capacity * land.layers[j] * (Tn[j] - T[j])[0, 0]
                       for j in range(5)))
    assert gained == pytest.approx(0.087 * 86400.0, rel=1e-9)
    assert float(Tn[4, 0, 0]) > float(Tn[0, 0, 0])
