"""M5 step 4a: diagnostic cloud cover (physics/clouds.py, PlaSim mkclouds)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm.dycore import run, startup
from exogcm.physics.clouds import cloud_cover, critical_humidity, total_cover
from exogcm.physics.moisture import Water
from exogcm.planets.builder import build, merge, preset

R = 287.0
SIGMA = np.array([0.2, 0.5, 0.9])


def state(rh):
    """Three levels at 1000 hPa surface pressure with the given relative humidities."""
    T = jnp.array([220.0, 260.0, 285.0])[:, None, None] * jnp.ones((1, 1, 2))
    ps = jnp.full((1, 2), 1.0e5)
    q = jnp.asarray(rh)[:, None, None] * Water.q_sat(T, jnp.asarray(SIGMA)[:, None, None] * ps, R)
    return T, q, ps


def test_critical_humidity():
    np.testing.assert_allclose(critical_humidity(np.array([0.05, 0.5, 0.95])), [0.95, 0.85, 0.95])


def test_stratiform_cover_from_relative_humidity():
    T, q, ps = state([0.5, 0.91, 1.0])
    none = jnp.zeros(T.shape, int)
    c = np.asarray(cloud_cover(T, q, ps, SIGMA, R, none, jnp.zeros_like(ps)))
    assert c[0, 0, 0] == 0.0                                       # dry: no cloud
    assert c[1, 0, 0] == pytest.approx(((0.91 - 0.85) / 0.15) ** 2, rel=1e-6)
    assert c[2, 0, 0] == pytest.approx(1.0)                         # saturated: overcast
    np.testing.assert_allclose(total_cover(jnp.asarray(c))[0, 0],
                               1 - (1 - c[0, 0, 0]) * (1 - c[1, 0, 0]) * (1 - c[2, 0, 0]))


def test_convective_cover_follows_rain_rate():
    T, q, ps = state([0.3, 0.3, 0.3])                              # no stratiform clouds
    lev = jnp.array([2, 1, 1])[:, None, None] * jnp.array([[[1, 0]]])  # column 0 convects
    rain = jnp.array([[10.0, 0.0]])                                # mm/day
    c = np.asarray(cloud_cover(T, q, ps, SIGMA, R, lev, rain))
    C = 0.245 + 0.125 * np.log(10.0)                               # total convective cover
    per_level = 1 - (1 - C) ** (1 / 3)
    np.testing.assert_allclose(c[1:, 0, 0], per_level, rtol=1e-6)
    # the top is above sigma 0.4 and C >= 0.3: anvil
    assert c[0, 0, 0] == pytest.approx(per_level + 2 * (C - 0.3), rel=1e-6)
    assert not c[:, 0, 1].any()
    weak = np.asarray(cloud_cover(T, q, ps, SIGMA, R, lev, jnp.array([[0.1, 0.0]])))
    np.testing.assert_allclose(1 - np.prod(1 - weak[:, 0, 0]), 0.05, rtol=1e-6)  # lower limit


def test_aquaplanet_has_clouds():
    cfg = merge(preset("Earth-like aquaplanet (water cycle)"), {"run": {"duration_days": 5.0}})
    dc, phys, s, *_ = build(cfg)
    s = jax.jit(lambda x: startup(dc, x, phys))(s)
    s = jax.jit(lambda x: run(dc, x, 48 * 5, phys))(s)
    c = np.asarray(s.surface.cloud)
    assert c.shape == (dc.config.nlev, dc.config.nlat, dc.config.nlon)
    assert np.all(np.isfinite(c)) and c.min() >= 0.0 and c.max() <= 1.0
    total = float(dc.global_mean(total_cover(jnp.asarray(c))))
    assert 0.05 < total < 0.95
