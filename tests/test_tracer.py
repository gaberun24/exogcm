"""Grid-point humidity transport (dycore/tracer.py)."""
import jax
import jax.numpy as jnp
import numpy as np

from exogcm import Config, Params
from exogcm.dycore import Dycore, run, startup, to_grid
from exogcm.dycore.core import DycoreSettings
from exogcm.dycore.tracer import TracerGeometry, _remap_z, transport
from exogcm.physics.held_suarez import HeldSuarez
from exogcm.physics.moisture import Water
from exogcm.planets.builder import add_humidity

NLEV, NLAT, NLON = 10, 32, 64


def setup():
    dc = Dycore.build(Config(nlat=NLAT, nlev=NLEV), Params())
    geo = dc.tracer_geo
    lat = np.arcsin(np.asarray(dc.tr.mu))[:, None]
    lon = np.asarray(dc.tr.lon)[None, :]
    return dc, geo, lat, lon


def cross_polar_wind(lat, lon, u0=40.0):
    """Solid-body rotation about an axis in the equatorial plane: the flow crosses both poles."""
    u = u0 * np.sin(lat) * np.cos(lon) * np.ones((NLEV, 1, 1))
    v = -u0 * np.sin(lon) * np.ones((NLEV, NLAT, 1))
    return jnp.asarray(u), jnp.asarray(v)


def bell(lat, lon, lon0=1.5 * np.pi):
    r = np.arccos(np.clip(np.cos(lat) * np.cos(lon - lon0), -1, 1))
    return np.where(r < np.pi / 3, 0.5 * (1 + np.cos(3 * r)), 0.0) * 1e-2 * np.ones((NLEV, 1, 1))


def test_geometry_matches_gaussian_weights():
    dc, geo, *_ = setup()
    np.testing.assert_allclose(-np.diff(geo.sin_edge), geo.weights, atol=1e-14)
    assert geo.sin_edge[0] == 1.0 and geo.sin_edge[-1] == -1.0
    mu = np.asarray(dc.tr.mu)
    assert np.all(geo.sin_edge[1:] < mu) and np.all(mu < geo.sin_edge[:-1])   # centres inside


def test_bell_over_the_poles_conserved_positive():
    dc, geo, lat, lon = setup()
    u, v = cross_polar_wind(lat, lon)
    ps = jnp.full((NLAT, NLON), 1e5)
    q0 = bell(lat, lon)
    w = np.asarray(geo.weights)[:, None]
    f = jax.jit(lambda q: transport(geo, q, ps, u, v, 3600.0, ps))
    q = jnp.asarray(q0)
    n = int(round(2 * np.pi * dc.params.radius / 40.0 / 3600.0))   # one revolution
    quarter = None
    for i in range(n):
        q = f(q)
        if i + 1 == n // 4:
            quarter = np.asarray(q)[0]
    q = np.asarray(q)
    assert abs((q * w).sum() / (q0 * w).sum() - 1) < 1e-12        # water conserved
    assert q.min() >= 0.0                                          # never negative
    assert q.max() <= q0.max() * (1 + 1e-12)                       # no new maximum
    j = np.unravel_index(np.argmax(quarter), quarter.shape)[0]
    assert np.degrees(lat[j, 0]) > 80.0                            # crossed the north pole
    err = np.sqrt(((q - q0) ** 2 * w).sum() / (q0 ** 2 * w).sum())
    assert err < 0.2                                               # T21, 278 steps


def test_uniform_humidity_stays_uniform_with_varying_pressure():
    dc, geo, lat, lon = setup()
    u, v = cross_polar_wind(lat, lon, u0=60.0)
    ps = jnp.asarray(1e5 + 2e3 * np.cos(lat) * np.sin(2 * lon))   # dp varies
    q = jnp.full((NLEV, NLAT, NLON), 4e-3)
    q2 = transport(geo, q, ps, u, v, 3600.0)
    np.testing.assert_allclose(np.asarray(q2), 4e-3, rtol=1e-12)


def test_whole_cell_shift_is_exact():
    """A zonal wind that moves everything by exactly three cells (Courant number 3)."""
    dc, geo, lat, lon = setup()
    dx = geo.radius * np.cos(lat) * geo.dlon
    dt = 3600.0
    u = jnp.asarray(3.0 * dx / dt * np.ones((NLEV, 1, NLON)))
    v = jnp.zeros((NLEV, NLAT, NLON))
    rng = np.random.default_rng(1)
    q = jnp.asarray(rng.uniform(0, 1e-2, (NLEV, NLAT, NLON)))
    q2 = transport(geo, q, jnp.full((NLAT, NLON), 1e5), u, v, dt)
    np.testing.assert_allclose(np.asarray(q2), np.roll(np.asarray(q), 3, -1), atol=1e-15)


def test_layers_stay_apart_in_a_sheared_flow_over_the_poles():
    """Winds that cross the poles with a different speed on every level, and humidity that
    depends on the level only. The flow has no divergence, so nothing should move between
    the layers. With the east-west step first, the swept area as the north-south amount
    and uneven air in the polar rows, these were off by a factor of 2.5 in a day (the next
    row 1.7)."""
    dc, geo, lat, lon = setup()
    u0 = np.linspace(-40.0, 40.0, NLEV)[:, None, None]
    u = jnp.asarray(u0 * np.sin(lat) * np.cos(lon))
    v = jnp.asarray(-u0 * np.sin(lon) * np.ones((1, NLAT, 1)))
    ps = jnp.full((NLAT, NLON), 1e5)
    prof = 1e-3 * 1.5 ** np.arange(NLEV)[::-1]         # half as much again in every layer up
    q0 = prof[:, None, None] * np.ones((1, NLAT, NLON))
    f = jax.jit(lambda q: transport(geo, q, ps, u, v, 1800.0, ps))
    q = jnp.asarray(q0)
    for _ in range(48):
        q = f(q)
    r = np.asarray(q) / q0
    assert np.abs(r[:, [0, -1]] - 1).max() < 0.02
    assert np.abs(r - 1).max() < 0.1


def test_flow_over_the_pole_keeps_the_air_of_every_row():
    """A uniform flow across the poles has no divergence: the air mass of every latitude
    row must stay what it was (it lost 0.2 % per step in the polar rows at 20 m/s)."""
    from exogcm.dycore.tracer import _level_polar_rows, _remap_x, _remap_y
    dc, geo, lat, lon = setup()
    u, v = cross_polar_wind(lat, lon, u0=20.0)
    dt = 1800.0
    dp = jnp.ones((NLEV, NLAT, NLON))
    (dp,) = _remap_y(geo, [dp], 0.5 * (v[..., :-1, :] + v[..., 1:, :]), dt)
    dx = geo.radius * jnp.asarray(geo.cos_lat)[:, None] * geo.dlon
    (dp,) = _remap_x([dp], 0.5 * (u + jnp.roll(u, 1, -1)) * dt / dx)
    uneven = float(np.abs(np.asarray(dp)[:, [0, -1]] - 1).max())     # 2.6 % in the polar cells
    dp, q = _level_polar_rows(dp, 3e-3 * dp)
    dp = np.asarray(dp)
    np.testing.assert_allclose(dp.mean(-1), 1.0, atol=2e-5)
    assert uneven > 0.02
    np.testing.assert_allclose(dp[:, [0, -1]], 1.0, atol=1e-4)        # the polar rows: every cell
    np.testing.assert_allclose(np.asarray(q) / dp, 3e-3, rtol=1e-5)


def test_vertical_remap_conserves_and_preserves_constants():
    rng = np.random.default_rng(2)
    dsigma = np.asarray(Dycore.build(Config(nlat=NLAT, nlev=NLEV), Params()).vgrid.dsigma)
    dp = jnp.asarray(rng.uniform(0.5, 1.5, (NLEV, 3, 4)) * dsigma[:, None, None] * 1e5)
    Q = jnp.asarray(rng.uniform(0, 1e-2, (NLEV, 3, 4))) * dp
    dp2, Q2 = _remap_z(dp, Q, dsigma)
    np.testing.assert_allclose(np.asarray(dp2.sum(0)), np.asarray(dp.sum(0)), rtol=1e-13)
    np.testing.assert_allclose(np.asarray(Q2.sum(0)), np.asarray(Q.sum(0)), rtol=1e-12)
    assert float(Q2.min()) >= 0.0
    _, C2 = _remap_z(dp, 3e-3 * dp, dsigma)
    np.testing.assert_allclose(np.asarray(C2 / dp2), 3e-3, rtol=1e-12)


def test_dycore_grid_humidity_conserves_water_held_suarez():
    """In the Held-Suarez flow the grid-point water is conserved to round-off and stays
    positive; it is the transport the planet presets use."""
    dc = Dycore.build(Config(nlat=NLAT, nlev=NLEV), Params(),
                      DycoreSettings(humidity_transport="grid"))
    assert dc.grid_humidity
    s = dc.rest_state(jax.random.PRNGKey(0), noise_kelvin=0.5)
    phys = HeldSuarez()
    s = jax.jit(lambda x: run(dc, x, 32 * 20, phys))(jax.jit(lambda x: startup(dc, x, phys))(s))
    s = add_humidity(dc, s, Water(initial_relative_humidity=0.5))
    assert s.current.humidity.shape == (NLEV, NLAT, NLON)

    def water(st):
        g = to_grid(dc, st.current)
        dp = np.asarray(dc.vgrid.dsigma)[:, None, None] * np.asarray(g.ps)[None]
        return float(dc.global_mean(jnp.asarray((np.asarray(g.q) * dp).sum(0))))
    w0 = water(s)
    s = jax.jit(lambda x: run(dc, x, 32 * 5, phys))(s)
    q = np.asarray(to_grid(dc, s.current).q)
    assert q.min() >= 0.0 and np.all(np.isfinite(q))
    assert abs(water(s) / w0 - 1) < 1e-3          # Robert filter on q: tiny drift only
