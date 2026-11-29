"""Sea glaciers: the spreading of thick floating ice (physics/sea_glacier.py)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm import Config
from exogcm.grid.spectral import SpectralTransform
from exogcm.physics.sea_glacier import SeaGlacier
from exogcm.planets.surface_map import model_cells

jax.config.update("jax_enable_x64", True)
R = 6.371e6


def setup(nlat=48):
    cfg = Config(nlat=nlat, nlev=5)
    tr = SpectralTransform.build(cfg)
    lat_e, _ = model_cells(tr.mu, tr.weights, cfg.nlon)
    lat = np.degrees(np.arcsin(np.asarray(tr.mu)))[:, None] * np.ones((1, cfg.nlon))
    lon = np.degrees(np.asarray(tr.lon))[None, :] * np.ones((nlat, 1))
    return cfg, tr, lat_e, lat, lon


def test_ice_cap_spreads_outward_and_keeps_its_volume():
    cfg, tr, lat_e, lat, lon = setup()
    sg = SeaGlacier.build(np.ones(lat.shape, bool), lat_e, R, 9.81)
    # a 1 km thick cap within 30 deg of the north pole
    h = jnp.asarray(np.where(lat > 60.0, 1000.0, 0.0))
    u, v = sg.velocity(h, tr)
    v = np.asarray(v)
    edge = np.argmin(np.abs(lat[:, 0] - 60.0))
    assert np.all(v[edge] < 0)                                     # southward = outward
    # inside a uniformly spreading disk u_r ~ (div u) r / 2: at the edge, r = 30 deg of arc
    rate = float(sg.spreading_rate(jnp.full(lat.shape, 1000.0))[0, 0])
    expect = rate * np.radians(30.0) * R / 2.0
    assert 0.3 * expect < -v[edge].mean() < 1.5 * expect
    h2 = sg.advect(h, jnp.asarray(u), jnp.asarray(v), 86400.0 * 30)
    vol = lambda x: float((np.asarray(x) * sg.area).sum())  # noqa: E731
    assert vol(h2) == pytest.approx(vol(h), rel=1e-12)
    assert float(h2[edge + 1].max()) > 0.0                         # ice moved past the edge


def test_thin_ice_and_land_do_not_flow():
    cfg, tr, lat_e, lat, lon = setup()
    land = (lat > 40) & (lat < 50)
    sg = SeaGlacier.build(~land, lat_e, R, 9.81)
    h = jnp.asarray(np.where(lat > 55.0, 1000.0, np.where(lat < -60, 5.0, 0.0)))
    u, v = sg.velocity(h, tr)
    h2 = np.asarray(sg.advect(h, u, v, 86400.0 * 30))
    assert np.all(h2[land] == np.asarray(h)[land])                 # nothing crosses into land
    np.testing.assert_allclose(h2[lat < -60], 5.0)                 # thin pack ice stays


def test_cold_ice_is_stiff():
    """The depth-mean rate factor: ice whose surface is at the freezing point is as soft as
    temperate ice, the -10 C slab is near the reference value, and the ice of a 180 K night
    side flows a thousand times less."""
    cfg, tr, lat_e, lat, lon = setup(nlat=32)
    sg = SeaGlacier.build(np.ones(lat.shape, bool), lat_e, R, 9.81)
    rate = lambda T: float(sg.rate(jnp.asarray(T)))  # noqa: E731
    assert rate(271.25) == pytest.approx(1.7e-24, rel=0.1)         # Cuffey and Paterson: -2 C
    assert 3.5e-25 < rate(263.15) < 1.7e-24                        # top at -10 C, base warmer
    assert rate(243.15) < rate(263.15) < rate(271.0)
    assert 1e-29 < rate(180.0) < 1e-3 * rate(263.15)
    assert sg.rate(None) == sg.rate_factor
    # the spreading follows: the same 1 km slab under a cold and under a mild sky
    h = jnp.full(lat.shape, 1000.0)
    cold = float(sg.spreading_rate(h, jnp.full(lat.shape, 180.0))[0, 0])
    mild = float(sg.spreading_rate(h, jnp.full(lat.shape, 263.15))[0, 0])
    assert cold < 1e-3 * mild and mild * 3.15576e7 == pytest.approx(0.31, rel=0.2)   # per year


def test_the_ice_flows_towards_the_open_sea():
    """Thick ice all over, but for an open disc around (0 N, 180 E): the ice flows towards the
    disc from all sides, fastest at its rim; with thick ice everywhere nothing moves."""
    cfg, tr, lat_e, lat, lon = setup(nlat=32)
    sg = SeaGlacier.build(np.ones(lat.shape, bool), lat_e, R, 9.81)
    R_ = np.radians
    ang = np.degrees(np.arccos(np.cos(R_(lat)) * np.cos(R_(lon - 180.0))))     # from the centre
    h = jnp.asarray(np.where(ang > 40.0, 800.0, 0.0))
    u, v = (np.asarray(x) for x in sg.velocity(h, tr))
    # the unit vector towards the centre of the disc, in (east, north) components
    east = np.cos(R_(0.0)) * np.sin(R_(180.0 - lon))
    north = -np.sin(R_(lat)) * np.cos(R_(180.0 - lon))
    norm = np.maximum(np.hypot(east, north), 1e-9)
    inward = (u * east + v * north) / norm
    ring = (ang > 45.0) & (ang < 120.0)
    assert np.mean(inward[ring] > 0) > 0.97                       # towards the open sea
    near, far = inward[(ang > 42) & (ang < 55)].mean(), inward[(ang > 140)].mean()
    assert near > 5 * abs(far) and near * 3.15576e7 > 1e3          # m per year at the rim
    u0, v0 = (np.asarray(x) for x in sg.velocity(jnp.full(lat.shape, 800.0), tr))
    assert np.hypot(u0, v0).max() < 1e-3 * np.hypot(u, v).max()
