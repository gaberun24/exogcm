"""Two-layer ocean with Ekman transport and diffusion (physics/ocean.py)."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm import Config
from exogcm.grid.spectral import SpectralTransform
from exogcm.physics.ocean import Ocean
from exogcm.planets.surface_map import model_cells

jax.config.update("jax_enable_x64", True)

PLASIM_T21 = Path(__file__).resolve().parents[1] / "data" / "maps" / "plasim" / "T21"
OMEGA = 7.292e-5
R = 6.371e6


def grid(nlat=32):
    cfg = Config(nlat=nlat, nlev=5)
    tr = SpectralTransform.build(cfg)
    lat_e, _ = model_cells(tr.mu, tr.weights, cfg.nlon)
    lat = np.degrees(np.arcsin(np.asarray(tr.mu)))
    return cfg, lat_e, lat


def aqua(mask=None, depth=None, **kw):
    cfg, lat_e, lat = grid()
    shape = (cfg.nlat, cfg.nlon)
    m = np.ones(shape, bool) if mask is None else mask
    d = np.zeros(shape) if depth is None else depth
    return Ocean.build(m, d, lat_e, lat, R, OMEGA, **kw), lat


def trades(lat, shape, tau0=0.1):
    """Zonal wind stress: easterlies in the tropics, westerlies at 30-60 deg."""
    tx = -tau0 * np.cos(np.radians(3.0 * lat))[:, None] * np.ones(shape)
    tx = np.where(np.abs(lat)[:, None] > 75, 0.0, tx)
    return jnp.asarray(tx), jnp.zeros(shape)


def test_transport_conserves_heat():
    """Random temperatures and winds on Earth's continents: the transport only moves heat."""
    if not (PLASIM_T21 / "N032_surf_0172.sra").exists():
        pytest.skip("PlaSim T21 surface files not downloaded (tools/fetch_maps.sh)")
    from exogcm.planets.surface_map import read_plasim
    smap = read_plasim(PLASIM_T21 / "N032_surf_0129.sra", PLASIM_T21 / "N032_surf_0172.sra")
    o, lat = aqua(mask=~smap.land_mask)
    rng = np.random.default_rng(1)
    shape = o.mask.shape
    Ts = jnp.asarray(280 + 15 * rng.random(shape))
    Td = jnp.asarray(275 + 5 * rng.random(shape))
    tx, ty = jnp.asarray(0.2 * rng.standard_normal(shape)), jnp.asarray(0.2 * rng.standard_normal(shape))
    Qs, Qd, _ = o.tendencies(Ts, Td, tx, ty)
    area = o.geometry["area"]
    total = float(np.sum((np.asarray(Qs) + np.asarray(Qd)) * area))
    scale = float(np.sum((np.abs(np.asarray(Qs)) + np.abs(np.asarray(Qd))) * area))
    assert abs(total) < 1e-12 * scale
    assert np.all(np.asarray(Qs)[~o.mask] == 0)
    # with convection: the surface gain plus the deep layer's change is the transport
    dt = 1800.0
    Q, Td2 = o.step(Ts, Td, tx, ty, dt)
    Cs, Cd = o.capacity()
    heat = np.sum((np.asarray(Q) * dt + Cd * (np.asarray(Td2) - np.asarray(Td))) * area)
    assert abs(heat) < 1e-9 * scale * dt


def test_ekman_drift_and_equatorial_upwelling():
    o, lat = aqua()
    shape = o.mask.shape
    tx, ty = trades(lat, shape)
    Mx, My = o.mass_flux(tx, ty)
    lat_e = np.degrees(o.lat_edges[1:-1])
    My = np.asarray(My)[:, 0]
    # under the trade winds the surface water drifts poleward (to the right of the wind in
    # the north, to the left in the south); under the westerlies equatorward
    assert np.all(My[(lat_e > 8) & (lat_e < 25)] > 0)
    assert np.all(My[(lat_e < -8) & (lat_e > -25)] < 0)
    assert np.all(My[(lat_e > 35) & (lat_e < 55)] < 0)
    # near the equator the flow follows the wind (westward)
    row = np.argmin(np.abs(lat))
    assert float(Mx[row, 0]) < 0
    # divergence at the equator: upwelling of colder deep water cools the surface layer
    Ts = jnp.full(shape, 300.0)
    Td = jnp.full(shape, 290.0)
    Qs, Qd, _ = o.tendencies(Ts, Td, tx, ty)
    q = np.asarray(Qs)[:, 0]
    assert q[np.abs(lat) < 6].max() < -5.0
    # upwelling: the deep layer swaps water at its own temperature (no change while it is
    # uniform); downwelling (the subtropical convergence) brings warm surface water down
    qd = np.asarray(Qd)[:, 0]
    np.testing.assert_allclose(qd[np.abs(lat) < 6], 0.0, atol=1e-6)
    assert qd[(np.abs(lat) > 20) & (np.abs(lat) < 40)].max() > 5.0
    assert qd.min() > -1e-6


def test_tropical_heat_transport_is_poleward():
    """A warm equator over a colder deep layer: the Ekman cells carry heat poleward in the
    tropics of both hemispheres (Codron's aquaplanet); no wind: only diffusion, also
    poleward, and the transport vanishes without gradients."""
    o, lat = aqua()
    shape = o.mask.shape
    s2 = np.sin(np.radians(lat))[:, None] ** 2 * np.ones(shape)
    Ts = jnp.asarray(300.0 - 30.0 * s2)
    Td = jnp.asarray(290.0 - 20.0 * s2)
    tx, ty = trades(lat, shape)
    _, _, oht = o.tendencies(Ts, Td, tx, ty)
    pw = np.asarray(oht).sum(axis=1) / 1e15
    lat_e = np.degrees(o.lat_edges[1:-1])
    nh = (lat_e > 10) & (lat_e < 25)
    sh = (lat_e < -10) & (lat_e > -25)
    assert np.all(pw[nh] > 0.3) and np.all(pw[sh] < -0.3)
    assert pw[nh].max() < 6.0
    _, _, oht0 = o.tendencies(Ts, Td, jnp.zeros(shape), jnp.zeros(shape))
    d = np.asarray(oht0).sum(axis=1)
    assert np.all(d[lat_e > 5] > 0) and np.all(d[lat_e < -5] < 0)
    _, _, flat = o.tendencies(jnp.full(shape, 290.0), jnp.full(shape, 290.0),
                              jnp.zeros(shape), jnp.zeros(shape))
    np.testing.assert_allclose(np.asarray(flat), 0.0, atol=1e-3)


def test_no_flux_through_a_coast():
    o0, lat = aqua()
    mask = np.ones(o0.mask.shape, bool)
    mask[:, 10:14] = False                                     # a pole-to-pole continent
    o, _ = aqua(mask=mask)
    shape = mask.shape
    Ts = jnp.asarray(np.where(np.arange(shape[1]) < 12, 300.0, 270.0)[None] * np.ones(shape))
    tx = jnp.full(shape, 0.3)
    Qs, Qd, _ = o.tendencies(Ts, Ts - 5.0, tx, jnp.zeros(shape))
    np.testing.assert_array_equal(np.asarray(Qs)[:, 10:14], 0.0)
    # the interfaces next to the coast carry nothing (neither diffusion nor Ekman)
    assert o.geometry["kx_s"][:, 9].max() == 0.0 and o.geometry["kx_s"][:, 13].max() == 0.0
    assert not o.geometry["ek_x"][:, 9:14].any()


def test_convective_adjustment_mixes_the_layers():
    o, lat = aqua(diffusivity=0.0)
    shape = o.mask.shape
    Ts = jnp.full(shape, 272.0)
    Td = jnp.full(shape, 276.0)
    Q, Td2 = o.step(Ts, Td, jnp.zeros(shape), jnp.zeros(shape), 1800.0)
    Cs, Cd = o.capacity()
    mix = (Cs * 272.0 + Cd * 276.0) / (Cs + Cd)
    np.testing.assert_allclose(np.asarray(Td2), mix, rtol=1e-12)
    np.testing.assert_allclose(272.0 + np.asarray(Q) * 1800.0 / Cs, mix, rtol=1e-12)
    # stable: nothing happens
    Q, Td2 = o.step(Td, Ts, jnp.zeros(shape), jnp.zeros(shape), 1800.0)
    np.testing.assert_allclose(np.asarray(Q), 0.0, atol=1e-9)


def test_shallow_sea_layers():
    cfg, lat_e, lat = grid()
    shape = (cfg.nlat, cfg.nlon)
    depth = np.full(shape, 4000.0)
    depth[:, :5] = 30.0                                        # a shelf sea
    depth[:, 5:8] = 120.0
    o = Ocean.build(np.ones(shape, bool), depth, lat_e, lat, R, OMEGA)
    assert o.surface_depth[0, 0] == 30.0 and o.deep_depth[0, 0] == 0.0
    assert o.surface_depth[0, 6] == 50.0 and o.deep_depth[0, 6] == 70.0
    assert o.deep_depth[0, 20] == 150.0
    assert not o.geometry["ek_x"][:, :5].any()                 # no Ekman cell on the shelf


def test_earth_preset_with_two_layer_ocean():
    if not (PLASIM_T21 / "N032_surf_0129.sra").exists():
        pytest.skip("PlaSim T21 surface files not downloaded (tools/fetch_maps.sh)")
    from exogcm.dycore import run, startup, to_grid
    from exogcm.planets.builder import build, merge, preset
    cfg = merge(preset("Earth with continents (PlaSim T21 map, water cycle)"),
                {"run": {"duration_days": 3.0}, "ocean": {"model": "two_layer"}})
    dc, phys, s, *_ = build(cfg)
    assert phys.ocean is not None
    np.testing.assert_allclose(np.asarray(phys.surface_heat_capacity)[phys.ocean.mask],
                               1025.0 * 3990.0 * 50.0)
    s = jax.jit(lambda x: run(dc, x, 48 * 3, phys))(jax.jit(lambda x: startup(dc, x, phys))(s))
    assert np.all(np.isfinite(np.asarray(to_grid(dc, s.current).T)))
    assert np.all(np.isfinite(np.asarray(s.surface.deep_T)))
    _, p2, *_ = build(merge(cfg, {"ocean": {"model": "slab"}}))
    assert p2.ocean is None
