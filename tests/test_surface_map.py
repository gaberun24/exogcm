"""Planet surface maps: elevation readers, sea level, regridding, orography in the dycore."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm import Config, Params
from exogcm.dycore import Dycore, run, startup, to_grid
from exogcm.dycore.core import DycoreSettings
from exogcm.planets.surface_map import (Elevation, lander_hoskins, model_cells,
                                           read_elevation, read_plasim, regrid,
                                           save_elevation, spectral_smoother)

PLASIM_T21 = Path(__file__).resolve().parents[1] / "data" / "maps" / "plasim" / "T21"


def continent(ny=180, nx=360, height=2000.0, depth=4000.0):
    """One rectangular continent (lat 10..50 N, lon -20..60 E) at `height`, ocean floor at
    -depth elsewhere."""
    e = Elevation(z=np.full((ny, nx), -depth))
    lat, lon = np.meshgrid(e.lat_centres, e.lon_centres, indexing="ij")
    z = np.where((lat > 10) & (lat < 50) & (lon > -20) & (lon < 60), height, -depth)
    return Elevation(z=z, name="continent")


def test_pixel_areas_and_sea_level_three_ways():
    e = continent()
    assert e.area_weights().sum() == pytest.approx(1.0, rel=1e-12)
    land = e.area_weights()[e.z >= 0].sum()
    assert e.ocean_fraction(0.0) == pytest.approx(1 - land)
    # the same sea level from the ocean fraction and from the water volume
    s1 = e.sea_level_for(ocean_fraction=1 - land - 1e-6)
    assert -4000.0 < s1 <= 2000.0 and e.ocean_fraction(s1) == pytest.approx(1 - land)
    # a flat sea floor floods all at once: any share up to it gives the floor level
    s2 = e.sea_level_for(ocean_fraction=0.3)
    assert s2 == pytest.approx(-4000.0) and e.ocean_fraction(s2) == pytest.approx(1 - land)
    v = e.water_layer(0.0)
    assert v == pytest.approx(4000.0 * (1 - land))
    assert e.sea_level_for(water_layer_m=v) == pytest.approx(0.0, abs=1e-6)
    # more water floods the continent
    assert e.sea_level_for(water_layer_m=v + 3000.0) > 2000.0
    with pytest.raises(ValueError):
        e.sea_level_for(sea_level_m=0.0, ocean_fraction=0.5)


def test_regrid_conserves_land_and_height():
    cfg = Config(nlat=32, nlev=5)
    dc = Dycore.build(cfg, Params())
    e = continent(ny=360, nx=720)
    m = regrid(e, 0.0, dc.tr.mu, dc.tr.weights, cfg.nlon)
    w = np.asarray(dc.tr.weights)
    cell = w[:, None] / w.sum() / cfg.nlon                   # cell area fractions
    land_px = e.area_weights()[e.z >= 0].sum()
    assert (m.land * cell).sum() == pytest.approx(land_px, rel=0.02)
    assert (m.orography * cell).sum() == pytest.approx(2000.0 * land_px, rel=0.02)
    # inside the continent: land, 2000 m; far from it: ocean, 4000 m deep
    lat = np.degrees(np.arcsin(np.asarray(dc.tr.mu)))
    lon = np.arange(cfg.nlon) * 360.0 / cfg.nlon
    j, i = np.argmin(np.abs(lat - 30)), np.argmin(np.abs(lon - 20))
    assert m.land[j, i] == 1.0 and m.orography[j, i] == pytest.approx(2000.0)
    j, i = np.argmin(np.abs(lat + 30)), np.argmin(np.abs(lon - 200))
    assert m.land[j, i] == 0.0 and m.ocean_depth[j, i] == pytest.approx(4000.0)
    # the longitude convention: model longitude 340 deg = -20 deg is the continent's edge
    assert 0.0 < m.land[np.argmin(np.abs(lat - 30)), np.argmin(np.abs(lon - 340))] < 1.0


def test_model_cells_are_the_gaussian_weights():
    dc = Dycore.build(Config(nlat=32, nlev=5), Params())
    lat_e, lon_e = model_cells(dc.tr.mu, dc.tr.weights, 64)
    w = np.asarray(dc.tr.weights)
    np.testing.assert_allclose(-np.diff(np.sin(np.radians(lat_e))), 2 * w / w.sum(), atol=1e-12)
    assert lon_e[0] == pytest.approx(-2.8125) and lon_e[-1] == pytest.approx(357.1875)


def test_lander_hoskins_and_smoothing():
    f = lander_hoskins(np.arange(22), 21)
    assert f[0] == 1.0 and f[-1] == pytest.approx(0.1) and np.all(np.diff(f) < 0)
    cfg = Config(nlat=32, nlev=5)
    dc = Dycore.build(cfg, Params())
    m = regrid(continent(), 0.0, dc.tr.mu, dc.tr.weights, cfg.nlon)
    raw = regrid(continent(), 0.0, dc.tr.mu, dc.tr.weights, cfg.nlon,
                 smooth=spectral_smoother(dc.tr, cfg.truncation, None))
    sm = regrid(continent(), 0.0, dc.tr.mu, dc.tr.weights, cfg.nlon,
                smooth=spectral_smoother(dc.tr, cfg.truncation))
    w = np.asarray(dc.tr.weights)[:, None]
    mean = lambda a: float((a * w).sum() / (w.sum() * cfg.nlon))   # noqa: E731
    assert mean(sm.orography) == pytest.approx(mean(m.orography), rel=1e-10)   # n = 0 kept
    assert sm.orography.min() > raw.orography.min()                   # less ringing


def test_png_and_npz_readers(tmp_path):
    from PIL import Image
    z16 = (np.linspace(0, 65535, 64)[None, :] * np.ones((32, 1))).astype(np.uint16)
    Image.fromarray(z16).save(tmp_path / "h.png")
    e = read_elevation(tmp_path / "h.png", min_m=-1000.0, max_m=3000.0)
    assert e.z.shape == (32, 64)
    assert e.z.min() == pytest.approx(-1000.0) and e.z.max() == pytest.approx(3000.0)
    with pytest.raises(ValueError):
        read_elevation(tmp_path / "h.png")
    saved = save_elevation(e, tmp_path / "h.npz", {"from": "test"})
    back = read_elevation(tmp_path / "h.npz")
    np.testing.assert_allclose(back.z, saved.z, rtol=1e-6)
    assert back.lon_start == -180.0


def test_resting_atmosphere_over_a_mountain_stays_at_rest():
    """Isothermal atmosphere in hydrostatic balance over a 4 km Gaussian mountain: the
    pressure-gradient terms cancel exactly in the spectral model, so it stays at rest."""
    cfg, prm = Config(nlat=32, nlev=10), Params()
    tmp = Dycore.build(cfg, prm)
    lat = np.arcsin(np.asarray(tmp.tr.mu))[:, None]
    lon = np.asarray(tmp.tr.lon)[None, :]
    r = np.arccos(np.clip(np.cos(lat - np.radians(40)) * np.cos(lon - np.pi), -1, 1))
    phis = 9.80665 * 4000.0 * np.exp(-(r / 0.25) ** 2)
    dc = Dycore.build(cfg, prm, DycoreSettings(reference_temperature=260.0), orography=phis)
    s = dc.rest_state()
    g0 = to_grid(dc, s.current)
    ps = np.asarray(g0.ps)
    assert float(dc.global_mean(g0.ps)) == pytest.approx(prm.surface_pressure, rel=1e-10)
    peak = np.unravel_index(np.argmax(phis), phis.shape)
    expect = np.exp(-(phis[peak] - phis.min()) / (prm.gas_constant * 260.0))
    assert ps[peak] / ps.max() == pytest.approx(expect, rel=0.05)      # spectral mountain
    s = jax.jit(lambda x: run(dc, x, 200))(startup(dc, s))
    g = to_grid(dc, s.current)
    assert float(jnp.max(jnp.abs(g.u))) < 1e-8 and float(jnp.max(jnp.abs(g.v))) < 1e-8
    np.testing.assert_allclose(np.asarray(g.ps), ps, rtol=1e-10)


def test_plasim_earth_t21():
    if not (PLASIM_T21 / "N032_surf_0129.sra").exists():
        pytest.skip("PlaSim T21 surface files not downloaded (tools/fetch_maps.sh)")
    m = read_plasim(PLASIM_T21 / "N032_surf_0129.sra", PLASIM_T21 / "N032_surf_0172.sra")
    dc = Dycore.build(Config(nlat=32, nlev=5), Params())
    assert m.orography.shape == (32, 64)
    assert m.land_fraction(dc.tr.weights) == pytest.approx(0.29, abs=0.01)
    assert 4000.0 < m.orography.max() < 6000.0                         # Tibet / Antarctica
    assert m.land[-1].all() and not m.land[0].any()                    # Antarctica, Arctic


def test_builder_with_an_imported_map(tmp_path):
    """A map from data/maps/<name>.npz: land and ocean properties per cell, shallow seas
    hold less heat, orography in the dycore, the run stays finite; surface.npz written."""
    from exogcm.io.output import OutputWriter
    from exogcm.planets.builder import build, merge, preset, validate
    (tmp_path / "maps").mkdir()
    e = continent(ny=180, nx=360, height=3000.0, depth=30.0)        # a shallow sea
    save_elevation(e, tmp_path / "maps" / "proba.npz")
    cfg = merge(preset("Earth-like aquaplanet (water cycle)"),
                {"run": {"duration_days": 2.0},
                 "surface": {"heat_capacity": 2.05e8,
                             "map": {"source": "proba", "sea_level_m": 0.0}}})
    assert validate(cfg) == []
    notes = []
    dc, phys, s, *_ = build(cfg, data_dir=tmp_path, notes=notes)
    assert any(n.startswith("surface map proba") for n in notes)
    m = phys.surface_map
    land = m.land_mask
    assert 0.02 < land.mean() < 0.2
    alb = np.asarray(phys.ground_albedo)
    assert np.all(alb[land] == 0.2) and np.all(alb[~land] == 0.07)
    C = np.asarray(phys.surface_heat_capacity)
    assert np.all(C[land] == 2.0e6)
    np.testing.assert_allclose(C[~land], 1025 * 3990 * 30.0, rtol=1e-6)   # 30 m deep sea
    assert np.all(np.asarray(phys.water.wetness)[land] == 0.2)
    assert float(jnp.abs(dc.surface_geopotential).max()) > 0
    g0 = to_grid(dc, s.current)
    hi = np.unravel_index(np.argmax(m.orography), m.orography.shape)
    assert float(g0.ps[hi]) < 0.8 * float(dc.global_mean(g0.ps))      # low pressure up there
    s = jax.jit(lambda x: run(dc, x, 48 * 2, phys))(jax.jit(lambda x: startup(dc, x, phys))(s))
    assert np.all(np.isfinite(np.asarray(to_grid(dc, s.current).T)))
    OutputWriter(tmp_path / "run", dc, False, phys)
    with np.load(tmp_path / "run" / "surface.npz") as z:
        np.testing.assert_allclose(z["orography"], m.orography)
        assert z["albedo"].shape == m.orography.shape
    bad = merge(cfg, {"surface": {"map": {"ocean_fraction": 1.5}}})
    assert any("ocean_fraction" in x for x in validate(bad))
    wrong = merge(cfg, {"surface": {"map": {"source": "plasim:T42"}}})
    assert any("truncation" in x for x in validate(wrong))


def test_earth_preset_runs():
    if not (PLASIM_T21 / "N032_surf_0129.sra").exists():
        pytest.skip("PlaSim T21 surface files not downloaded (tools/fetch_maps.sh)")
    from exogcm.planets.builder import build, merge, preset
    cfg = merge(preset("Earth with continents (PlaSim T21 map, water cycle)"),
                {"run": {"duration_days": 3.0}})
    dc, phys, s, *_ = build(cfg)
    s = jax.jit(lambda x: run(dc, x, 48 * 3, phys))(jax.jit(lambda x: startup(dc, x, phys))(s))
    g = to_grid(dc, s.current)
    assert np.all(np.isfinite(np.asarray(g.T)))
    assert float(jnp.max(jnp.abs(g.u))) < 80.0
    ps = np.asarray(g.ps)
    tibet = phys.surface_map.orography > 4000.0
    assert ps[tibet].mean() < 0.7e5                                    # ~ 600 hPa up there


def test_warm_start_profile():
    """surface.initial_profile: a cos^2(latitude) surface temperature (warm start); on a
    tidally locked planet by the angle from the substellar point; the sea not below freezing,
    the deep ocean 5 K colder."""
    if not (PLASIM_T21 / "N032_surf_0129.sra").exists():
        pytest.skip("PlaSim T21 surface files not downloaded (tools/fetch_maps.sh)")
    from exogcm.planets.builder import build, merge, preset
    cfg = merge(preset("Earth with continents (PlaSim T21 map, water cycle)"),
                {"run": {"duration_days": 1.0}})
    dc, phys, s, *_ = build(cfg)
    lat = np.degrees(np.arcsin(np.asarray(dc.tr.mu)))
    Ts = np.asarray(s.surface.Ts)
    sst = np.asarray(s.surface.sst)
    eq, pole = np.argmin(np.abs(lat)), np.argmin(lat)          # pole: Antarctica (land)
    assert abs(Ts[eq].mean() - 300.0) < 0.5
    assert np.all(sst[phys.sea_ice.mask] >= phys.sea_ice.freezing_point - 1e-9)
    deep = np.asarray(s.surface.deep_T)[phys.ocean.mask]
    assert np.all(deep >= phys.ocean.freezing_point - 1e-9)
    assert np.allclose(np.asarray(s.surface.deep_T)[eq][phys.ocean.mask[eq]],
                       sst[eq][phys.ocean.mask[eq]] - 5.0)
    soil = np.asarray(s.surface.soil_T)
    assert soil[:, phys.land.glacier].max() <= 273.16 + 1e-9
    assert Ts[pole].mean() < 262.0
    # tidally locked: warmest at the substellar point, the pole value on the night side
    locked = merge(cfg, {"orbit": {"tidally_locked": True, "substellar_lon": 0.0}})
    dc2, _, s2, *_ = build(locked)
    T2 = np.asarray(s2.surface.Ts)
    lon = np.degrees(np.asarray(dc2.tr.lon))
    j = np.argmin(np.abs(lon - 180.0))
    assert T2[eq, 0] > 295.0 and T2[eq, j] < 275.0
    # no profile: uniform as before
    _, p3, s3, *_ = build(merge(cfg, {"surface": {"initial_profile": None}}))
    soil3 = np.asarray(s3.surface.soil_T)[:, p3.land.mask & ~p3.land.glacier]
    assert np.ptp(soil3) == 0.0
