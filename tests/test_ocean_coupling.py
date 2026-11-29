"""Coupling of the shallow-water ocean to the model grid (physics/ocean_coupling.py)."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm.dycore import run, startup, to_grid

jax.config.update("jax_enable_x64", True)

PLASIM_T21 = Path(__file__).resolve().parents[1] / "data" / "maps" / "plasim" / "T21"
pytestmark = pytest.mark.skipif(not (PLASIM_T21 / "N032_surf_0129.sra").exists(),
                                reason="PlaSim T21 surface files not downloaded")


def earth(**ocean):
    from exogcm.planets.builder import build, merge, preset
    cfg = merge(preset("Earth with continents (PlaSim T21 map, water cycle)"),
                {"run": {"duration_days": 2.0},
                 "ocean": {"model": "shallow_water", "sw": {"res_deg": 4.0, **ocean}}})
    return build(cfg)


def test_regridding_and_heat_handover():
    dc, phys, s, *_ = earth()
    c = phys.sw_ocean
    assert c is not None and c.covered.sum() > 0.8 * (~phys.surface_map.land_mask).sum() * 0.8
    # a smooth field survives the round trip model -> ocean -> model on covered cells
    lat = np.degrees(np.arcsin(np.asarray(dc.tr.mu)))[:, None] * np.ones((1, dc.config.nlon))
    f = 280.0 + 20.0 * np.cos(np.radians(lat)) ** 2
    back = np.asarray(c.to_atmosphere(c.to_ocean(jnp.asarray(f))))
    cov = c.covered
    assert np.abs(back[cov] - f[cov]).max() < 2.5
    # land values do not leak into the sea: a hot land does not warm the ocean cells
    hot = np.where(phys.surface_map.land_mask, 1000.0, f)
    o = np.asarray(c.to_ocean(jnp.asarray(hot)))
    assert o[c.grid.sea].max() < 301.0
    # the ocean gets exactly the heat the covered model cells gave
    Q = jnp.asarray(np.where(cov, 50.0 * np.sin(np.radians(lat)), 0.0))
    s2, T1, frazil, (_, abyss, _) = c.step(s.surface.sw, jnp.zeros_like(Q), jnp.zeros_like(Q),
                                           Q, 3600.0, budget=True)
    from exogcm.physics.sw_ocean import diagnostics
    h0 = float(diagnostics(s.surface.sw, c.grid, c.params)["heat"])
    h1 = float(diagnostics(s2, c.grid, c.params)["heat"])
    given = float((np.asarray(Q) * c.atm_area).sum()) * 3600.0
    # where the water would cool below freezing the deficit is returned as frazil heat
    # (it makes sea ice): the ocean's heat changes by the given heat plus the frazil, and by
    # what it exchanged with the abyss (cold polar water sinking, upwelling)
    frozen = float((np.asarray(frazil) * c.coverage).sum())
    assert h1 - h0 == pytest.approx(given + frozen + float(abyss), rel=1e-6,
                                    abs=1e-12 * abs(h0))


def test_coupled_earth_runs_and_restarts(tmp_path):
    from exogcm.io.restart import CHECKPOINT, load_state, save_state
    dc, phys, s, *_ = earth()
    adv = jax.jit(lambda x: run(dc, x, 48, phys))
    s1 = adv(jax.jit(lambda x: startup(dc, x, phys))(s))
    assert np.all(np.isfinite(np.asarray(to_grid(dc, s1.current).T)))
    o = s1.surface.sw
    assert np.all(np.isfinite(np.asarray(o.u))) and float(jnp.abs(o.u).max()) > 0.0
    sst = np.asarray(s1.surface.sst)[phys.sea_ice.mask]
    assert sst.min() >= phys.sea_ice.freezing_point - 1e-6
    save_state(tmp_path / CHECKPOINT, s1, dc, phys)
    s2, startup_needed, _ = load_state(tmp_path / CHECKPOINT, s, dc, phys)
    assert not startup_needed
    np.testing.assert_array_equal(np.asarray(s2.surface.sw.T), np.asarray(o.T))


def test_ice_shields_the_water_from_the_wind_and_its_base_brakes_it():
    import dataclasses
    from exogcm.physics.sw_ocean import SWState, diagnostics
    dc, phys, s, *_ = earth()
    c = phys.sw_ocean
    # the share of the wind stress that reaches the water: all of it over open water, most
    # of it through pack ice, none through a sea glacier
    ice = jnp.zeros_like(s.surface.sea_ice)
    shield = lambda h: np.asarray(phys._ice_shield(dataclasses.replace(s.surface, sea_ice=ice + h)))  # noqa: E731
    assert np.all(shield(0.0) == 1.0)
    assert 0.7 < shield(2.0).min() < 0.9
    assert shield(1000.0).max() < 1e-30
    # a moving top layer under thick, resting ice loses speed to the drag on the ice base,
    # without turning round; without the lid it keeps more of its motion
    o = s.surface.sw
    u = o.u.at[0].set(0.3 * jnp.asarray(c.grid.mu))
    o = SWState(u, o.v, o.h, o.T)
    zero = jnp.zeros_like(s.surface.Ts)
    free, lid = o, o
    for _ in range(12):
        free, _, _ = c.step(free, zero, zero, zero, 7200.0)
        lid, _, _ = c.step(lid, zero, zero, zero, 7200.0, lid=zero + 1.0)
    ke = lambda st: float(diagnostics(st, c.grid, c.params)["kinetic"])  # noqa: E731
    assert ke(lid) < 0.97 * ke(free) < ke(o)
    assert np.isfinite(np.asarray(lid.u)).all()


def test_a_model_grid_finer_than_the_ocean_is_fully_covered():
    """At T85 the model cells (1.4 deg) are smaller than the ocean's (here 4 deg): every model
    sea cell inside the ocean's walls must still see the ocean."""
    from exogcm import Config
    from exogcm.grid.spectral import SpectralTransform
    from exogcm.physics import sw_ocean as sw
    from exogcm.physics.ocean_coupling import SWCoupler
    from exogcm.planets.surface_map import model_cells
    cfg = Config(nlat=128, nlev=5)
    tr = SpectralTransform.build(cfg)
    lat = np.degrees(np.arcsin(np.asarray(tr.mu)))
    lon = np.degrees(np.asarray(tr.lon))
    lat_e, _ = model_cells(tr.mu, tr.weights, cfg.nlon)
    w = np.asarray(tr.weights, float)
    area = (6.371e6**2 * 2 * np.pi / cfg.nlon * 2 * w / w.sum())[:, None] * np.ones((1, cfg.nlon))
    res, max_lat = 4.0, 76.0
    sea_o = np.ones((int(2 * max_lat / res), int(360 / res)), bool)
    c = SWCoupler.build(sw.SWParams(), res, max_lat, sea_o, lat, lon, lat_e,
                        np.ones((cfg.nlat, cfg.nlon), bool), 600.0, area)
    inside = np.abs(lat) <= max_lat
    assert c.sampled.any() and np.all(c.covered[inside]) and not c.covered[~inside].any()
    # a smooth ocean field arrives on every covered model cell
    olat = np.degrees(c.grid.latc)[:, None] * np.ones((1, sea_o.shape[1]))
    f = 280.0 + 20.0 * np.cos(np.radians(olat)) ** 2
    back = np.asarray(c.to_atmosphere(jnp.asarray(f)))
    want = 280.0 + 20.0 * np.cos(np.radians(lat))[:, None] ** 2 * np.ones((1, cfg.nlon))
    assert np.abs(back - want)[c.covered].max() < 1.5
    # and the ocean still gets exactly the heat the covered model cells gave
    Q = jnp.asarray(np.where(c.covered, 40.0 * np.sin(np.radians(lat))[:, None] + 5.0, 0.0))
    s0 = sw.initial_state(c.grid, c.params)
    s1, _, frazil, (_, abyss, _) = c.step(s0, jnp.zeros_like(Q), jnp.zeros_like(Q), Q, 600.0, budget=True)
    h0 = float(sw.diagnostics(s0, c.grid, c.params)["heat"])
    h1 = float(sw.diagnostics(s1, c.grid, c.params)["heat"])
    given = float((np.asarray(Q) * c.atm_area).sum()) * 600.0
    frozen = float((np.asarray(frazil) * np.where(c.coverage > 0, c.coverage, 0.0)).sum())
    assert h1 - h0 == pytest.approx(given + float(abyss), rel=1e-6, abs=1e-12 * abs(h0) + abs(frozen) + 1.0)
