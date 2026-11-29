"""Checkpoint and continuation (io/restart.py), also at another resolution."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm.dycore import run, startup, to_grid
from exogcm.io.restart import CHECKPOINT, load_state, read_checkpoint, save_state

jax.config.update("jax_enable_x64", True)

MAPS = Path(__file__).resolve().parents[1] / "data" / "maps" / "plasim"


def earth(trunc=21, days=1.0):
    from exogcm.planets.builder import build, merge, preset
    cfg = merge(preset("Earth with continents (PlaSim T21 map, water cycle)"),
                {"run": {"duration_days": days, "truncation": trunc},
                 "surface": {"map": {"source": f"plasim:T{trunc}"}}})
    return build(cfg)


def test_same_resolution_continues_exactly(tmp_path):
    if not (MAPS / "T21" / "N032_surf_0129.sra").exists():
        pytest.skip("PlaSim T21 surface files not downloaded (tools/fetch_maps.sh)")
    dc, phys, s0, *_ = earth()
    adv = jax.jit(lambda x: run(dc, x, 24, phys))
    s1 = adv(jax.jit(lambda x: startup(dc, x, phys))(s0))
    straight = adv(s1)
    save_state(tmp_path / CHECKPOINT, s1, dc, phys)
    s2, needs_startup, t0 = load_state(tmp_path / CHECKPOINT, s0, dc, phys)
    assert not needs_startup and t0 == pytest.approx(int(s1.step) * dc.settings.timestep)
    # the checkpoint gives the state back bit for bit
    for a, b in zip(jax.tree_util.tree_leaves(s1), jax.tree_util.tree_leaves(s2)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    # ... so the continuation is the uninterrupted run. On the GPU the same program on the
    # same input is reproducible only to rounding (about 1e-12 after 24 steps on the RTX
    # 4070: the order of the sums in parallel reductions is not fixed), hence a tolerance
    resumed = adv(s2)
    for a, b in zip(jax.tree_util.tree_leaves(straight), jax.tree_util.tree_leaves(resumed)):
        a, b = np.asarray(a, float), np.asarray(b, float)
        assert np.abs(a - b).max() <= 1e-9 * max(np.abs(a).max(), 1e-300)


def test_low_to_high_resolution(tmp_path):
    if not (MAPS / "T42" / "N064_surf_0129.sra").exists():
        pytest.skip("PlaSim T42 surface files not downloaded (tools/fetch_maps.sh)")
    dc, phys, s0, *_ = earth(21)
    s1 = jax.jit(lambda x: run(dc, x, 48 * 3, phys))(jax.jit(lambda x: startup(dc, x, phys))(s0))
    save_state(tmp_path / CHECKPOINT, s1, dc, phys)
    arrays, meta = read_checkpoint(tmp_path / CHECKPOINT)
    assert meta["truncation"] == 21 and meta["land"].shape == (32, 64)
    g1 = to_grid(dc, s1.current)
    dc2, phys2, t2, *_ = earth(42)
    s2, needs_startup, t0 = load_state(tmp_path / CHECKPOINT, t2, dc2, phys2)
    assert needs_startup
    assert int(s2.step) * dc2.settings.timestep == pytest.approx(t0, abs=dc2.settings.timestep)
    g2 = to_grid(dc2, s2.current)
    # mass (global mean ps) kept within 0.5% after the mountains changed
    m1, m2 = float(dc.global_mean(g1.ps)), float(dc2.global_mean(g2.ps))
    assert m2 == pytest.approx(m1, rel=5e-3)
    # the large scales are the same: zonal-mean temperature of the lowest level
    lat1 = np.degrees(np.arcsin(np.asarray(dc.tr.mu)))
    lat2 = np.degrees(np.arcsin(np.asarray(dc2.tr.mu)))
    zm1 = np.interp(lat2[::-1], lat1[::-1], np.asarray(g1.T[-1]).mean(1)[::-1])
    zm2 = np.asarray(g2.T[-1]).mean(1)[::-1]
    assert np.abs(zm1 - zm2).max() < 2.0
    su = s2.surface
    ocean, land = phys2.sea_ice.mask, phys2.land.mask
    assert float(jnp.max(jnp.where(jnp.asarray(ocean), 0.0, su.sea_ice))) == 0.0
    assert np.all(np.asarray(su.sst)[ocean] >= phys2.sea_ice.freezing_point - 1e-9)
    assert np.all(np.asarray(su.snow)[phys2.land.glacier] == phys2.land.max_snow)
    assert np.all(np.asarray(su.soil_water)[~land] == 0.0)
    assert float(jnp.max(su.precip_conv)) == 0.0                 # totals start again
    # it runs on
    s3 = jax.jit(lambda x: run(dc2, x, 96, phys2))(jax.jit(lambda x: startup(dc2, x, phys2))(s2))
    assert np.all(np.isfinite(np.asarray(to_grid(dc2, s3.current).T)))


def test_simulate_writes_a_checkpoint(tmp_path):
    from exogcm import Config, Params
    from exogcm.dycore import Dycore
    from exogcm.io import simulate
    from exogcm.physics.held_suarez import HeldSuarez
    dc = Dycore.build(Config(nlat=32, nlev=5), Params())
    s = dc.rest_state()
    simulate(dc, s, HeldSuarez(), duration=86400.0, output_every=6 * 3600.0, out_dir=tmp_path)
    arrays, meta = read_checkpoint(tmp_path / CHECKPOINT)
    assert meta["model_seconds"] >= 86400.0 - 1
    assert "current/vorticity" in arrays and "step" in arrays
