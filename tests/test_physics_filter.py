"""ExoPlaSim-style physics filter (dycore/core.py: physics_filter_factors, filter_for_physics)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm import Config, Params
from exogcm.dycore import Dycore, run, startup, to_grid
from exogcm.dycore.core import (DycoreSettings, GridTendencies, diabatic_to_spectral,
                                   filter_for_physics, physics_filter_factors)
from exogcm.planets.builder import build, merge, preset, validate


@pytest.mark.parametrize("kind", ["exp", "lh", "cesaro"])
def test_filter_factors(kind):
    n = np.arange(22)
    f = physics_filter_factors(n, 21, DycoreSettings(physics_filter=kind))
    assert f[0] == 1.0 and np.all(np.diff(f) <= 0) and np.all(f > 0)
    if kind == "exp":
        assert f[-1] == pytest.approx(np.exp(-8.0)) and f[10] > 0.97
    if kind == "lh":
        assert f[-1] == pytest.approx(0.1)                     # default n0: f(N) = 0.1
    if kind == "cesaro":
        assert f[-1] == pytest.approx(1 - 21 / 22)
    assert np.all(physics_filter_factors(n, 21, DycoreSettings()) == 1.0)   # "none"


def test_gp_filter_removes_grid_scale_tendency_keeps_large_scale():
    cfg, prm = Config(nlat=32, nlev=10), Params()
    dc0 = Dycore.build(cfg, prm)
    dc = Dycore.build(cfg, prm, DycoreSettings(physics_filter="exp", physics_filter_at="gp"))
    g = to_grid(dc0, dc0.rest_state().current)
    lat = np.arcsin(np.asarray(dc0.tr.mu))[:, None]
    lon = np.asarray(dc0.tr.lon)[None, :]
    large = 1e-5 * np.cos(lat) ** 2 * np.ones((10, 1, 64))
    shortest = 1e-5 * np.cos(21 * lon) * np.ones((10, 32, 64))  # m = n = 21 after truncation

    def back(dcx, dT):
        z = jnp.zeros((10, 32, 64))
        sp = diabatic_to_spectral(dcx, GridTendencies(du=z, dv=z, dT=jnp.asarray(dT)), g)
        return np.asarray(dcx.tr.spec_to_grid(sp.temperature)) * dcx.ct * dcx.omega

    big0, big = back(dc0, large), back(dc, large)
    np.testing.assert_allclose(big, big0, rtol=1e-3, atol=1e-9)   # large scale kept
    # the shortest resolved wave (n = 21) is taken down by f(21) = e^-8
    unfiltered = np.abs(back(dc0, shortest)).max()
    assert unfiltered > 1e-7
    assert np.abs(back(dc, shortest)).max() < 1e-3 * unfiltered


def test_sp_filter_keeps_planetary_vorticity_and_mean_pressure():
    dc = Dycore.build(Config(nlat=32, nlev=10), Params(),
                      DycoreSettings(physics_filter="cesaro", physics_filter_at="sp"))
    s = dc.rest_state(jax.random.PRNGKey(1), noise_kelvin=2.0)
    f = filter_for_physics(dc, s.current)
    np.testing.assert_allclose(np.asarray(f.vorticity[:, 1]), np.asarray(s.current.vorticity[:, 1]))
    np.testing.assert_allclose(np.asarray(f.log_ps[0]), np.asarray(s.current.log_ps[0]))
    assert float(jnp.abs(f.temperature).sum()) < float(jnp.abs(s.current.temperature).sum())


def test_aquaplanet_runs_with_filter():
    cfg = merge(preset("Earth-like aquaplanet (water cycle)"),
                {"run": {"duration_days": 3.0, "physics_filter": "exp"}})
    assert validate(cfg) == []
    dc, phys, s, *_ = build(cfg)
    assert dc.settings.physics_filter == "exp" and float(dc.filter_gp[-1]) < 1e-3
    s = jax.jit(lambda x: run(dc, x, 48 * 3, phys))(jax.jit(lambda x: startup(dc, x, phys))(s))
    g = to_grid(dc, s.current)
    assert np.all(np.isfinite(np.asarray(g.T))) and float(g.q.min()) >= 0.0
    bad = merge(cfg, {"run": {"physics_filter": "box"}})
    assert any("physics_filter" in e for e in validate(bad))
