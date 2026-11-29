"""Tests for periodic output and the progress log."""
import json

import numpy as np

from exogcm import Config, Params
from exogcm.dycore import Dycore
from exogcm.io import simulate
from exogcm.physics.held_suarez import HeldSuarez
from exogcm.planets.mars import mars_setup


def test_three_hourly_output_held_suarez(tmp_path):
    dc = Dycore.build(Config(nlat=32, nlev=10), Params())
    s = dc.rest_state()
    calls = []
    simulate(dc, s, HeldSuarez(), duration=86400.0, output_every=3 * 3600.0, out_dir=tmp_path,
             progress=lambda **kw: calls.append(kw))
    snaps = sorted((tmp_path / "snapshots").glob("snap_*.npz"))
    assert len(snaps) == 9                                  # t = 0 and 8 x 3 h
    # progress for the GUI: compiling first (start-up steps, then the run loop, each timed),
    # then running with a falling time estimate
    assert calls[0] == {"phase": "compiling", "progress": 0.0}
    stages = [c["stage"] for c in calls if "stage_started" in c]
    assert stages == ["startup", "run"]                     # each compiled once
    i = next(k for k, c in enumerate(calls) if c.get("phase") == "running")
    first = calls[i]
    assert "eta_s" not in first and set(first["compile_s"]) == {"startup", "run"}
    assert all(v >= 0 for v in first["compile_s"].values())
    assert all(c["phase"] == "running" and c["eta_s"] >= 0 for c in calls[i + 1:])
    assert calls[-1]["progress"] >= 0.999 and calls[-1]["eta_s"] < 1e-3 * 86400
    d = np.load(snaps[-1])
    assert d["T"].shape == (10, 32, 64)
    assert float(d["time_s"]) >= 86400.0 - 1
    log = (tmp_path / "progress.log").read_text().splitlines()
    assert log[-1].endswith("finished")
    assert any("speed=" in line and "mean_ps=" in line for line in log)
    assert sum("compiled the run loop in" in line for line in log) == 1
    assert sum("compiled the start-up steps in" in line for line in log) == 1
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["nlat"] == 32 and len(meta["sigma"]) == 10


def test_unstable_time_step_is_halved_and_run_survives(tmp_path):
    """The failing GUI case: a slowly rotating, tidally locked CO2 planet with a 2.5 h time
    step blows up after ~4 days. simulate must detect it, halve the step and finish."""
    from dataclasses import replace

    from exogcm.planets.builder import build, merge, preset

    cfg = merge(preset("Tidally locked CO2 world (collapse test)"),
                {"run": {"duration_days": 1.0, "output_every_hours": 24.0}})
    dc, phys, s, spo, n_out = build(cfg)
    # force the old, too long time step (what the preset produced before the fix)
    from exogcm.dycore import Dycore
    bad = Dycore.build(dc.config, dc.params, replace(dc.settings, timestep=9000.0))
    s = bad.rest_state(None).replace(surface=s.surface)
    out = simulate(bad, s, phys, duration=10 * 86400.0, output_every=86400.0, out_dir=tmp_path)
    log = (tmp_path / "progress.log").read_text()
    assert "halving the time step" in log
    assert log.rstrip().endswith("finished")
    assert int(out.step) * 9000.0 / 2 ** log.count("halving the time step") >= 10 * 86400.0 - 1


def test_builder_caps_time_step():
    from exogcm.planets.builder import build, preset, stable_timestep
    dc, *_ = build(preset("Tidally locked CO2 world (collapse test)"))
    assert dc.settings.timestep <= stable_timestep(5.0e6, 21) + 1e-9
    assert dc.settings.timestep < 9000.0


def test_output_includes_surface_state(tmp_path):
    dc, phys, s = mars_setup(T_init=170.0)
    simulate(dc, s, phys, duration=6 * 3600.0, output_every=3 * 3600.0, out_dir=tmp_path)
    d = np.load(sorted((tmp_path / "snapshots").glob("snap_*.npz"))[-1])
    assert "surface_Ts" in d and "surface_ice" in d
    assert "mean_surface_ice" in (tmp_path / "progress.log").read_text()


def test_all_presets_build():
    from exogcm.planets.builder import PRESETS, build, preset
    for name in PRESETS:
        dc, phys, s, spo, n_out = build(preset(name))
        assert dc.settings.timestep > 0 and n_out >= 1, name
    # the gas constant follows the mixture: an H2/He envelope with 0.1% CH4 and CO2 has
    # a mean molar mass of 2.36 g/mol
    from exogcm.planets.builder import merge
    dc, phys, *_ = build(merge(preset("Earth-like, dry"), {"atmosphere": {
        "surface_pressure": 1.0e6, "lw_optical_depth": 2.0,
        "composition": {"H2": 0.848, "He": 0.15, "CH4": 0.001, "CO2": 0.001}}}))
    assert 3450 < dc.params.gas_constant < 3600


def _budget_closes(dc, phys, s, t=3.0e5):
    import jax.numpy as jnp
    from exogcm.dycore import to_grid
    g = to_grid(dc, s.current)
    p = dc.params
    cp = p.gas_constant / p.kappa
    e = {k: np.asarray(v) for k, v in phys.energy_budget(dc, g, s.surface, t).items()}
    r = phys._radiation(dc, g, s.surface, t, cp, p.gravity)
    dp = np.asarray(dc.vgrid.dsigma)[:, None, None] * np.asarray(g.ps)[None]
    column = (cp * np.asarray(r["dT"]) * dp / p.gravity).sum(0)          # W m-2 into the air
    np.testing.assert_allclose(e["toa_net"] - e["sfc_net"], column + e["sfc_sh"] + e["sfc_lh"], rtol=1e-6,
                               atol=1e-6 * np.abs(e["toa_in"]).max())
    assert np.all(np.isfinite(e["olr"])) and e["olr"].min() > 0
    np.testing.assert_allclose(e["sfc_lw_up"], 5.670374419e-8 * np.asarray(s.surface.Ts) ** 4)
    return e


def test_energy_budget_closes_gray_and_band(tmp_path):
    from pathlib import Path
    from exogcm.planets.builder import build, merge, preset
    e = _budget_closes(*mars_setup(T_init=190.0)[:3])
    np.testing.assert_allclose(e["toa_in"] - e["toa_out"], e["sfc_sw"], rtol=1e-12, atol=1e-9)
    if (Path(__file__).resolve().parents[1] / "data" / "cia").is_dir():
        dc, phys, s, *_ = build(merge(preset("Mars (CO2 freeze-out)"), {"atmosphere": {"radiation": "band"}}))
        e = _budget_closes(dc, phys, s)
        assert np.all(e["toa_in"] - e["toa_out"] >= e["sfc_sw"] - 1e-9)    # air absorbs some


def test_energy_budget_in_log_and_snapshots(tmp_path):
    dc, phys, s = mars_setup(T_init=190.0)
    simulate(dc, s, phys, duration=6 * 3600.0, output_every=3 * 3600.0, out_dir=tmp_path)
    log = (tmp_path / "progress.log").read_text().splitlines()
    last = [line for line in log if "toa_net=" in line][-1]
    for key in ("toa_in=", "toa_out=", "olr=", "sfc_net=", "sfc_sh="):
        assert key in last
    d = np.load(sorted((tmp_path / "snapshots").glob("snap_*.npz"))[-1])
    assert d["map_olr"].shape == (32, 64) and "map_toa_net" in d and "map_sfc_net" in d
