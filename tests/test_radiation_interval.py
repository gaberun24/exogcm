"""Radiation computed every N steps and held in between (PlanetPhysics.radiation_every)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm.dycore import run, startup, to_grid
from exogcm.planets.builder import build, merge, preset

jax.config.update("jax_enable_x64", True)

LOCKED = {"run": {"truncation": 21, "levels": 10, "duration_days": 2.0},
          "planet": {"rotation_period_hours": 480.0},
          "orbit": {"tidally_locked": True, "substellar_lon": 0.0, "stellar_flux": 1000.0},
          "surface": {"albedo": 0.07, "heat_capacity": 2.0e7},
          "atmosphere": {"water": True, "radiation": "gray"}}


def model(hours):
    cfg = merge(merge(preset("Earth-like aquaplanet (water cycle)"), LOCKED),
                {"atmosphere": {"radiation_every_hours": hours}})
    notes = []
    return build(cfg, notes=notes) + (notes,)


def test_radiation_is_held_between_radiation_steps():
    dc, phys, s, *_, notes = model(4.0)
    n = phys.radiation_every
    assert n > 1 and any("radiation every" in x for x in notes)
    assert float(s.surface.rad.valid) == 0.0
    s = jax.jit(lambda x: startup(dc, x, phys))(s)
    one = jax.jit(lambda x: run(dc, x, 1, phys))
    stored = []
    for _ in range(2 * n + 1):
        s = one(s)
        stored.append((int(s.step) + 0, np.asarray(s.surface.rad.olr).copy()))
    assert float(s.surface.rad.valid) == 1.0
    # a new radiation exactly at the steps divisible by n, the same one in between
    changes = [k for (k, a), (_, b) in zip(stored[1:], stored[:-1]) if not np.array_equal(a, b)]
    assert changes and all(k % n == 0 for k in changes)
    assert len(changes) == sum(1 for k, _ in stored[1:] if k % n == 0)
    assert np.all(stored[-1][1] > 50.0) and np.all(stored[-1][1] < 500.0)        # W m-2


def test_tidally_locked_climate_is_the_same_with_sparse_radiation():
    """Ten days of a tidally locked aquaplanet: radiation every 4 hours against every step."""
    out = {}
    for hours in (0.0, 4.0):
        dc, phys, s, *_ = model(hours)
        steps = round(10 * 86400.0 / dc.settings.timestep)
        s = jax.jit(lambda x: run(dc, x, steps, phys))(jax.jit(lambda x: startup(dc, x, phys))(s))
        g = to_grid(dc, s.current)
        out[hours] = (float(dc.global_mean(s.surface.Ts)), float(dc.global_mean(g.T[-1])),
                      np.asarray(s.surface.Ts))
    assert phys.radiation_every > 1
    assert out[4.0][0] == pytest.approx(out[0.0][0], abs=0.3)                   # K
    assert out[4.0][1] == pytest.approx(out[0.0][1], abs=0.3)
    assert np.abs(out[4.0][2] - out[0.0][2]).mean() < 0.5
    assert np.isfinite(out[4.0][2]).all()


def test_every_step_by_default():
    dc, phys, s, *_ = model(0.0)
    assert phys.radiation_every == 1 and s.surface.rad is None
