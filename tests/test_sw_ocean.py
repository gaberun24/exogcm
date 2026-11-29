"""The JAX port of the multi-layer ocean (physics/sw_ocean.py) against the numpy model it was
ported from (ocean_core.py of Gábor Hájas, not part of this repository: name its folder in
EXOGCM_OCEAN_CORE to run the two comparisons), and the budgets of the port."""
import math
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm.physics import sw_ocean as sw

jax.config.update("jax_enable_x64", True)

CORE = Path(os.environ.get("EXOGCM_OCEAN_CORE") or "no-such-folder")


def setup(res=4.0, max_lat=76.0, seed=0):
    p = sw.SWParams()
    nlat, nlon = int(round(2 * max_lat / res)), int(round(360 / res))
    rng = np.random.default_rng(seed)
    sea = np.ones((nlat, nlon), bool)
    sea[5:20, 10:16] = False                                    # a continent
    sea[22:30, 50:58] = False
    g = sw.SWGrid.build(res, max_lat, sea, p)
    lat = np.degrees(g.latc)[:, None] * np.ones((1, nlon))
    taux = -0.08 * np.cos(np.radians(3 * lat)) * (np.abs(lat) < 70)
    tauy = 0.01 * rng.standard_normal((nlat, nlon))
    Q = 60.0 * np.cos(np.radians(lat)) ** 2 - 30.0
    return p, g, taux, tauy, Q


@pytest.mark.skipif(not (CORE / "ocean_core.py").exists(), reason="the original numpy ocean model is not here (EXOGCM_OCEAN_CORE)")
def test_port_matches_the_numpy_core():
    sys.path.insert(0, str(CORE))
    import ocean_core as oc
    p, g, taux, tauy, Q = setup()
    po = oc.Params()
    go = oc.Grid.build(g.res_deg, g.max_lat, g.sea, po)
    so = oc.initial_state(go, po)
    s = sw.initial_state(g, p)
    dt = 2 * 86400.0
    n_sub = max(1, math.ceil(dt / sw.max_dt(g, p) - 1e-9))
    assert sw.max_dt(g, p) == pytest.approx(oc.max_dt(go, po), rel=1e-12)
    f = oc.Forcing(taux=taux, tauy=tauy, Q=Q)
    step = jax.jit(lambda st: sw.step(st, jnp.asarray(taux), jnp.asarray(tauy), jnp.asarray(Q),
                                      dt, g, p, n_sub))
    for _ in range(10):
        so, do = oc.step(so, f, dt, go, po)
        s, frazil, _ = step(s)
    for name in ("u", "v", "h", "T"):
        a, b = getattr(so, name), np.asarray(getattr(s, name))
        scale = np.abs(a).max() + 1e-30
        assert np.abs(a - b).max() < 1e-9 * scale, name
    np.testing.assert_allclose(np.asarray(frazil), do["frazil"], atol=1e-6 * (abs(do["frazil"]).max() + 1))
    sys.path.remove(str(CORE))


@pytest.mark.skipif(not (CORE / "ocean_core.py").exists(), reason="the original numpy ocean model is not here (EXOGCM_OCEAN_CORE)")
def test_port_matches_with_sinking_upwelling_and_exchange_momentum():
    """A start that makes every exchange between the layers work: a top layer far from its
    rest thickness (thin: entrainment; thick and cold: sinking; mean below H: upwelling from
    below) and moving layers (momentum of the exchanged water)."""
    sys.path.insert(0, str(CORE))
    import ocean_core as oc
    p, g, taux, tauy, Q = setup(seed=3)
    po = oc.Params()
    go = oc.Grid.build(g.res_deg, g.max_lat, g.sea, po)
    so = oc.initial_state(go, po)
    lat = np.degrees(g.latc)[:, None] * np.ones((1, g.sea.shape[1]))
    lon = np.degrees(g.lonc)[None, :] * np.ones((g.sea.shape[0], 1))
    h = np.array(so.h)
    T = np.array(so.T)
    h[0] = np.where(np.abs(lat) > 45, 420.0, 35.0 + 60.0 * np.cos(np.radians(lon)) ** 2)
    h[1] = np.where(np.abs(lat) > 55, 900.0, 520.0)
    T[0] = np.where(np.abs(lat) > 45, 274.0, 295.0)              # cold: not lighter than below
    T[1] = np.where(np.abs(lat) > 55, 275.2, 283.0)              # ... and than the abyss
    tm = g.sea.astype(float)
    rng = np.random.default_rng(5)
    u = 0.05 * rng.standard_normal(so.u.shape) * np.asarray(g.mu)
    v = 0.05 * rng.standard_normal(so.v.shape) * np.asarray(g.mv)
    u[0] += 1.5 * np.exp(-(lat / 12.0) ** 2) * np.asarray(g.mu)      # a fast top-layer jet: shear mixing
    so = oc.State(u, v, h * tm, T)
    s = sw.SWState(jnp.asarray(u), jnp.asarray(v), jnp.asarray(h * tm), jnp.asarray(T))
    dt = 86400.0
    n_sub = max(1, math.ceil(dt / sw.max_dt(g, p) - 1e-9))
    f = oc.Forcing(taux=taux, tauy=tauy, Q=Q)
    args = (jnp.asarray(taux), jnp.asarray(tauy), jnp.asarray(Q), dt, g)
    step = jax.jit(lambda st: sw.step(st, *args, p, n_sub))
    import dataclasses
    plain = dataclasses.replace(p, tau_sink_days=math.inf, restore_both_ways=False)
    noshear = dataclasses.replace(p, ri_crit=0.0)
    step_noshear = jax.jit(lambda st: sw.step(st, *args, noshear, n_sub))
    s_noshear, shear_effect = s, 0.0
    step_plain = jax.jit(lambda st: sw.step(st, *args, plain, n_sub))
    s_plain = s
    for _ in range(6):
        so, do = oc.step(so, f, dt, go, po)
        s, frazil, _ = step(s)
        s_plain, _, _ = step_plain(s_plain)
        s_noshear, _, _ = step_noshear(s_noshear)
        shear_effect = max(shear_effect, float(jnp.abs(s.u - s_noshear.u).max()))
    for name in ("u", "v", "h", "T"):
        a, b = getattr(so, name), np.asarray(getattr(s, name))
        scale = np.abs(a).max() + 1e-30
        assert np.abs(a - b).max() < 1e-9 * scale, name
    np.testing.assert_allclose(np.asarray(frazil), do["frazil"], atol=1e-6 * (abs(do["frazil"]).max() + 1))
    # the new exchanges did act in this case
    assert float(jnp.abs(s.h - s_plain.h).max()) > 1.0
    assert shear_effect > 0.05                                       # ... and so did the shear mixing
    sys.path.remove(str(CORE))


def test_heat_budget_closes():
    """The heat content changes by the surface heat plus the heat exchanged with the abyss."""
    p, g, taux, tauy, Q = setup(seed=1)
    s0 = sw.initial_state(g, p)
    dt = 86400.0
    n_sub = max(1, math.ceil(dt / sw.max_dt(g, p) - 1e-9))
    step = jax.jit(lambda st: sw.step(st, jnp.asarray(taux), jnp.asarray(tauy), jnp.asarray(Q),
                                      dt, g, p, n_sub))
    s = s0
    gained = 0.0
    frazil = 0.0
    for _ in range(20):
        s, fr, (av, ah, qh) = step(s)
        gained += float(qh) + float(ah)
        frazil += float((fr * g.area).sum())
    h0 = float(sw.diagnostics(s0, g, p)["heat"])
    h1 = float(sw.diagnostics(s, g, p)["heat"])
    # the change is the difference of two large numbers: rounding of the heat content itself
    # (1e-12 of it; the order of the GPU's parallel sums is not fixed) bounds the accuracy
    assert h1 - h0 == pytest.approx(gained + frazil, rel=1e-9, abs=1e-12 * abs(h0))


def test_rest_stays_at_rest():
    p, g, _, _, _ = setup(seed=2)
    s = sw.initial_state(g, p)
    T = jnp.asarray(np.asarray(p.T_init)[:, None, None] * np.ones((2, g.nlat, g.nlon)))
    s = sw.SWState(s.u, s.v, s.h, T)
    z = jnp.zeros((g.nlat, g.nlon))
    out, _, _ = sw.step(s, z, z, z, 86400.0, g, p, 2)
    assert float(jnp.abs(out.u).max()) < 1e-12 and float(jnp.abs(out.v).max()) < 1e-12


def test_separate_seas_are_found_and_each_keeps_its_own_water():
    """Two seas with land between them: both flow (min_basin_cells), a lake of a few cells
    stays out, and the slow restoring acts on the mean thickness of each sea, not on the
    mean of all the water."""
    import dataclasses
    from exogcm.physics.sw_ocean import basins
    res, max_lat = 4.0, 60.0
    nlat, nlon = int(2 * max_lat / res), int(360 / res)
    sea = np.zeros((nlat, nlon), bool)
    sea[6:24, 2:30] = True                      # a large sea ...
    sea[8:20, 70:] = True                       # ... a smaller one that reaches 180 deg
    sea[8:20, :1] = True                        # ... and continues on the other side
    sea[2:4, 40:42] = True                      # a lake of four cells
    label, n = basins(sea, 20)
    assert n == 2 and (label[6:24, 2:30] == 0).all()
    assert (label[8:20, 70:] == 1).all() and (label[8:20, 0] == 1).all()       # joined across 180
    assert (label[2:4, 40:42] == -1).all() and (label[~sea] == -1).all()
    p = sw.SWParams(tau_detrain_years=0.05)
    g = sw.SWGrid.build(res, max_lat, sea, p, min_basin_cells=20)
    assert g.n_basins == 2 and g.sea.sum() == sea.sum() - 4
    np.testing.assert_allclose(g.basin_area.sum(), g.area.sum(), rtol=1e-12)
    one = sw.SWGrid.build(res, max_lat, sea, p)                                 # the old way
    assert one.n_basins == 1 and one.sea.sum() == (label == 0).sum()
    # the first sea too full, the second too empty, the mean of all the water as it should be
    s = sw.initial_state(g, p)
    a0, a1 = g.basin_area
    extra = 30.0
    h = np.asarray(s.h).copy()
    h[0][label == 0] += extra
    h[0][label == 1] -= extra * a0 / a1
    assert abs((g.area * h[0]).sum() / g.area.sum() - p.H[0]) < 1e-9
    s = dataclasses.replace(s, h=jnp.asarray(h))
    zero = jnp.zeros((g.nlat, g.nlon))
    dt = float(sw.max_dt(g, p))
    n = int(math.ceil(40 * 86400.0 / dt))
    run = jax.jit(lambda x: jax.lax.fori_loop(0, n, lambda _, y: sw.step(y, zero, zero, zero, dt, g, p, 1)[0], x))
    h1 = np.asarray(run(s).h)[0]
    m0, m1 = h1[label == 0].mean(), h1[label == 1].mean()
    assert np.isfinite(h1).all()
    assert m0 - p.H[0] < 0.3 * extra and p.H[0] - m1 < 0.3 * extra * a0 / a1    # both went back
