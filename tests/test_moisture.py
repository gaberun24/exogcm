"""M5 step 1: water vapour transport, evaporation, large-scale condensation."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm import Config, Params
from exogcm.dycore import Dycore, run, startup, to_grid
from exogcm.physics.held_suarez import HeldSuarez
from exogcm.physics.moisture import R_V, Water
from exogcm.planets.builder import add_humidity, build, merge, preset


def column_water(dc, g):
    dp = np.asarray(dc.vgrid.dsigma)[:, None, None] * np.asarray(g.ps)[None]
    return np.asarray(dc.global_mean(jnp.asarray((np.asarray(g.q) * dp).sum(0) / dc.params.gravity)))


def test_dry_state_has_no_humidity():
    dc = Dycore.build(Config(nlat=32, nlev=10), Params())
    assert dc.rest_state().current.humidity is None
    assert to_grid(dc, dc.rest_state().current).q is None


def test_advection_conserves_water_held_suarez():
    """Water vapour carried by the Held-Suarez flow (no sources): global water is kept to
    within the small non-conservation of spectral advection and diffusion."""
    dc = Dycore.build(Config(nlat=32, nlev=10), Params())
    s = dc.rest_state(jax.random.PRNGKey(0), noise_kelvin=0.5)
    phys = HeldSuarez()
    s = jax.jit(lambda x: run(dc, x, 32 * 20, phys))(jax.jit(lambda x: startup(dc, x, phys))(s))
    s = add_humidity(dc, s, Water(initial_relative_humidity=0.5))
    w0 = column_water(dc, to_grid(dc, s.current))
    s = jax.jit(lambda x: run(dc, x, 32 * 5, phys))(s)
    g = to_grid(dc, s.current)
    assert np.all(np.isfinite(np.asarray(g.q)))
    assert abs(column_water(dc, g) / w0 - 1) < 0.01


def test_condensation_removes_supersaturation_and_conserves_energy():
    w = Water()
    T = jnp.array([[[230.0]], [[260.0]], [[290.0]]])
    p = jnp.array([[[3e4]], [[6e4]], [[9e4]]])
    m = jnp.array([[[3000.0]], [[3000.0]], [[3000.0]]])
    R, cp = 287.0, 1004.0
    q = 1.5 * w.q_sat(T, p, R)
    dT, dq, precip = w.condensation(T, q, p, m, cp, R)
    q2, T2 = q + dq, T + dT
    np.testing.assert_allclose(q2, w.q_sat(T2, p, R), rtol=2e-3)         # saturated after 2 Newton steps
    L = w.latent_heat(T)
    np.testing.assert_allclose(cp * dT, -L * dq, rtol=1e-12)              # energy kept
    np.testing.assert_allclose(precip, -(dq * m).sum(0), rtol=1e-12)
    dT0, dq0, p0 = w.condensation(T, 0.5 * w.q_sat(T, p, R), p, m, cp, R)
    assert float(jnp.abs(dT0).max()) == 0.0 and float(p0.max()) == 0.0   # unsaturated: nothing


def test_fix_negative_conserves_column():
    q = jnp.array([[[1e-3]], [[-2e-4]], [[5e-3]]])
    m = jnp.array([[[1000.0]], [[2000.0]], [[3000.0]]])
    q2 = Water.fix_negative(q, m)
    assert float(q2.min()) >= 0
    np.testing.assert_allclose((q2 * m).sum(0), (q * m).sum(0), rtol=1e-12)


def test_saturation_values():
    w = Water()
    # e_s(273.16 K) = 611 Pa -> q_s at 1000 hPa ~ 3.8 g/kg; at 300 K about 22 g/kg
    assert float(w.q_sat(273.16, 1e5, 287.0)) == pytest.approx(3.78e-3, rel=0.02)
    assert float(w.q_sat(300.0, 1e5, 287.0)) == pytest.approx(22.0e-3, rel=0.05)
    assert R_V == pytest.approx(461.5, rel=1e-3)


def test_aquaplanet_water_cycle_runs():
    cfg = merge(preset("Earth-like aquaplanet (water cycle)"), {"run": {"duration_days": 10.0}})
    dc, phys, s, *_ = build(cfg)
    assert s.current.humidity is not None and phys.water is not None
    s = jax.jit(lambda x: startup(dc, x, phys))(s)
    s = jax.jit(lambda x: run(dc, x, 48 * 10, phys))(s)
    g = to_grid(dc, s.current)
    q = np.asarray(g.q)
    assert np.all(np.isfinite(q)) and q.min() > -1e-4
    pw = float(column_water(dc, g))
    assert 3.0 < pw < 60.0                                   # kg/m2 (Earth: ~25)
    p_lay = np.asarray(dc.vgrid.sigma)[:, None, None] * np.asarray(g.ps)[None]
    rh = q / np.asarray(Water.q_sat(g.T, p_lay, dc.params.gas_constant))
    assert rh.max() < 1.2


def test_ice_saturation_and_rain_evaporation():
    """Below freezing the saturation is increasingly over ice (lower); falling rain
    evaporates in dry layers, conserving water and energy."""
    import jax.numpy as jnp
    import numpy as np
    from exogcm.physics.moisture import Water
    T = jnp.asarray([300.0, 273.16, 253.16, 230.0])
    e = np.asarray(Water.saturation_pressure(T))
    assert e[0] == pytest.approx(3531.67, rel=1e-4) and e[1] == pytest.approx(610.78, rel=1e-6)
    assert e[3] == pytest.approx(8.97, rel=0.03)               # ice at -43 C (Murray)
    from exogcm.species import SPECIES
    assert e[2] < float(SPECIES["H2O"].saturation_pressure(253.16))   # below the liquid value
    w = Water()
    nlev = 5
    Tc = jnp.linspace(250.0, 290.0, nlev)[:, None]
    p = jnp.linspace(3e4, 9.5e4, nlev)[:, None]
    m = jnp.full((nlev, 1), 1500.0)
    q = 0.3 * Water.q_sat(Tc, p, 287.0)                          # dry layers
    src = jnp.zeros((nlev, 1)).at[0].set(2.0)                    # 2 kg/m2 formed at the top
    dT, dq, P = w.evaporate_precipitation(Tc, q, p, m, 1004.0, 287.0, src)
    evap = float((dq * m).sum())
    assert 0.0 < evap < 2.0 and float(P[0]) == pytest.approx(2.0 - evap, rel=1e-12)
    heat = float((1004.0 * dT * m).sum()) + 2.501e6 * evap
    assert abs(heat) < 1e-6 * 2.501e6 * evap                      # cp dT = -L dq
    # saturated air: no evaporation
    qs = Water.q_sat(Tc, p, 287.0)
    _, dq2, P2 = w.evaporate_precipitation(Tc, qs, p, m, 1004.0, 287.0, src)
    assert float(jnp.abs(dq2).max()) == 0.0 and float(P2[0]) == pytest.approx(2.0)
