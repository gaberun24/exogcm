"""Tests for the dry dynamical core (M1)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm import Config, Params
from exogcm.dycore import Dycore, DycoreSettings, VerticalGrid, run, startup, to_grid
from exogcm.dycore.vertical import SemiImplicitMatrices
from exogcm.physics.held_suarez import HeldSuarez

CFG = Config(nlat=32, nlev=10)
EARTH = Params()


# ------------------------------------------------------------------ vertical

# From the reference ExoPlaSim run (its MOST_DIAG file, initsi printout):
# sigma, non-dimensional basic temperature t0 and height of each level [km].
PLASIM_SIGMA = [0.0383, 0.1191, 0.21085, 0.31685, 0.4368, 0.5668, 0.69935, 0.82335,
                0.9241, 0.9833]
PLASIM_T0 = 0.332375
PLASIM_HEIGHT_KM = [26.11361691, 15.72950832, 11.45651613, 8.44850810, 6.08576967,
                    4.17092166, 2.62720340, 1.42824218, 0.58010585, 0.12356845]


def test_sigma_levels_match_plasim():
    vg = VerticalGrid.build(10)
    assert vg.sigmah[-1] == pytest.approx(1.0)
    assert vg.dsigma.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(vg.sigma, PLASIM_SIGMA, atol=1e-12)


def test_reference_profile_and_heights_match_plasim():
    dc = Dycore.build(CFG, EARTH)
    np.testing.assert_allclose(np.asarray(dc.t0), PLASIM_T0, rtol=1e-6)
    # initsi: zh = g^T t0 * 0.001 * cv^2 / ga
    zh = np.asarray(dc.g).T @ np.asarray(dc.t0) * 0.001 * dc.cv**2 / EARTH.gravity
    np.testing.assert_allclose(zh, PLASIM_HEIGHT_KM, rtol=1e-6)


def test_hydrostatic_matrix_isothermal():
    """g^T T for T = 1 approximates -ln(sigma) (geopotential of a unit isothermal column)."""
    vg = VerticalGrid.build(20, "equidistant")
    si = SemiImplicitMatrices.build(vg, np.full(20, 1.0), 0.286)
    phi = si.g.T @ np.ones(20)
    np.testing.assert_allclose(phi[1:], -np.log(vg.sigma[1:]), rtol=0.02)


# ---------------------------------------------------------- balanced states

@pytest.mark.parametrize("t_iso", [250.0, 285.0])
def test_isothermal_rest_state_stays_at_rest(t_iso):
    """An isothermal atmosphere at rest with flat ps is an exact steady state."""
    dc = Dycore.build(CFG, EARTH)
    s = dc.rest_state()
    dT = (t_iso - dc.settings.reference_temperature) / dc.ct
    f = s.current
    temp = f.temperature.at[:, 0].set(dT * np.sqrt(2.0))       # constant field
    f = type(f)(vorticity=f.vorticity, divergence=f.divergence, temperature=temp,
                log_ps=f.log_ps, mean_ps=f.mean_ps)
    s = type(s)(current=f, previous=f, step=s.step)
    s = startup(dc, s)
    s = jax.jit(lambda x: run(dc, x, 96))(s)                   # 3 days
    g = to_grid(dc, s.current)
    assert float(jnp.max(jnp.abs(g.u))) < 1e-8
    assert float(jnp.max(jnp.abs(g.v))) < 1e-8
    np.testing.assert_allclose(np.asarray(g.T), t_iso, atol=1e-8)
    np.testing.assert_allclose(np.asarray(g.ps), EARTH.surface_pressure, rtol=1e-12)


def test_mean_log_ps_conserved_and_stable_short_held_suarez():
    dc = Dycore.build(CFG, EARTH)
    hs = HeldSuarez()
    s = dc.rest_state(jax.random.PRNGKey(0), noise_kelvin=0.5)
    s = startup(dc, s, hs)
    s = jax.jit(lambda x: run(dc, x, 32 * 20, hs))(s)           # 20 days
    g = to_grid(dc, s.current)
    assert np.all(np.isfinite(np.asarray(g.u)))
    assert float(jnp.max(jnp.abs(g.u))) < 120.0
    assert float(s.current.log_ps[0].real) == 0.0
    assert 180.0 < float(jnp.min(g.T)) and float(jnp.max(g.T)) < 330.0


def test_batched_planets_with_vmap():
    """Several initial states advance in one call (planet batching, docs/developer-notes.md)."""
    dc = Dycore.build(CFG, EARTH)
    hs = HeldSuarez()
    keys = jax.random.split(jax.random.PRNGKey(1), 3)
    states = jax.vmap(lambda k: dc.rest_state(k, noise_kelvin=0.5))(keys)
    out = jax.jit(jax.vmap(lambda x: run(dc, startup(dc, x, hs), 16, hs)))(states)
    assert out.current.temperature.shape == (3, CFG.nlev, CFG.ncoef)
    assert np.all(np.isfinite(np.asarray(out.current.temperature)))
