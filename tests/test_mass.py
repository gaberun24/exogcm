"""M2 tests: species table, mixtures, conservative mass exchange, variable atmospheric mass."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm import Config, Params
from exogcm.dycore import Dycore, DycoreSettings, GridFields, combine, run, startup, to_grid
from exogcm.physics.held_suarez import HeldSuarez
from exogcm.physics.mass_exchange import PrescribedMassSource, exchange_mass
from exogcm.species import EARTH_AIR, SPECIES, Mixture

CFG = Config(nlat=32, nlev=10)
DAY = 86400.0


# ------------------------------------------------------------------ species

def test_co2_frost_points():
    co2 = SPECIES["CO2"]
    assert float(co2.frost_point(101325.0)) == pytest.approx(194.7, abs=1.5)   # dry ice
    assert float(co2.frost_point(610.0)) == pytest.approx(148.0, abs=1.5)      # Mars
    T = 160.0
    assert float(co2.frost_point(co2.saturation_pressure(T))) == pytest.approx(T, rel=1e-10)


def test_water_saturation():
    h2o = SPECIES["H2O"]
    assert float(h2o.saturation_pressure(373.15)) == pytest.approx(101325.0, rel=0.02)
    assert float(h2o.saturation_pressure(273.16)) == pytest.approx(611.0, rel=0.01)


def test_triple_points_are_on_the_curves():
    for s in SPECIES.values():
        if s.condensable and s.magnus is None:
            assert float(s.saturation_pressure(s.t_triple)) == pytest.approx(s.p_triple)


def test_earth_air_mixture():
    assert EARTH_AIR.molar_mass == pytest.approx(28.96e-3, rel=1e-3)
    assert EARTH_AIR.gas_constant == pytest.approx(287.0, rel=2e-3)
    assert EARTH_AIR.kappa == pytest.approx(0.286, rel=0.02)
    with pytest.raises(ValueError):
        Mixture({"N2": 0.5})


def test_pure_co2_params():
    p = Params.from_mixture(Mixture({"CO2": 1.0}))
    assert p.gas_constant == pytest.approx(188.9, rel=1e-3)


# ------------------------------------------------------------ column remap

def _random_grid(dc, key):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    s = (CFG.nlev, CFG.nlat, CFG.nlon)
    return GridFields(u=10 * jax.random.normal(k1, s), v=10 * jax.random.normal(k2, s),
                      T=250 + 20 * jax.random.normal(k3, s),
                      ps=1e5 + 1e3 * jax.random.normal(k4, s[1:]))


def test_exchange_is_identity_without_source():
    dc = Dycore.build(CFG, Params())
    g = _random_grid(dc, jax.random.PRNGKey(0))
    u, v, T, ps = exchange_mass(dc, g, jnp.zeros_like(g.T))
    for a, b in [(u, g.u), (v, g.v), (T, g.T), (ps, g.ps)]:
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-9)


def test_exchange_conserves_mass_momentum_enthalpy():
    dc = Dycore.build(CFG, Params())
    g = _random_grid(dc, jax.random.PRNGKey(1))
    grav = dc.params.gravity
    ds = jnp.asarray(dc.vgrid.dsigma)[:, None, None]
    m = ds * g.ps / grav
    key = jax.random.PRNGKey(2)
    dm = -0.3 * m * jax.random.uniform(key, g.T.shape)              # condensation
    dm = dm.at[-1].set(0.05 * m[-1])                                 # sublimation at the bottom
    t_src = 180.0
    u, v, T, ps = exchange_mass(dc, g, dm, jnp.asarray(t_src))
    m_new = ds * ps / grav
    np.testing.assert_allclose(np.asarray(m_new.sum(0)), np.asarray((m + dm).sum(0)), rtol=1e-12)
    removed = jnp.minimum(dm, 0.0)
    added = jnp.maximum(dm, 0.0)
    exp_mu = (m * g.u + removed * g.u).sum(0)                        # leaving mass carries u
    np.testing.assert_allclose(np.asarray((m_new * u).sum(0)), np.asarray(exp_mu), rtol=1e-9, atol=1e-6)
    exp_mT = (m * g.T + removed * g.T + added * t_src).sum(0)
    np.testing.assert_allclose(np.asarray((m_new * T).sum(0)), np.asarray(exp_mT), rtol=1e-10)


# -------------------------------------------------- variable mass in the model

def test_uniform_surface_sink_keeps_atmosphere_at_rest():
    """Remove 1 % of the atmosphere per day uniformly from the lowest layer for 10 days."""
    settings = DycoreSettings(variable_mass=True)
    dc = Dycore.build(CFG, Params(), settings)
    rate = 0.01 / DAY
    src = PrescribedMassSource(
        lambda dc, g: jnp.zeros_like(g.T).at[-1].set(-rate * g.ps / dc.params.gravity))
    s = startup(dc, dc.rest_state(), src)
    s = jax.jit(lambda x: run(dc, x, 320, src))(s)                   # 10 days
    g = to_grid(dc, s.current)
    t = (int(s.step) + 0) * settings.timestep
    expected = dc.params.surface_pressure * np.exp(-rate * t)
    assert float(dc.global_mean(g.ps)) == pytest.approx(expected, rel=2e-3)
    assert float(jnp.max(g.ps) - jnp.min(g.ps)) < 1e-6 * expected    # stays uniform
    assert float(jnp.max(jnp.abs(g.u))) < 1e-6
    assert float(jnp.max(jnp.abs(g.v))) < 1e-6


def test_polar_condensation_mass_budget_closes():
    """Held-Suarez plus a CO2-cap-like sink poleward of 60 deg in the two lowest layers.

    The global-mean ps must follow the integrated source exactly (mass fixer), and the
    circulation must stay finite.
    """
    settings = DycoreSettings(variable_mass=True)
    dc = Dycore.build(CFG, Params(), settings)
    lat = jnp.asarray(dc.tr.lat_deg)[None, :, None]
    sink_rate = 2.0e-4                                              # kg m-2 s-1 (~17 Pa/day)

    def rate(dc, g):
        r = jnp.where(jnp.abs(lat) > 60.0, -sink_rate, 0.0) * jnp.ones_like(g.T)
        return r.at[:-2].set(0.0)

    phys = combine(HeldSuarez(), PrescribedMassSource(rate))
    s = startup(dc, dc.rest_state(jax.random.PRNGKey(3), 0.5), phys)
    s = jax.jit(lambda x: run(dc, x, 32 * 20, phys))(s)              # 20 days
    g = to_grid(dc, s.current)
    polar_area_frac = float(dc.global_mean(jnp.where(jnp.abs(lat[0]) > 60.0, 1.0, 0.0)
                                           * jnp.ones((CFG.nlat, CFG.nlon))))
    # the target follows the source; the actual mean ps follows the target
    assert float(dc.global_mean(g.ps)) == pytest.approx(float(s.current.mean_ps), rel=1e-9)
    t = int(s.step) * settings.timestep
    expected_drop = 2 * sink_rate * dc.params.gravity * polar_area_frac * t
    drop = dc.params.surface_pressure - float(s.current.mean_ps)
    assert drop == pytest.approx(expected_drop, rel=0.02)
    assert np.all(np.isfinite(np.asarray(g.u)))
    assert float(jnp.max(jnp.abs(g.u))) < 120.0
