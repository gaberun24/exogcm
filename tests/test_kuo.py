"""M5 step 2: Kuo moist convection (physics/kuo.py)."""
import jax.numpy as jnp
import numpy as np

from exogcm import Config, Params
from exogcm.dycore import Dycore
from exogcm.physics.kuo import kuo
from exogcm.physics.moisture import H2O, Water

R, CP, G, KAPPA = 287.0, 1004.0, 9.81, 287.0 / 1004.0
L = H2O.l_vaporisation


def columns():
    """Two columns on the T21 L10 sigma levels: 0 = conditionally unstable (standard-
    atmosphere lapse rate, humid boundary layer, warm surface), 1 = warm isothermal
    atmosphere over a cooler surface (stable)."""
    vg = Dycore.build(Config(nlat=32, nlev=10), Params()).vgrid
    sig = np.asarray(vg.sigma)[:, None, None]
    ps = jnp.full((1, 2), 1.0e5)
    T = jnp.concatenate([298.0 * sig ** 0.19, np.full_like(sig, 300.0)], axis=2)
    rh = np.where(sig > 0.7, 0.8, 0.4)
    q = jnp.asarray(rh * np.asarray(Water.q_sat(T, sig * ps[None], R)))
    Ts = jnp.array([[300.0, 290.0]])
    acc = jnp.asarray(np.where(sig > 0.7, 2e-4, 0.0) * np.ones((1, 1, 2)))
    return vg, T, q, acc, Ts, ps


def column_sum(x, vg, ps):
    return np.asarray((x * np.asarray(vg.dsigma)[:, None, None]).sum(0) * ps / G)


def test_kuo_conserves_water_and_energy():
    vg, T, q, acc, Ts, ps = columns()
    T2, q2, rain, _ = kuo(Water(), T, q, acc, Ts, ps, vg.sigma, vg.dsigma, KAPPA, CP, R, G)
    rain = np.asarray(rain)
    assert rain[0, 0] > 0.1                                  # kg/m2 in one step: it rains
    dW = column_sum(q2 - q, vg, ps)
    dE = column_sum(CP * (T2 - T), vg, ps)
    np.testing.assert_allclose(dW[0, 0], -rain[0, 0], rtol=1e-10)   # water: vapour -> rain
    np.testing.assert_allclose(dE[0, 0], L * rain[0, 0], rtol=1e-10)  # energy: cp dT = L rain
    assert float((T2 - T)[:, 0, 0].max()) > 0.0              # the cloud warms
    assert float((T2 - T)[:, 0, 0].min()) >= 0.0


def test_kuo_leaves_stable_column_alone():
    vg, T, q, acc, Ts, ps = columns()
    T2, q2, rain, _ = kuo(Water(), T, q, acc, Ts, ps, vg.sigma, vg.dsigma, KAPPA, CP, R, G)
    assert float(rain[0, 1]) == 0.0
    np.testing.assert_array_equal(T2[:, 0, 1], T[:, 0, 1])
    np.testing.assert_array_equal(q2[:, 0, 1], q[:, 0, 1])


def test_kuo_needs_moisture_accession():
    vg, T, q, acc, Ts, ps = columns()
    T2, q2, rain, _ = kuo(Water(), T, q, jnp.zeros_like(acc), Ts, ps, vg.sigma, vg.dsigma,
                       KAPPA, CP, R, G)
    assert float(rain.max()) == 0.0
    np.testing.assert_array_equal(T2, T)
    np.testing.assert_array_equal(q2, q)


def test_kuo_dry_air_moistens_more():
    """beta = (1 - <RH>)^3: a drier cloud environment keeps more of the accession as vapour
    and rains less."""
    vg, T, q, acc, Ts, ps = columns()
    _, _, rain_humid, _ = kuo(Water(), T, q, acc, Ts, ps, vg.sigma, vg.dsigma, KAPPA, CP, R, G)
    sig = np.asarray(vg.sigma)[:, None, None]
    drier = jnp.where(sig < 0.7, 0.3 * q, q)                 # same boundary layer
    _, q2, rain_dry, _ = kuo(Water(), T, drier, acc, Ts, ps, vg.sigma, vg.dsigma, KAPPA, CP, R, G)
    assert float(rain_dry[0, 0]) < float(rain_humid[0, 0])
    assert float(column_sum(q2 - drier, vg, ps)[0, 0]) > float(-rain_humid[0, 0])


def test_kuo_marks_rain_levels_and_cloud_top():
    vg, T, q, acc, Ts, ps = columns()
    T2, _, _, lev = kuo(Water(), T, q, acc, Ts, ps, vg.sigma, vg.dsigma, KAPPA, CP, R, G)
    lev = np.asarray(lev)
    heated = np.asarray(T2 - T)[:, 0, 0] > 0
    np.testing.assert_array_equal(lev[:, 0, 0] > 0, heated)   # it rains where the cloud heats
    assert (lev[:, 0, 0] == 2).sum() == 1                     # one cloud top ...
    assert np.argmax(lev[:, 0, 0] == 2) == np.argmax(heated)  # ... the highest heated level
    assert not lev[:, 0, 1].any()
