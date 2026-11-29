"""MT_CKD water vapour continuum (radiation/continuum.py WaterContinuum)."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm.radiation.bands import BandSet
from exogcm.radiation.continuum import MTCKD_FILE, WaterContinuum
from exogcm.radiation.setup import DEFAULT_EDGES

jax.config.update("jax_enable_x64", True)

DATA = Path(__file__).resolve().parents[1] / "data" / "mtckd" / MTCKD_FILE
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="MT_CKD data not downloaded "
                                "(tools/fetch_mtckd.sh)")


def tropical_column(nlev=20, Ts=300.0):
    sig = (np.arange(nlev) + 0.5) / nlev
    p = sig * 1.0e5
    dp = np.full(nlev, 1.0e5 / nlev)
    T = np.maximum(Ts * sig ** 0.19, 200.0)                  # ~6.5 K/km, tropopause 200 K
    es = 610.78 * np.exp(17.27 * (T - 273.16) / (T - 35.86))
    q = 0.8 * 0.622 * es / p * (sig > 0.2)
    return p, dp, T, q


def test_window_continuum_magnitude_and_scaling():
    cont = WaterContinuum.from_file(DATA, DEFAULT_EDGES)
    assert "MT_CKD" in cont.version
    p, dp, T, q = tropical_column()
    tau = np.asarray(cont.tau(jnp.asarray(p), jnp.asarray(dp), jnp.asarray(T), jnp.asarray(q),
                              9.81, 28.96e-3))
    edges = np.asarray(DEFAULT_EDGES)
    mid = 0.5 * (edges[:-1] + edges[1:])
    window = (mid > 800) & (mid < 1250)
    col = tau.sum(0)
    # a moist tropical column: the 8-12 um window continuum is of order 0.1-2 (self-dominated)
    assert window.any() and 0.05 < col[window].mean() < 3.0
    # the self part grows with the square of the vapour: doubling q more than doubles tau
    tau2 = np.asarray(cont.tau(jnp.asarray(p), jnp.asarray(dp), jnp.asarray(T),
                               jnp.asarray(2 * q), 9.81, 28.96e-3)).sum(0)
    assert tau2[window].mean() > 2.5 * col[window].mean()
    # colder is more absorbing per molecule (negative temperature dependence of the self part)
    tc = np.asarray(cont.tau(jnp.asarray(p), jnp.asarray(dp), jnp.asarray(T - 20), jnp.asarray(q),
                             9.81, 28.96e-3)).sum(0)
    assert tc[window].mean() > col[window].mean()
    # dry air: nothing
    t0 = np.asarray(cont.tau(jnp.asarray(p), jnp.asarray(dp), jnp.asarray(T), jnp.zeros_like(jnp.asarray(q)),
                             9.81, 28.96e-3))
    assert np.all(t0 == 0.0)


def test_continuum_lowers_the_clear_sky_olr():
    """Band radiation without line tables: the continuum alone traps tens of W/m2 in a
    moist tropical column, mostly in the window."""
    from exogcm.radiation.scheme import BandRadiation
    bands = BandSet.build(DEFAULT_EDGES, ng=4, t_max=400.0)
    cont = WaterContinuum.from_file(DATA, DEFAULT_EDGES)
    base = dict(bands=bands, ktable=None, mole_fractions={"N2": 0.79, "O2": 0.21},
                molar_mass=28.96e-3, stellar_fractions=bands.stellar_fractions(5772.0),
                rayleigh_sigma=np.zeros(bands.nb))
    p, dp, T, q = tropical_column()
    nlev = T.size
    sigmah = (np.arange(nlev) + 1.0) / nlev
    dsig = np.full(nlev, 1.0 / nlev)
    sh = lambda a: jnp.asarray(a)[:, None, None]  # noqa: E731
    one = jnp.ones((1, 1))
    args = (sigmah, dsig, sh(T), 300.0 * one, 1.0e5 * one, 1004.0, 9.81, 0.0 * one, 0.0 * one,
            0.1 * one)
    olr_dry = float(BandRadiation(**base).compute(*args, q=sh(q))["olr"][0, 0])
    olr_c = float(BandRadiation(**base, water_continuum=cont).compute(*args, q=sh(q))["olr"][0, 0])
    assert olr_dry == pytest.approx(5.670374419e-8 * 300.0**4, rel=0.02)   # transparent
    assert 15.0 < olr_dry - olr_c < 150.0
