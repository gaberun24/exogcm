"""M4 tests: insolation, gray radiation, dry convection, condensation, and the global
CO2 budget (atmosphere + surface ice) of a Mars-like run."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm import Config
from exogcm.dycore import run, startup, to_grid
from exogcm.physics.condensation import Condensable
from exogcm.physics.convection import dry_adjustment
from exogcm.physics.gray_radiation import SIGMA_SB, GrayRadiation
from exogcm.physics.orbit import Orbit
from exogcm.planets.mars import mars_setup

SH = np.array([0.1, 0.3, 0.6, 0.85, 1.0])
DS = np.diff(np.concatenate([[0.0], SH]))
SIG = 0.5 * (np.concatenate([[0.0], SH[:-1]]) + SH)


# ----------------------------------------------------------------- insolation

def test_insolation_global_and_equator():
    orb = Orbit(flux=1000.0, year=360 * 86400.0, eccentricity=0.0, obliquity=0.0,
                diurnal_cycle=False)
    mu, w = np.polynomial.legendre.leggauss(64)
    lon = jnp.linspace(0, 2 * np.pi, 128, endpoint=False)
    q = np.asarray(orb.insolation(0.0, jnp.asarray(mu), lon, 86400.0))
    assert (q.mean(1) * w).sum() / 2 == pytest.approx(250.0, rel=1e-3)       # S/4
    q_diurnal = np.asarray(Orbit(flux=1000.0, obliquity=0.0).insolation(
        0.0, jnp.asarray(mu), lon, 86400.0))
    assert (q_diurnal.mean(1) * w).sum() / 2 == pytest.approx(250.0, rel=1e-2)


def test_kepler_distance_extremes():
    orb = Orbit(eccentricity=0.1, ls_perihelion=90.0, ls0=90.0)
    ls, r = orb.position(0.0)
    assert float(r) == pytest.approx(0.9, rel=1e-6)                         # perihelion
    _, r_half = orb.position(orb.year / 2)
    assert float(r_half) == pytest.approx(1.1, rel=1e-6)                    # aphelion


# ------------------------------------------------------------- gray radiation

def test_gray_isothermal_olr():
    """Isothermal column and surface: OLR = sigma T^4 for any optical depth.
    (An isothermal atmosphere is not in radiative equilibrium: its top cools to space.)"""
    rad = GrayRadiation(tau_surface=2.0)
    T = jnp.full((5, 2, 3), 250.0)
    Ts = jnp.full((2, 3), 250.0)
    ps = jnp.full((2, 3), 1e5)
    dT, lw_down, olr = rad.heating(SH, DS, T, Ts, ps, 1004.0, 9.81)
    np.testing.assert_allclose(np.asarray(olr), SIGMA_SB * 250.0**4, rtol=1e-12)
    assert np.all(np.asarray(dT) <= 0.0)


def test_gray_transparent_and_energy_conservation():
    rad0 = GrayRadiation(tau_surface=0.0)
    T = 200.0 + 50.0 * jnp.asarray(SIG)[:, None, None] * jnp.ones((5, 1, 1))
    Ts = jnp.full((1, 1), 290.0)
    ps = jnp.full((1, 1), 1e5)
    dT, lw_down, olr = rad0.heating(SH, DS, T, Ts, ps, 1004.0, 9.81)
    assert float(olr[0, 0]) == pytest.approx(SIGMA_SB * 290.0**4)
    np.testing.assert_allclose(np.asarray(dT), 0.0, atol=1e-15)
    rad = GrayRadiation(tau_surface=3.0)
    dT, lw_down, olr = rad.heating(SH, DS, T, Ts, ps, 1004.0, 9.81)
    # column energy: sum(cp dp/g dT) = (surface up - surface down) - OLR
    col = float((1004.0 * jnp.asarray(DS)[:, None, None] * 1e5 / 9.81 * dT).sum())
    surf_net_up = SIGMA_SB * 290.0**4 - float(lw_down[0, 0])
    assert col == pytest.approx(surf_net_up - float(olr[0, 0]), rel=1e-9)


# ----------------------------------------------------------------- convection

def test_dry_adjustment_stabilises_and_conserves():
    kappa = 0.286
    T = jnp.asarray([210.0, 230.0, 260.0, 300.0, 320.0])[:, None, None] * jnp.ones((5, 2, 2))
    Ta = dry_adjustment(T, SIG, DS, kappa)
    theta = np.asarray(Ta[:, 0, 0]) / SIG**kappa
    assert np.all(np.diff(theta) <= 1e-6)                                   # no instability
    assert float((jnp.asarray(DS)[:, None, None] * Ta).sum()) == pytest.approx(
        float((jnp.asarray(DS)[:, None, None] * T).sum()), rel=1e-12)


# --------------------------------------------------------------- condensation

def test_atmospheric_condensation_restores_frost_point():
    c = Condensable("CO2", mole_fraction=1.0)
    p = jnp.asarray([300.0])
    tf = float(c.frost_point(p)[0])
    T = jnp.asarray([tf - 5.0])
    m = jnp.asarray([80.0])
    dT, dm = c.atmosphere(T, p, m, 820.0)
    assert float(T[0] + dT[0]) == pytest.approx(tf)
    assert float(dm[0]) == pytest.approx(820.0 * 80.0 * 5.0 / c.latent_heat)
    dT, dm = c.atmosphere(jnp.asarray([tf + 5.0]), p, m, 820.0)
    assert float(dm[0]) == 0.0 and float(dT[0]) == 0.0


def test_surface_freeze_and_sublimate():
    c = Condensable("CO2", mole_fraction=1.0)
    ps = jnp.asarray(610.0)
    tf = float(c.frost_point(ps))
    C = 1e5
    Ts, ice, flux = c.surface(jnp.asarray(tf - 2.0), jnp.asarray(0.0), ps, C)
    assert float(Ts) == pytest.approx(tf)
    assert float(ice) == pytest.approx(2.0 * C / c.latent_heat)
    assert float(flux) == pytest.approx(float(ice))
    # warming with a small reservoir: all ice goes, the rest heats the surface
    Ts, ice2, flux = c.surface(jnp.asarray(tf + 10.0), jnp.asarray(0.1), ps, C)
    assert float(ice2) == pytest.approx(0.0, abs=1e-12)
    assert float(flux) == pytest.approx(-0.1)
    assert float(Ts) == pytest.approx(tf + 10.0 - 0.1 * c.latent_heat / C)


# ---------------------------------------------------- Mars-like global budget

def test_mars_co2_budget_closes():
    """Atmospheric mass + surface CO2 ice is conserved while caps form (60 sols)."""
    dc, phys, s = mars_setup(Config(nlat=32, nlev=10), T_init=170.0)
    grav = dc.params.gravity
    total0 = float(s.current.mean_ps) / grav
    s = startup(dc, s, phys)
    s = jax.jit(lambda x: run(dc, x, 96 * 60, phys))(s)
    g = to_grid(dc, s.current)
    ice = float(dc.global_mean(s.surface.ice))
    atm = float(dc.global_mean(g.ps)) / grav
    assert ice > 0.5                                         # caps formed (kg m-2 global mean)
    assert np.all(np.isfinite(np.asarray(g.T)))
    assert atm + ice == pytest.approx(total0, rel=2e-3)
    assert float(jnp.max(jnp.abs(g.u))) < 200.0
