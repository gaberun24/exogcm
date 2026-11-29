"""M6 tests: band radiation building blocks and solvers (synthetic optical properties)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm import Config
from exogcm.dycore import run, startup, to_grid
from exogcm.physics.gray_radiation import SIGMA_SB, GrayRadiation
from exogcm.planets.mars import mars_setup
from exogcm.radiation.bands import DEFAULT_EDGES, BandSet, band_flux_fraction
from exogcm.radiation.continuum import CIATable, rayleigh_cross_section
from exogcm.radiation.ktable import KTable, mix_random_overlap, rebin
from exogcm.radiation.scheme import gray_band_radiation
from exogcm.radiation.solver import delta_eddington_layer, shortwave_fluxes

SH = np.array([0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0])
DS = np.diff(np.concatenate([[0.0], SH]))


# ------------------------------------------------------------------- bands

def test_planck_bands_sum_to_sigma_t4():
    for T in (50.0, 288.0, 1500.0, 5772.0):
        assert band_flux_fraction(DEFAULT_EDGES, T).sum() == pytest.approx(1.0, abs=3e-3)


def test_planck_table_interpolation():
    bs = BandSet.build(DEFAULT_EDGES, ng=4, t_max=500.0)
    T = jnp.asarray([150.5, 288.0, 333.3])
    np.testing.assert_allclose(np.asarray(bs.planck(T)).sum(-1), SIGMA_SB * np.asarray(T) ** 4,
                               rtol=3e-3)


# ------------------------------------------------------------------ k tables

def test_rebin_preserves_mean_and_sorts():
    rng = np.random.default_rng(0)
    k = rng.lognormal(size=64)
    w = np.full(64, 1 / 64)
    gw = np.polynomial.legendre.leggauss(8)[1] / 2
    kr = rebin(k, w, gw)
    assert np.all(np.diff(kr) >= 0)
    assert (kr * gw).sum() == pytest.approx(k.mean(), rel=1e-12)


def test_random_overlap_of_gray_gases_is_additive():
    gw = np.polynomial.legendre.leggauss(4)[1] / 2
    a = KTable.gray(2.0, nb=3, gw=gw, name="A")
    b = KTable.gray(0.5, nb=3, gw=gw, name="B")
    mix = mix_random_overlap([a, b], [0.25, 0.75])
    np.testing.assert_allclose(mix.k, 0.25 * 2.0 + 0.75 * 0.5, rtol=1e-12)


def test_ktable_interpolation_exact_on_grid_and_log_linear():
    gw = np.array([0.5, 0.5])
    p = np.array([1e2, 1e4, 1e6])
    T = np.array([100.0, 300.0])
    k = np.zeros((3, 2, 1, 2))
    k[:, :, 0, 0] = (p[:, None] / 1e4) ** 1 * (T[None, :] / 100.0)
    k[:, :, 0, 1] = 2 * k[:, :, 0, 0]
    tab = KTable(p=p, T=T, k=k, gw=gw)
    out = np.asarray(tab.interp(jnp.asarray([1e4, 1e3]), jnp.asarray([100.0, 100.0])))
    assert out[0, 0, 0] == pytest.approx(1.0)
    assert out[1, 0, 0] == pytest.approx(0.1, rel=1e-6)                 # log-linear in p


# ------------------------------------------------------------- continuum

def test_cia_scaling():
    c = CIATable(pair=("N2", "N2"), T=np.array([100.0, 300.0]), alpha=np.full((2, 2), 1e-46))
    p = jnp.asarray(1e5)
    t1 = c.tau(1.0, 1.0, p, jnp.asarray(1e4), jnp.asarray(250.0), 297.0, 9.81)
    t2 = c.tau(1.0, 1.0, 2 * p, jnp.asarray(1e4), jnp.asarray(250.0), 297.0, 9.81)
    np.testing.assert_allclose(np.asarray(t2), 2 * np.asarray(t1), rtol=1e-12)   # ~ p dp


def test_rayleigh_optical_depth_of_earth_air():
    """Earth air: Rayleigh optical depth ~0.1 at 550 nm for a 1-bar column."""
    edges = np.array([1e7 / 560, 1e7 / 540])
    sig = rayleigh_cross_section(edges, {"N2": 0.78, "O2": 0.21, "Ar": 0.01})[0]
    n_col = 1.013e5 / 9.81 / (28.97e-3 / 6.022e23)
    assert n_col * sig == pytest.approx(0.098, rel=0.1)


# ----------------------------------------------------------- shortwave solver

def test_delta_eddington_limits():
    R_dif, T_dif, R_dir, T_dd_dif, T_dd = delta_eddington_layer(
        jnp.asarray(0.0), jnp.asarray(0.5), jnp.asarray(0.0), jnp.asarray(0.6))
    assert float(T_dif) == pytest.approx(1.0) and float(T_dd) == pytest.approx(1.0)
    assert float(R_dif) == pytest.approx(0.0, abs=1e-12)


def test_shortwave_pure_absorber_is_beer_lambert():
    tau = jnp.full((8,), 0.1)
    mu0 = 0.5
    d_dir, d_dif, up = shortwave_fluxes(tau, jnp.zeros(8), jnp.zeros(8), jnp.asarray(mu0),
                                        jnp.asarray(0.0), jnp.asarray(1000.0 * mu0))
    assert float(d_dir[-1]) == pytest.approx(500.0 * np.exp(-0.8 / mu0), rel=1e-9)
    assert float(jnp.max(jnp.abs(d_dif))) < 1e-9
    assert float(jnp.max(jnp.abs(up))) < 1e-9


@pytest.mark.parametrize("albedo", [0.0, 0.3, 1.0])
def test_shortwave_conservative_scattering_conserves_energy(albedo):
    """No absorption in the atmosphere: TOA reflected + surface absorbed = incident."""
    tau = jnp.asarray([0.2, 0.5, 1.0, 2.0, 0.3])
    om = jnp.full(5, 1.0)
    d_dir, d_dif, up = shortwave_fluxes(tau, om, jnp.zeros(5), jnp.asarray(0.7),
                                        jnp.asarray(albedo), jnp.asarray(700.0))
    net = d_dir + d_dif - up
    # omega is capped at 1 - 1e-9 to avoid the conservative singularity: ~1e-5 W/m2 leak
    np.testing.assert_allclose(np.asarray(net), float(net[-1]), rtol=1e-6, atol=1e-4)
    assert float(net[-1]) == pytest.approx((1 - albedo) * float(d_dir[-1] + d_dif[-1]), rel=1e-6)
    assert 0.0 <= float(up[0]) <= 700.0


# ------------------------------------------------ whole scheme vs gray (R0)

def test_band_scheme_reduces_to_gray_scheme():
    """One band over the whole spectrum, constant k, diffusivity 1: identical to the gray
    scheme with optical depth proportional to sigma (pressure_exponent = 1)."""
    k, ps, grav, cp = 2e-4, 1e5, 9.81, 1004.0
    band = gray_band_radiation(k, 28.97e-3, {"N2": 1.0}, edges=np.array([1e-2, 50000.0]),
                               diffusivity=1.0, thermal_cutoff=1e9)
    gray = GrayRadiation(tau_surface=k * ps / grav, pressure_exponent=1.0)
    sig = 0.5 * (np.concatenate([[0.0], SH[:-1]]) + SH)
    T = jnp.asarray(200.0 + 90.0 * sig)[:, None, None] * jnp.ones((1, 2, 3))
    Ts = jnp.full((2, 3), 295.0)
    psg = jnp.full((2, 3), ps)
    zero = jnp.zeros((2, 3))
    r = band.compute(SH, DS, T, Ts, psg, cp, grav, zero, zero, zero)
    dT_g, lw_down_g, olr_g = gray.heating(SH, DS, T, Ts, psg, cp, grav)
    np.testing.assert_allclose(np.asarray(r["olr"]), np.asarray(olr_g), rtol=2e-3)
    np.testing.assert_allclose(np.asarray(r["lw_down_surface"]), np.asarray(lw_down_g), rtol=2e-3)
    np.testing.assert_allclose(np.asarray(r["dT"]), np.asarray(dT_g), rtol=5e-3, atol=1e-9)


def test_band_scheme_runs_in_mars_model():
    """Swap the gray scheme of the Mars test planet for a gray band scheme with Rayleigh
    scattering and run 5 sols: finite, CO2 budget closed."""
    dc, phys, s = mars_setup(Config(nlat=32, nlev=10), T_init=170.0)
    band = gray_band_radiation(2e-3, 43.45e-3, {"CO2": 0.95, "N2": 0.03, "Ar": 0.02},
                               rayleigh=True, diffusivity=1.66, ng=2)
    phys = type(phys)(orbit=phys.orbit, radiation=band, condensable=phys.condensable,
                      ground_albedo=phys.ground_albedo,
                      surface_heat_capacity=phys.surface_heat_capacity)
    grav = dc.params.gravity
    total0 = float(s.current.mean_ps) / grav
    s = startup(dc, s, phys)
    s = jax.jit(lambda x: run(dc, x, 96 * 5, phys))(s)
    g = to_grid(dc, s.current)
    assert np.all(np.isfinite(np.asarray(g.T)))
    assert 120.0 < float(jnp.min(s.surface.Ts)) and float(jnp.max(s.surface.Ts)) < 320.0
    ice = float(dc.global_mean(s.surface.ice))
    assert float(dc.global_mean(g.ps)) / grav + ice == pytest.approx(total0, rel=1e-3)


def test_radiation_in_latitude_blocks_gives_the_same_numbers():
    """compute_in_blocks: the grid in blocks of rows, for the memory of fine grids."""
    band = gray_band_radiation(2e-3, 43.45e-3, {"CO2": 0.95, "N2": 0.03, "Ar": 0.02}, rayleigh=True)
    nlev, nlat, nlon = 6, 16, 8
    rng = np.random.default_rng(0)
    sigmah = jnp.asarray(np.linspace(0, 1, nlev + 1)[1:])
    dsigma = jnp.full(nlev, 1.0 / nlev)
    T = jnp.asarray(180.0 + 60.0 * rng.random((nlev, nlat, nlon)))
    Ts = jnp.asarray(200.0 + 60.0 * rng.random((nlat, nlon)))
    ps = jnp.asarray(600.0 + 200.0 * rng.random((nlat, nlon)))
    mu0 = jnp.asarray(rng.random((nlat, nlon)) - 0.3)
    albedo = jnp.asarray(0.1 + 0.4 * rng.random((nlat, nlon)))
    args = (sigmah, dsigma, T, Ts, ps, 800.0, 3.7, mu0, 500.0, albedo)
    whole = band.compute(*args)
    for rows in (4, 8):
        blocks = band.compute_in_blocks(rows, *args)
        assert set(blocks) == set(whole)
        for k in whole:
            assert blocks[k].shape == whole[k].shape
            np.testing.assert_allclose(np.asarray(blocks[k]), np.asarray(whole[k]), rtol=1e-12, atol=1e-12)
