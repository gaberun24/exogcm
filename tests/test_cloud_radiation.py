"""M5 step 4b: radiatively active clouds and water vapour (cloud_optics, solvers, schemes)."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm.dycore import run, startup
from exogcm.physics.clouds import cloud_water, level_heights
from exogcm.physics.gray_radiation import SIGMA_SB, GrayRadiation
from exogcm.planets.builder import build, merge, preset, validate
from exogcm.radiation.bands import DEFAULT_EDGES
from exogcm.radiation.cloud_optics import CloudOptics
from exogcm.radiation.ktable import KTable, KTableQ, mix_random_overlap, mix_with_vapour
from exogcm.radiation.scheme import gray_band_radiation
from exogcm.radiation.solver import longwave_fluxes, shortwave_fluxes

R, G = 287.04, 9.80665
SH = np.array([0.1, 0.3, 0.5, 0.7, 0.85, 1.0])               # lower half levels
DS = np.diff(np.concatenate([[0.0], SH]))
SIG = SH - 0.5 * DS


# ------------------------------------------------------------------ optics

def test_slingo_optics_for_bands():
    o = CloudOptics.for_edges(DEFAULT_EDGES, r_eff_um=10.0)
    lam = 1e4 / (0.5 * (DEFAULT_EDGES[1:] + DEFAULT_EDGES[:-1]))
    vis = np.argmin(np.abs(lam - 0.5))
    assert o.ext[vis] == pytest.approx((2.817e-2 + 1.305 / 10) * 1e3)        # m2/kg
    assert o.ssa[vis] > 0.9999 and o.asym[vis] == pytest.approx(0.829 + 0.02482)
    ir = lam >= 4.0
    np.testing.assert_allclose(o.ext[ir], 100.0)
    assert np.all(o.ssa[ir] == 0.0) and np.all(o.lw_abs[ir] == 100.0)
    near = (lam > 2.38) & (lam < 4.0)                                  # absorbing near-IR
    np.testing.assert_allclose(o.lw_abs[near], o.ext[near] * (1 - o.ssa[near]))
    assert np.all(1 - o.ssa[near] > 0.2)
    # smaller drops: more droplets per gram, larger optical depth
    assert CloudOptics.for_edges(DEFAULT_EDGES, 6.0).ext[vis] > o.ext[vis]
    with pytest.raises(ValueError):
        CloudOptics.for_edges(DEFAULT_EDGES, 30.0)


def test_gray_optics_bands_cover_the_star():
    o = CloudOptics.gray(5772.0)
    assert o.nb == 5 and o.stellar_fractions.sum() == pytest.approx(1.0, abs=2e-3)
    cool = CloudOptics.gray(3000.0)
    assert cool.stellar_fractions[0] > o.stellar_fractions[0]           # more flux beyond 4 um


# ------------------------------------------------------------- cloud water

def test_cloud_water_ccm3_profile():
    T = jnp.asarray(288.0 - 60.0 * (1.0 - SIG))[:, None, None] * jnp.ones((1, 1, 2))
    ps = jnp.full((1, 2), 1.0e5)
    q = jnp.asarray(1e-2 * SIG**3)[:, None, None] * jnp.ones((1, 1, 2))
    cloud = jnp.ones(T.shape).at[:, 0, 1].set(0.0)
    ql = np.asarray(cloud_water(T, q, ps, SIG, SH, R, G, cloud))
    z = np.asarray(level_heights(T, SIG, SH, R, G))[:, 0, 0]
    assert np.all(np.diff(z) < 0) and z[-1] > 0                     # heights, top first
    pw = float((q[:, 0, 0] * jnp.asarray(DS)).sum() * 1e5 / G)
    h_l = 700.0 * np.log1p(pw)
    rho = SIG * 1e5 / (R * np.asarray(T)[:, 0, 0])
    np.testing.assert_allclose(ql[:, 0, 0], np.maximum(0.21e-3 * np.exp(-z / h_l) / rho, 1e-9),
                               rtol=1e-10)
    assert np.all(ql[:, 0, 1] == 0.0)                                # no cloud: no water
    assert 5e-5 < ql[-1, 0, 0] < 5e-4                                # ~0.2 g/kg near the ground


# --------------------------------------------------------------- longwave

def test_opaque_overcast_layer_emits_as_a_black_body():
    """Transparent gas, one overcast layer with a thick cloud: the OLR is sigma T^4 of the
    cloud layer and the surface sees it from below."""
    T = jnp.asarray([200.0, 220.0, 240.0, 260.0, 275.0, 285.0])[:, None, None]
    Ts = jnp.full((1, 1), 290.0)
    ps = jnp.full((1, 1), 1e5)
    cover = jnp.zeros(T.shape).at[2].set(1.0)
    path = jnp.zeros(T.shape).at[2].set(0.5)                         # 500 g/m2
    clouds = (CloudOptics.gray(), cover, path)
    up, dn = GrayRadiation(tau_surface=0.0).longwave(SH, T, Ts, ps, clouds=clouds)
    assert float(up[0, 0, 0]) == pytest.approx(SIGMA_SB * 240.0**4, rel=1e-12)
    assert float(dn[-1, 0, 0]) == pytest.approx(SIGMA_SB * 240.0**4, rel=1e-12)
    half = (CloudOptics.gray(), 0.5 * cover, path)                   # half cover: the mean
    up2, _ = GrayRadiation(tau_surface=0.0).longwave(SH, T, Ts, ps, clouds=half)
    assert float(up2[0, 0, 0]) == pytest.approx(0.5 * SIGMA_SB * (240.0**4 + 290.0**4), rel=1e-12)


def test_cloud_transmissivity_in_the_solver():
    dtau = jnp.full((4,), 0.1)
    B = jnp.full((4,), 300.0)
    up0, dn0 = longwave_fluxes(dtau, B, jnp.asarray(400.0))
    up1, dn1 = longwave_fluxes(dtau, B, jnp.asarray(400.0), cloud_tr=jnp.ones(4))
    np.testing.assert_allclose(np.asarray(up0), np.asarray(up1))
    np.testing.assert_allclose(np.asarray(dn0), np.asarray(dn1))


def test_vapour_absorption_lowers_olr():
    T = jnp.asarray([200.0, 220.0, 240.0, 260.0, 275.0, 285.0])[:, None, None]
    Ts, ps = jnp.full((1, 1), 290.0), jnp.full((1, 1), 1e5)
    q = jnp.asarray([1e-6, 1e-5, 1e-4, 1e-3, 5e-3, 1e-2])[:, None, None]
    dry = GrayRadiation(tau_surface=0.5, vapour_absorption=0.1)
    olr_dry = float(dry.longwave(SH, T, Ts, ps)[0][0, 0, 0])
    olr_wet = float(dry.longwave(SH, T, Ts, ps, q=q, gravity=G)[0][0, 0, 0])
    olr_off = float(GrayRadiation(tau_surface=0.5).longwave(SH, T, Ts, ps, q=q, gravity=G)[0][0, 0, 0])
    assert olr_wet < olr_dry and olr_off == pytest.approx(olr_dry)


# -------------------------------------------------------------- shortwave

@pytest.mark.parametrize("albedo", [0.0, 0.07, 0.6])
def test_cloud_shortwave_energy_and_reflection(albedo):
    o = CloudOptics.gray()
    shape = (6, 1, 1)
    cover = jnp.zeros(shape).at[4].set(1.0)
    path = jnp.zeros(shape).at[4].set(0.1)                          # 100 g/m2 low cloud
    mu0, flux = jnp.full((1, 1), 0.5), jnp.full((1, 1), 1361.0)
    alb = jnp.full((1, 1), albedo)
    dn, up = GrayRadiation.cloud_shortwave((o, cover, path), mu0, flux, alb)
    inc = 1361.0 * 0.5
    assert float(dn[0, 0, 0]) == pytest.approx(inc, rel=1e-6)
    cloud_albedo = float(up[0, 0, 0]) / inc
    assert max(0.45, albedo) < cloud_albedo < 0.85                   # a thick stratus deck
    net = np.asarray(dn - up)[:, 0, 0]
    absorbed = net[:-1] - net[1:]                                    # per layer
    assert np.all(absorbed > -1e-6)
    assert 0.0 < absorbed.sum() < 0.12 * inc                         # near-IR absorption
    np.testing.assert_allclose(absorbed[:4], 0.0, atol=1e-6)         # clear layers above
    clear = GrayRadiation.cloud_shortwave((o, 0.0 * cover, path), mu0, flux, alb)
    assert float(clear[1][0, 0, 0]) == pytest.approx(albedo * inc, rel=1e-9, abs=1e-9)


def test_partial_cover_lies_between_clear_and_overcast():
    o = CloudOptics.gray()
    shape = (6, 1, 1)
    path = jnp.zeros(shape).at[3].set(0.05)
    mu0, flux, alb = jnp.full((1, 1), 0.7), jnp.full((1, 1), 1000.0), jnp.full((1, 1), 0.1)
    ups = [float(GrayRadiation.cloud_shortwave((o, jnp.zeros(shape).at[3].set(c), path),
                                               mu0, flux, alb)[1][0, 0, 0])
           for c in (0.0, 0.3, 0.7, 1.0)]
    assert ups == sorted(ups) and ups[0] < ups[-1]


def test_solver_without_cloud_part_is_unchanged():
    tau = jnp.asarray([0.2, 0.5, 1.0])
    om = jnp.asarray([0.9, 0.5, 0.99])
    g = jnp.asarray([0.0, 0.3, 0.6])
    a = shortwave_fluxes(tau, om, g, jnp.asarray(0.6), jnp.asarray(0.2), jnp.asarray(500.0))
    b = shortwave_fluxes(tau, om, g, jnp.asarray(0.6), jnp.asarray(0.2), jnp.asarray(500.0),
                         cloud=(jnp.zeros(3), jnp.ones(3) * 10, 0.999, 0.85))
    for x, y in zip(a, b):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-12, atol=1e-12)


# ------------------------------------------------------------- band scheme

def test_band_scheme_with_overcast_reflects_and_traps():
    # the default bands: one wide stellar band would smear Rayleigh's lambda^-4 over it
    band = gray_band_radiation(5e-5, 28.97e-3, {"N2": 1.0}, edges=DEFAULT_EDGES,
                               rayleigh=True, ng=2)
    o = CloudOptics.for_edges(band.bands.edges)
    T = jnp.asarray(200.0 + 90.0 * SIG)[:, None, None] * jnp.ones((1, 1, 2))
    Ts, ps = jnp.full((1, 2), 292.0), jnp.full((1, 2), 1e5)
    mu0, flux, alb = jnp.full((1, 2), 0.6), jnp.full((1, 2), 1361.0), jnp.full((1, 2), 0.07)
    cover = jnp.zeros(T.shape).at[3, 0, 1].set(1.0)                  # column 1 overcast
    path = jnp.zeros(T.shape).at[3].set(0.08)
    r = band.compute(SH, DS, T, Ts, ps, 1004.0, G, mu0, flux, alb, clouds=(o, cover, path))
    r0 = band.compute(SH, DS, T, Ts, ps, 1004.0, G, mu0, flux, alb)
    np.testing.assert_allclose(np.asarray(r["olr"])[0, 0], np.asarray(r0["olr"])[0, 0], rtol=1e-12)
    assert float(r["sw_up_toa"][0, 1]) > float(r0["sw_up_toa"][0, 1]) + 300.0
    assert float(r["olr"][0, 1]) < float(r0["olr"][0, 1]) - 20.0
    assert float(r["sw_abs_surface"][0, 1]) < 0.6 * float(r0["sw_abs_surface"][0, 1])


# ---------------------------------------------------------- water vapour

def test_vapour_table_interpolates_between_dry_and_moist():
    gw = np.array([0.5, 0.5])
    bg = KTable.gray(1e-3, nb=2, gw=gw, name="CO2")
    h2o = KTable(p=bg.p, T=bg.T, k=np.stack([np.full((2, 2, 2), 0.1), np.full((2, 2, 2), 5.0)], -1),
                 gw=gw, name="H2O")
    tab = mix_with_vapour([bg], [0.01], h2o)
    assert isinstance(tab, KTableQ) and tab.k.shape == (2, 2, tab.q.size, 2, 2)
    # exact at a grid value: the random-overlap mixture at that q
    i = 8
    want = mix_random_overlap([bg, h2o], [0.01 * (1 - tab.q[i]), tab.q[i]]).k
    np.testing.assert_allclose(tab.k[:, :, i], want, rtol=1e-12)
    p, T = jnp.full((3,), 1e4), jnp.full((3,), 250.0)
    k = np.asarray(tab.interp(p, T, jnp.asarray([0.0, tab.q[i], 2 * tab.q[i]])))
    np.testing.assert_allclose(k[1], want[0, 0], rtol=1e-10)
    mean = (k * gw).sum(-1)
    assert np.all(mean[1] > mean[0]) and np.all(mean[2] > mean[1])   # more vapour, more k
    # q below the grid: the mixture at the smallest grid value (1e-7, negligible vapour)
    np.testing.assert_allclose(k[0], tab.k[0, 0, 0], rtol=1e-10)
    assert tab.q[0] == pytest.approx(1e-7)


def test_band_scheme_uses_model_humidity():
    band = gray_band_radiation(2e-4, 28.97e-3, {"N2": 1.0}, ng=2)
    nb = band.bands.nb
    h2o = KTable.gray(0.05, nb=nb, gw=band.bands.gw, name="H2O")
    tab = mix_with_vapour([band.ktable], [1.0], h2o)
    moist = dataclasses.replace(band, ktable_vapour=tab)
    T = jnp.asarray(200.0 + 90.0 * SIG)[:, None, None]
    Ts, ps = jnp.full((1, 1), 292.0), jnp.full((1, 1), 1e5)
    z = jnp.zeros((1, 1))
    q = jnp.asarray(1e-2 * SIG**3)[:, None, None]
    olr = [float(moist.compute(SH, DS, T, Ts, ps, 1004.0, G, z, z, z, q=f * q)["olr"][0, 0])
           for f in (0.0, 0.5, 1.0)]
    assert olr[0] > olr[1] > olr[2]
    dry = float(band.compute(SH, DS, T, Ts, ps, 1004.0, G, z, z, z)["olr"][0, 0])
    assert olr[0] == pytest.approx(dry, rel=1e-3)


# ---------------------------------------------------------------- model

def test_aquaplanet_clouds_are_radiatively_active():
    from exogcm.io.output import OutputWriter
    cfg = merge(preset("Earth-like aquaplanet (water cycle)"), {"run": {"duration_days": 4.0}})
    assert validate(cfg) == []
    dc, phys, s, *_ = build(cfg)
    assert phys.cloud_optics is not None and phys.cloud_optics.nb == 5
    s = jax.jit(lambda x: startup(dc, x, phys))(s)
    s = jax.jit(lambda x: run(dc, x, 48 * 4, phys))(s)
    import tempfile
    d = OutputWriter(tempfile.mkdtemp(), dc, False, phys).diagnose(s, float(s.step) * dc.settings.timestep)
    assert np.all(np.isfinite(d["T"]))
    assert float(d["cre_sw"]) < -2.0 and float(d["cre_lw"]) > 0.2
    assert 1.0 < float(d["lwp"]) < 300.0
    off = merge(cfg, {"atmosphere": {"cloud_radiation": False}})
    assert build(off)[1].cloud_optics is None
    bad = merge(cfg, {"atmosphere": {"cloud_drop_radius_um": 2.0}})
    assert any("cloud_drop_radius_um" in e for e in validate(bad))


def test_ice_cloud_optics_and_mixing():
    """Ice crystals (30 um): geometric-optics extinction, Ebert-Curry longwave absorption,
    and the liquid/ice mixture of a layer."""
    import jax.numpy as jnp
    import numpy as np
    from exogcm.radiation.cloud_optics import CloudOptics, GRAY_EDGES
    o = CloudOptics.for_edges(GRAY_EDGES, 10.0, ice_r_eff_um=30.0)
    sw = slice(1, None)                                         # the stellar bands
    np.testing.assert_allclose(o.ice_ext[sw], 3.0 / (2 * 917.0 * 30e-6), rtol=1e-12)
    assert o.ice_lw_abs[0] == pytest.approx((0.005 + 1 / 30.0) * 1e3)
    assert np.all(o.ice_ext[sw] < o.ext[sw])                      # bigger particles: thinner
    W = jnp.full((2, 3), 0.05)
    t0, s0, g0, l0 = o.layer(W, jnp.zeros((2, 3)))
    np.testing.assert_allclose(np.asarray(t0[0, 0]), 0.05 * o.ext, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(s0[0, 0]), o.ssa, rtol=1e-12)
    t1, s1, g1, l1 = o.layer(W, jnp.ones((2, 3)))
    np.testing.assert_allclose(np.asarray(t1[0, 0]), 0.05 * o.ice_ext, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(g1[0, 0, sw]), 0.77)
    th, sh_, gh, lh = o.layer(W, jnp.full((2, 3), 0.5))
    np.testing.assert_allclose(np.asarray(th[0, 0]), 0.5 * (np.asarray(t0[0, 0]) + np.asarray(t1[0, 0])),
                               rtol=1e-12)
    scat = 0.5 * (np.asarray(t0[0, 0]) * o.ssa + np.asarray(t1[0, 0]) * o.ice_ssa)
    np.testing.assert_allclose(np.asarray(sh_[0, 0]) * np.asarray(th[0, 0]), scat, rtol=1e-10)
    assert float(lh[0, 0, 0]) == pytest.approx(0.05 * 0.5 * (o.lw_abs[0] + o.ice_lw_abs[0]))
    # liquid only when switched off
    liq = CloudOptics.for_edges(GRAY_EDGES, 10.0, ice_r_eff_um=None)
    t2, *_ = liq.layer(W, jnp.ones((2, 3)))
    np.testing.assert_allclose(np.asarray(t2), np.asarray(t0), rtol=1e-12)
