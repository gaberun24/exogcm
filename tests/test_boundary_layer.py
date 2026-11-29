"""Boundary layer (physics/boundary_layer.py): surface exchange and vertical diffusion."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogcm import Config, Params
from exogcm.dycore import Dycore
from exogcm.physics.boundary_layer import KARMAN, BoundaryLayer

jax.config.update("jax_enable_x64", True)

R, G, KAP = 287.0, 9.81, 0.286


def surface(bl, u, Ts, T_low, sigma=0.983, ps=1.0e5, ice=None):
    one = jnp.ones((1, 1))
    cm, ch, Tsa = bl.surface(u * one, 0.0 * one, T_low * one, sigma, KAP, R, G, Ts * one,
                             ps * one, ice)
    return float(cm[0, 0]), float(ch[0, 0]), float(Tsa[0, 0])


def test_neutral_land_coefficient_is_the_log_law():
    bl = BoundaryLayer(land=np.ones((1, 1), bool), land_roughness=0.1)
    T_low = 280.0
    Tsa = T_low * 0.983 ** (-KAP)
    cm, ch, Tsa2 = surface(bl, 8.0, Tsa, T_low)                # Ri = 0
    assert Tsa2 == pytest.approx(Tsa)
    z = -R * 0.5 * (T_low + Tsa) * np.log(0.983) / G
    rho = 1.0e5 / (R * Tsa)
    expect = rho * 8.0 * (KARMAN / np.log(z / 0.1 + 1.0)) ** 2
    assert cm == pytest.approx(expect, rel=1e-12) and ch == pytest.approx(expect, rel=1e-12)


def test_stability_and_roughness():
    land = BoundaryLayer(land=np.ones((1, 1), bool), land_roughness=0.1)
    T_low = 280.0
    Tsa = T_low * 0.983 ** (-KAP)
    neutral, _, _ = surface(land, 5.0, Tsa, T_low)
    stable, stable_h, _ = surface(land, 5.0, Tsa - 8.0, T_low)        # cold ground
    unstable, unstable_h, _ = surface(land, 5.0, Tsa + 8.0, T_low)    # warm ground
    assert stable < neutral < unstable and stable_h < unstable_h
    rough = BoundaryLayer(land=np.ones((1, 1), bool), land_roughness=2.0)
    assert surface(rough, 5.0, Tsa, T_low)[0] > 2 * neutral
    sea = BoundaryLayer(land=np.zeros((1, 1), bool))
    c_sea = surface(sea, 5.0, Tsa, T_low)[0]
    assert c_sea < 0.5 * neutral                                # Charnock: smooth sea
    c_ice = surface(sea, 5.0, Tsa, T_low, ice=jnp.ones((1, 1), bool))[0]
    assert c_sea < c_ice < neutral
    # Charnock: a stronger wind roughens the sea (drag coefficient grows with the wind)
    rho = 1.0e5 / (R * Tsa)
    assert surface(sea, 15.0, Tsa, T_low)[0] / (rho * 15.0) > c_sea / (rho * 5.0)


def column(nlev=10):
    dc = Dycore.build(Config(nlat=32, nlev=nlev), Params())
    return dc.vgrid


def test_vertical_diffusion_conserves_and_mixes():
    vg = column()
    n = len(vg.sigma)
    sig = np.asarray(vg.sigma)[:, None, None]
    ds = np.asarray(vg.dsigma)[:, None, None]
    shape = (n, 1, 1)
    # a sheared wind and an unstable lowest part (warm ground air)
    u = jnp.asarray(np.linspace(20.0, 2.0, n).reshape(shape))
    v = jnp.zeros(shape)
    theta = np.full(shape, 290.0)
    theta[-3:] = [[[291.0]], [[293.0]], [[296.0]]]
    T = jnp.asarray(theta * sig**KAP)
    q = jnp.asarray(np.linspace(1e-5, 1e-2, n).reshape(shape))
    bl = BoundaryLayer()
    u2, v2, T2, q2 = bl.diffuse(u, v, T, q, vg.sigma, vg.sigmah, vg.dsigma, KAP, R, G, 3600.0)
    for a, b in ((u, u2), (T, T2), (q, q2)):
        assert float(jnp.sum(ds * b)) == pytest.approx(float(jnp.sum(ds * a)), rel=1e-12)
    # the lowest level feels the faster wind above, the warm bottom air mixes up
    assert float(u2[-1, 0, 0]) > float(u[-1, 0, 0])
    th2 = np.asarray(T2) / sig**KAP
    assert th2[-1, 0, 0] < 296.0 and th2[-3, 0, 0] > 291.0
    # an unstable layer mixes far more than a stable one
    T_stable = jnp.asarray((290.0 + 30.0 * (1.0 - sig)) * sig**KAP)
    _, _, T3, _ = bl.diffuse(u, v, T_stable, None, vg.sigma, vg.sigmah, vg.dsigma, KAP, R, G,
                             3600.0)
    change_unstable = float(jnp.abs(T2 - T).max())
    change_stable = float(jnp.abs(T3 - T_stable).max())
    assert change_stable < 0.2 * change_unstable
    # a uniform state stays
    T_u = jnp.asarray(290.0 * sig**KAP * np.ones(shape))
    u_u = jnp.full(shape, 5.0)
    u4, _, T4, _ = bl.diffuse(u_u, v, T_u, None, vg.sigma, vg.sigmah, vg.dsigma, KAP, R, G,
                              3600.0)
    np.testing.assert_allclose(np.asarray(u4), 5.0, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(T4), np.asarray(T_u), rtol=1e-12)


def test_earth_preset_lowest_level_wind_is_coupled():
    """With the boundary layer the lowest level carries the trade winds of the level above
    (without it the surface drag alone stops it): checked after 10 days from rest."""
    from pathlib import Path
    if not (Path(__file__).resolve().parents[1] / "data" / "maps" / "plasim" / "T21"
            / "N032_surf_0129.sra").exists():
        pytest.skip("PlaSim T21 surface files not downloaded (tools/fetch_maps.sh)")
    from exogcm.dycore import run, startup, to_grid
    from exogcm.planets.builder import build, merge, preset
    ratios = {}
    for bl in ("plasim", "bulk"):
        cfg = merge(preset("Earth with continents (PlaSim T21 map, water cycle)"),
                    {"atmosphere": {"boundary_layer": bl}})
        dc, phys, s, *_ = build(cfg)
        assert (phys.boundary_layer is None) == (bl == "bulk")
        s = jax.jit(lambda x: run(dc, x, 48 * 10, phys))(jax.jit(lambda x: startup(dc, x, phys))(s))
        g = to_grid(dc, s.current)
        assert np.all(np.isfinite(np.asarray(g.T)))
        speed = np.sqrt(np.asarray(g.u) ** 2 + np.asarray(g.v) ** 2)
        lat = np.degrees(np.arcsin(np.asarray(dc.tr.mu)))
        band = np.abs(lat) < 30
        ratios[bl] = speed[-1][band].mean() / speed[-2][band].mean()
    assert ratios["plasim"] > 0.7 and ratios["plasim"] > ratios["bulk"] + 0.15
