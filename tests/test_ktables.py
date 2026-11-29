"""M6: reading/regridding high-resolution k-tables and assembling the band scheme."""
from pathlib import Path

import jax
import numpy as np
import pytest

from exogcm.radiation import exomol
from exogcm.radiation.bands import DEFAULT_EDGES, BandSet
from exogcm.radiation.setup import band_radiation_for
from exogcm.species import Mixture

CIA_DIR = Path(__file__).resolve().parents[1] / "data" / "cia"


def synthetic_file(nw=400, ng=16, nu0=500.0, nu1=4500.0, seed=0):
    """A dict laid out like an HDF5 k-table, but with axes (T, p, g, w), descending
    wavenumbers and p in bar, to exercise the format detection."""
    rng = np.random.default_rng(seed)
    p_bar = np.geomspace(1e-5, 100.0, 7)
    T = np.array([100.0, 200.0, 400.0, 800.0])
    edges = np.linspace(nu1, nu0, nw + 1)                 # descending
    g, gw = np.polynomial.legendre.leggauss(ng)
    k = rng.lognormal(-45.0, 2.0, size=(T.size, p_bar.size, ng, nw))   # cm2/molecule
    k = np.sort(k, axis=2)
    return {"kcoeff": k, "p": p_bar, "t": T, "bin_edges": edges, "samples": 0.5 * (g + 1),
            "weights": 0.5 * gw, "mol_mass": np.array([44.01])}


def test_parse_detects_axes_and_units():
    m = synthetic_file()
    t = exomol.parse(m, "CO2")
    assert t.k.shape == (7, 4, 400, 16)
    assert np.all(np.diff(t.edges) > 0) and np.all(np.diff(t.p) > 0)
    assert t.p[0] == pytest.approx(1.0) and t.p[-1] == pytest.approx(1e7)
    to_si = 1e-4 * exomol.AVOGADRO / 44.01e-3
    # value at (p index 2, T index 1, last fine bin of the descending file = first here, g 3)
    assert t.k[2, 1, 0, 3] == pytest.approx(m["kcoeff"][1, 2, 3, -1] * to_si)


def test_regrid_preserves_band_mean_and_coverage():
    t = exomol.parse(synthetic_file(), "CO2")
    bands = BandSet.build(DEFAULT_EDGES, ng=8, t_max=400.0)
    kt = exomol.regrid(t, bands)
    assert kt.k.shape == (7, 4, bands.nb, 8)
    width_f = np.diff(t.edges)
    for b in range(bands.nb):
        lo, hi = bands.edges[b], bands.edges[b + 1]
        ov = np.clip(np.minimum(t.edges[1:], hi) - np.maximum(t.edges[:-1], lo), 0, None)
        expect = (t.k[3, 2] * t.gw).sum(-1) @ ov / (hi - lo)       # band mean of k
        got = (kt.k[3, 2, b] * kt.gw).sum()
        assert got == pytest.approx(expect, rel=1e-9, abs=1e-300)
        assert np.all(np.diff(kt.k[3, 2, b]) >= -1e-12 * kt.k[3, 2, b].max())   # sorted
        if ov.sum() == 0:
            assert np.all(kt.k[:, :, b] == 0)
    assert width_f.min() > 0


def test_regrid_onto_new_pT_grid_interpolates_log_k():
    m = synthetic_file(nw=10, ng=4)
    m["kcoeff"] = np.ones_like(m["kcoeff"]) * np.exp(np.arange(4.0))[:, None, None, None] * 1e-22
    t = exomol.parse(m, "X")
    bands = BandSet.build(np.array([500.0, 4500.0]), ng=4, t_max=400.0)
    kt = exomol.regrid(t, bands, p_grid=[1e3], T_grid=[150.0, 50.0, 2000.0])
    k = kt.k[0, :, 0, 0] / (1e-22 * 1e-4 * exomol.AVOGADRO / 44.01e-3)
    np.testing.assert_allclose(k, [np.exp(0.5), 1.0, np.exp(3.0)], rtol=1e-9)


def test_band_radiation_for_mars_uses_cia_and_reports_missing_lines():
    if not CIA_DIR.is_dir():
        pytest.skip("HITRAN CIA data not downloaded")
    mix = Mixture({"CO2": 0.95, "N2": 0.03, "Ar": 0.02})
    rad, notes = band_radiation_for(mix, cia_dir=CIA_DIR, ktable_dir=None, ng=4)
    pairs = {c.pair for c in rad.cia}
    assert ("CO2", "CO2") in pairs and ("CO2", "Ar") in pairs and ("N2", "N2") in pairs
    assert ("O2", "O2") not in pairs
    assert rad.ktable is None
    assert any("no line data for CO2" in n for n in notes)


def test_band_radiation_for_mixes_found_ktables(tmp_path):
    (tmp_path / "12C-16O2__Test__R1000.ktable.petitRADTRANS.h5").write_bytes(b"")
    (tmp_path / "1H2-16O__Test__R1000.ktable.petitRADTRANS.h5").write_bytes(b"")
    files = {"12C-16O2": synthetic_file(seed=1), "1H2-16O": synthetic_file(seed=2)}
    files["1H2-16O"]["mol_mass"] = np.array([18.015])

    def reader(path):
        return exomol.parse(files[Path(path).name.split("__")[0]], Path(path).name)

    mix = Mixture({"N2": 0.98, "CO2": 0.01, "H2O": 0.01})
    rad, notes = band_radiation_for(mix, cia_dir=None, ktable_dir=tmp_path, ng=4, reader=reader)
    assert rad.ktable is not None and rad.ktable.k.shape[2:] == (rad.bands.nb, 4)
    assert sum(n.startswith("lines") for n in notes) == 2
    # mixture band mean = sum of mass-fraction weighted band means (random overlap is exact
    # for the mean)
    q = mix.mass_fractions
    singles = [exomol.regrid(reader(f), rad.bands, rad.ktable.p, rad.ktable.T)
               for f in sorted(tmp_path.glob("*.h5"))]
    gw = rad.ktable.gw
    want = q["CO2"] * (singles[0].k * gw).sum(-1) + q["H2O"] * (singles[1].k * gw).sum(-1)
    np.testing.assert_allclose((rad.ktable.k * gw).sum(-1), want, rtol=1e-8, atol=1e-300)


def test_builder_band_radiation_runs_mars():
    if not CIA_DIR.is_dir():
        pytest.skip("HITRAN CIA data not downloaded")
    from exogcm.dycore import run, startup, to_grid
    from exogcm.planets.builder import build, merge, preset

    cfg = merge(preset("Mars (CO2 freeze-out)"), {"atmosphere": {"radiation": "band"}})
    notes = []
    dc, phys, s, *_ = build(cfg, notes=notes)
    assert getattr(phys.radiation, "band", False)
    assert any(n.startswith("CIA CO2-CO2") for n in notes)
    s = jax.jit(lambda x: startup(dc, x, phys))(s)
    s = jax.jit(lambda x: run(dc, x, 48, phys))(s)
    g = to_grid(dc, s.current)
    assert np.all(np.isfinite(np.asarray(g.T)))
    assert 120 < float(np.asarray(g.T).min()) and float(np.asarray(g.T).max()) < 320


KT_DIR = Path(__file__).resolve().parents[1] / "data" / "ktables"


def test_real_exomol_co2_doubling_forcing():
    """With the downloaded ExoMolOP CO2 table, a dry Earth-like column gives the known CO2
    doubling forcing (line-by-line: ~4-5 W/m2 dry) and CO2 greenhouse effect (~30 W/m2)."""
    if not any(KT_DIR.glob("12C-16O2__*.h5")) or not CIA_DIR.is_dir():
        pytest.skip("ExoMolOP CO2 k-table not downloaded")
    import jax.numpy as jnp
    nlev = 40
    sh = np.linspace(0, 1, nlev + 1)[1:] ** 2.0
    ds = np.diff(np.concatenate([[0.0], sh]))
    sig = 0.5 * (np.concatenate([[0.0], sh[:-1]]) + sh)
    T = jnp.asarray(np.maximum(288.0 * sig ** (287.0 * 0.0065 / 9.80665), 217.0))[:, None, None]
    one = lambda v: jnp.full((1, 1), v)  # noqa: E731
    olr = {}
    for x in (0.0, 280e-6, 560e-6):
        comp = {"N2": 0.79 - x, "O2": 0.21} | ({"CO2": x} if x else {})
        rad, _ = band_radiation_for(Mixture(comp), cia_dir=CIA_DIR, ktable_dir=KT_DIR)
        r = rad.compute(sh, ds, T, one(288.0), one(1e5), 1004.0, 9.80665, one(0.5), one(680.0),
                        one(0.15))
        olr[x] = float(np.asarray(r["olr"]).squeeze())
    assert 3.5 < olr[280e-6] - olr[560e-6] < 5.5
    assert 20.0 < olr[0.0] - olr[280e-6] < 45.0


def test_real_exomol_water_vapour_greenhouse():
    """With the ExoMolOP H2O table as the model's variable water vapour (M5 step 4b), an
    Earth-like moist column (Manabe-Wetherald humidity, 288 K, lines only, no continuum)
    loses tens of W/m2 of clear-sky OLR to water vapour, and more with more vapour."""
    if not any(KT_DIR.glob("1H2-16O__*.h5")) or not any(KT_DIR.glob("12C-16O2__*.h5")) \
            or not CIA_DIR.is_dir():
        pytest.skip("ExoMolOP H2O/CO2 k-tables not downloaded")
    import jax.numpy as jnp

    from exogcm.physics.moisture import Water
    nlev = 40
    sh = np.linspace(0, 1, nlev + 1)[1:] ** 2.0
    ds = np.diff(np.concatenate([[0.0], sh]))
    sig = 0.5 * (np.concatenate([[0.0], sh[:-1]]) + sh)
    T = jnp.asarray(np.maximum(288.0 * sig ** (287.0 * 0.0065 / 9.80665), 217.0))[:, None, None]
    one = lambda v: jnp.full((1, 1), v)  # noqa: E731
    rh = jnp.asarray(np.clip(0.77 * (sig - 0.02) / 0.98, 0.0, 1.0))[:, None, None]
    q = rh * Water.q_sat(T, jnp.asarray(sig)[:, None, None] * 1e5, 287.04)
    rad, notes = band_radiation_for(Mixture({"N2": 0.78, "O2": 0.21, "Ar": 0.0097,
                                             "CO2": 0.0003}),
                                    cia_dir=CIA_DIR, ktable_dir=KT_DIR, water_vapour=True)
    assert rad.ktable_vapour is not None
    assert any(n.startswith("lines H2O (water vapour from the model") for n in notes)
    olr = [float(np.asarray(rad.compute(sh, ds, T, one(288.0), one(1e5), 1004.0, 9.80665,
                                        one(0.5), one(680.0), one(0.15), q=f * q)["olr"]).squeeze())
           for f in (0.0, 1.0, 2.0)]
    assert 40.0 < olr[0] - olr[1] < 110.0
    assert 3.0 < olr[1] - olr[2] < 25.0           # doubling the vapour: a few W/m2 to ~20
    assert 230.0 < olr[1] < 300.0
