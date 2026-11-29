"""Tests with the downloaded HITRAN CIA files (skipped if data/cia is absent)."""
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from exogcm.radiation.bands import DEFAULT_EDGES
from exogcm.radiation.hitran_cia import band_average, load_cia_directory, read_cia

DATA = Path(__file__).resolve().parents[1] / "data" / "cia"
pytestmark = pytest.mark.skipif(not (DATA / "CO2-CO2_2024.cia").exists(),
                                reason="HITRAN CIA files not downloaded")


def test_read_co2_co2():
    sets = read_cia(DATA / "CO2-CO2_2024.cia")
    assert len(sets) > 30
    s0 = sets[0]
    assert s0.pair == "CO2-CO2" and s0.T == 200.0 and s0.nu.size == 750
    assert np.all(s0.alpha >= 0)


def test_band_average_matches_direct_integral():
    """For one set alone, the band mean equals the trapezoid mean of the data."""
    s = read_cia(DATA / "CO2-CO2_2024.cia")[0]                # 1-750 cm-1 at 200 K
    edges = np.array([100.0, 250.0, 400.0])
    tab = band_average([s], edges, [200.0])
    for b in range(2):
        m = (s.nu >= edges[b]) & (s.nu <= edges[b + 1])
        direct = np.trapezoid(s.alpha[m], s.nu[m]) / (edges[b + 1] - edges[b])
        assert tab.alpha[0, b] == pytest.approx(direct, rel=0.02)


def test_all_files_load_on_model_bands():
    tables = load_cia_directory(DATA, DEFAULT_EDGES)
    pairs = {t.pair for t in tables}
    assert ("CO2", "CO2") in pairs and ("N2", "N2") in pairs
    for t in tables:
        assert t.alpha.shape == (96, DEFAULT_EDGES.size - 1)
        assert np.all(np.isfinite(t.alpha)) and np.all(t.alpha >= 0)


def test_co2_cia_optical_depth_magnitudes():
    """CO2-CO2 CIA in the far-IR window: negligible for a Mars column, significant for a
    dense CO2 atmosphere (it scales with the square of the column pressure)."""
    tab = [t for t in load_cia_directory(DATA, DEFAULT_EDGES) if t.pair == ("CO2", "CO2")][0]
    R = 188.9

    def column_tau(ps, T, g):
        n = 20
        ph = np.linspace(0, ps, n + 1)
        p = jnp.asarray(0.5 * (ph[1:] + ph[:-1]))
        dp = jnp.asarray(np.diff(ph))
        return np.asarray(tab.tau(1.0, 1.0, p, dp, jnp.full(n, T), R, g)).sum(0)

    mars = column_tau(610.0, 210.0, 3.71)
    dense = column_tau(2.0e5, 250.0, 3.71)
    assert mars.max() < 0.01
    assert dense.max() > 1.0
    # tau ~ ps^2 at fixed T-dependence: ratio close to (2e5/610)^2 for the same T
    same_T = column_tau(2.0e5, 210.0, 3.71)
    b = int(np.argmax(mars))
    assert same_T[b] / mars[b] == pytest.approx((2.0e5 / 610.0) ** 2, rel=1e-6)
