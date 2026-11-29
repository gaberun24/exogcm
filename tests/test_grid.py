"""Unit tests for the Gaussian grid, Legendre tables and spectral transforms (M1)."""
import math

import jax
import numpy as np
import pytest
from scipy.special import lpmv

from exogcm import Config
from exogcm.grid import SpectralTransform, gaussian_latitudes, legendre_tables, spectral_indices

CONFIGS = [Config(nlat=32), Config(nlat=64)]   # T21, T42

# Coefficient of 2*mu at (m=0, n=1): 2 / sqrt(3/2). PlaSim hard-codes this as
# EZ = 1.63299310207 (plasimmod.f90:118), which is off in the 8th significant digit
# (relative error 3.7e-8). Bit-level comparisons with Fortran must account for that.
EZ_EXACT = 2.0 / math.sqrt(1.5)
EZ_PLASIM = 1.63299310207


# ------------------------------------------------------------------ Gaussian grid

@pytest.mark.parametrize("nlat", [32, 64, 128])
def test_gauss_weights_and_order(nlat):
    mu, w = gaussian_latitudes(nlat)
    assert np.all(np.diff(mu) < 0), "PlaSim order is north to south"
    assert math.isclose(w.sum(), 2.0, rel_tol=1e-14)
    np.testing.assert_allclose(mu, -mu[::-1], atol=1e-15)      # symmetric
    # exact for polynomials up to degree 2*nlat - 1
    for k in range(0, 2 * nlat, 7):
        exact = 0.0 if k % 2 else 2.0 / (k + 1)
        assert math.isclose(np.sum(w * mu**k), exact, abs_tol=1e-13)


# ------------------------------------------------------------- Legendre tables

def test_legendre_matches_scipy():
    T = 21
    mu, _ = gaussian_latitudes(32)
    P, _ = legendre_tables(mu, T)
    ms, ns = spectral_indices(T)
    for k, (m, n) in enumerate(zip(ms, ns)):
        # scipy's lpmv includes the Condon-Shortley phase, like PlaSim
        norm = math.sqrt((2 * n + 1) / 2 * math.factorial(n - m) / math.factorial(n + m))
        np.testing.assert_allclose(P[:, k], norm * lpmv(m, n, mu), rtol=1e-10, atol=1e-12)


def test_legendre_plasim_values():
    """Spot values from PlaSim's legini: P_0^0 = sqrt(1/2), P_1^0 = sqrt(3/2) mu."""
    mu, _ = gaussian_latitudes(32)
    P, _ = legendre_tables(mu, 21)
    np.testing.assert_allclose(P[:, 0], math.sqrt(0.5))
    np.testing.assert_allclose(P[:, 1], math.sqrt(1.5) * mu)


def test_legendre_orthonormal():
    mu, w = gaussian_latitudes(32)
    P, _ = legendre_tables(mu, 21)
    ms, _ = spectral_indices(21)
    for m in range(22):
        Pm = P[:, ms == m]
        np.testing.assert_allclose(Pm.T @ (w[:, None] * Pm), np.eye(Pm.shape[1]), atol=1e-12)


def test_legendre_derivative():
    """H = (1 - mu^2) dP/dmu, checked by central differences."""
    T, h = 21, 1e-6
    mu = np.linspace(-0.95, 0.95, 41)
    _, H = legendre_tables(mu, T)
    Pp, _ = legendre_tables(mu + h, T)
    Pm, _ = legendre_tables(mu - h, T)
    fd = (1 - mu[:, None] ** 2) * (Pp - Pm) / (2 * h)
    np.testing.assert_allclose(H, fd, rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------- transforms

def random_spec(config, key, shape=()):
    k1, k2 = jax.random.split(key)
    s = (jax.random.normal(k1, shape + (config.ncoef,))
         + 1j * jax.random.normal(k2, shape + (config.ncoef,)))
    _, ns = spectral_indices(config.truncation)
    ms, _ = spectral_indices(config.truncation)
    return np.where(ms == 0, s.real, s) * 1.0


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: f"T{c.truncation}")
def test_roundtrip_spec_grid_spec(config):
    tr = SpectralTransform.build(config)
    s = random_spec(config, jax.random.PRNGKey(0), (3,))
    back = tr.grid_to_spec(tr.spec_to_grid(s))
    np.testing.assert_allclose(back, s, atol=1e-11)


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: f"T{c.truncation}")
def test_known_fields(config):
    tr = SpectralTransform.build(config)
    lon = tr.lon[None, :]
    mu = np.asarray(tr.mu)[:, None]
    ms, ns = spectral_indices(config.truncation)

    # constant 1 -> only (0,0) with value sqrt(2)
    s = np.asarray(tr.grid_to_spec(np.ones((config.nlat, config.nlon))))
    expected = np.zeros(config.ncoef, complex)
    expected[0] = math.sqrt(2.0)
    np.testing.assert_allclose(s, expected, atol=1e-13)

    # planetary vorticity 2 mu -> coefficient (0,1) = 2/sqrt(3/2)
    s = np.asarray(tr.grid_to_spec(2.0 * mu * np.ones((1, config.nlon))))
    assert math.isclose(s[1].real, EZ_EXACT, rel_tol=1e-13)
    assert math.isclose(s[1].real, EZ_PLASIM, rel_tol=1e-7)

    # a single harmonic: cos(3 lambda) * P_5^3 -> coefficient 1/2 at (3,5)
    k = int(np.where((ms == 3) & (ns == 5))[0][0])
    f = np.asarray(tr.P)[:, k][:, None] * np.cos(3 * lon)
    s = np.asarray(tr.grid_to_spec(f))
    expected = np.zeros(config.ncoef, complex)
    expected[k] = 0.5
    np.testing.assert_allclose(s, expected, atol=1e-12)


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: f"T{c.truncation}")
def test_derivatives(config):
    tr = SpectralTransform.build(config)
    lon = tr.lon[None, :]
    mu = np.asarray(tr.mu)[:, None]
    # f = mu^2 + mu * sqrt(1-mu^2) cos(lambda)  (band-limited)
    c = np.sqrt(1 - mu**2)
    f = mu**2 + mu * c * np.cos(lon)
    s = tr.grid_to_spec(f)
    dlon = np.asarray(tr.spec_to_grid_dlon(s))
    np.testing.assert_allclose(dlon, -mu * c * np.sin(lon), atol=1e-12)
    # (1-mu^2) df/dmu ; d/dmu [mu sqrt(1-mu^2)] = (1 - 2 mu^2)/sqrt(1-mu^2)
    dmu = np.asarray(tr.spec_to_grid_dmu(s))
    exact = (1 - mu**2) * 2 * mu + c * (1 - 2 * mu**2) * np.cos(lon)
    np.testing.assert_allclose(dmu, exact, atol=1e-12)


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: f"T{c.truncation}")
def test_laplacian(config):
    tr = SpectralTransform.build(config)
    s = random_spec(config, jax.random.PRNGKey(1))
    s = np.where(np.asarray(tr.n) == 0, 0.0, s)
    np.testing.assert_allclose(tr.inverse_laplacian(tr.laplacian(s)), s, atol=1e-12)


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: f"T{c.truncation}")
def test_vortdiv_uv_roundtrip(config):
    tr = SpectralTransform.build(config)
    key1, key2 = jax.random.split(jax.random.PRNGKey(2))
    n0 = np.asarray(tr.n) == 0
    vort = np.where(n0, 0.0, random_spec(config, key1, (2,)))
    div = np.where(n0, 0.0, random_spec(config, key2, (2,)))
    U, V = tr.vortdiv_to_uv(vort, div)
    v2, d2 = tr.uv_to_vortdiv(U, V)
    np.testing.assert_allclose(v2, vort, atol=1e-10)
    np.testing.assert_allclose(d2, div, atol=1e-10)


def test_solid_body_rotation():
    """vort = 2 mu (coefficient EZ at (0,1)) is solid-body rotation: U = 1 - mu^2, V = 0."""
    config = CONFIGS[0]
    tr = SpectralTransform.build(config)
    vort = np.zeros(config.ncoef, complex)
    vort[1] = EZ_EXACT
    U, V = tr.vortdiv_to_uv(vort, np.zeros_like(vort))
    mu = np.asarray(tr.mu)[:, None]
    np.testing.assert_allclose(U, (1 - mu**2) * np.ones((1, config.nlon)), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(V, 0.0, atol=1e-12)


# ---------------------------------------------------------------- jit / GPU

def test_jit_and_vmap():
    config = CONFIGS[0]
    tr = SpectralTransform.build(config)
    s = random_spec(config, jax.random.PRNGKey(3), (5, config.nlev))
    f = jax.jit(jax.vmap(lambda x: tr.grid_to_spec(tr.spec_to_grid(x))))
    np.testing.assert_allclose(f(s), s, atol=1e-11)


@pytest.mark.gpu
def test_runs_on_gpu():
    gpus = [d for d in jax.devices() if d.platform == "gpu"]
    if not gpus:
        pytest.skip("no CUDA device")
    config = CONFIGS[1]
    with jax.default_device(gpus[0]):
        tr = SpectralTransform.build(config)
        s = jax.device_put(random_spec(config, jax.random.PRNGKey(4), (config.nlev,)), gpus[0])
        out = jax.jit(lambda x: tr.grid_to_spec(tr.spec_to_grid(x)))(s)
        assert list(out.devices())[0].platform == "gpu"
        np.testing.assert_allclose(np.asarray(out), np.asarray(s), atol=1e-11)
