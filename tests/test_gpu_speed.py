"""GPU speed guard: the time of a model step inside the compiled run loop.

On the GPU, XLA's fusion can turn a harmless-looking graph into one pathological kernel:
on 2026-11-28 the Earth at T42 took 15 s per step and a tidally locked ocean planet with
band radiation 12 s (normal: 10 and 25 ms; docs/developer-notes.md). Nothing was wrong with the numbers, so no other test
noticed. These tests fail if a step of the main set-ups is slower than a generous limit
(about 20 times the normal). They run only on a GPU (skipped on the CPU).
"""
import time
from pathlib import Path

import jax
import pytest

jax.config.update("jax_enable_x64", True)

DATA = Path(__file__).resolve().parents[1] / "data"
EARTH = "Earth with continents (PlaSim T21 map, water cycle)"
LOCKED = "TRAPPIST-1e, THAI Hab 1 (ocean planet, N2 + 400 ppm CO2; needs the spectral data)"
LIMIT_MS = 500.0                 # normal on an RTX 4070: 7 (T21), 11 (T42), about 20 (band radiation)
COMPILE_LIMIT_S = 240.0          # normal: 7-17 s for the run loop


def step_time_ms(cfg, n=8):
    """(run-loop compile time [s], time per step [ms]) of n steps in one lax.scan."""
    from exogcm.dycore import run, startup
    from exogcm.planets.builder import build
    dc, phys, s, *_ = build(cfg)
    s = jax.jit(lambda x: startup(dc, x, phys))(s)
    t = time.time()
    f = jax.jit(lambda x: run(dc, x, n, phys)).lower(s).compile()
    compile_s = time.time() - t
    s = jax.block_until_ready(f(s))                       # warm-up
    t = time.time()
    jax.block_until_ready(f(s))
    return compile_s, 1e3 * (time.time() - t) / n


def need_gpu():
    if jax.default_backend() != "gpu":
        pytest.skip("GPU speed guard: no GPU here")


@pytest.mark.parametrize("trunc", [21, 42])
def test_earth_step_is_fast_on_the_gpu(trunc):
    need_gpu()
    nlat = {21: 32, 42: 64}[trunc]
    if not (DATA / "maps" / "plasim" / f"T{trunc}" / f"N{nlat:03d}_surf_0129.sra").exists():
        pytest.skip(f"PlaSim T{trunc} surface files not downloaded (tools/fetch_maps.sh)")
    from exogcm.planets.builder import merge, preset
    cfg = merge(preset(EARTH), {"run": {"truncation": trunc},
                                "surface": {"map": {"source": f"plasim:T{trunc}"}}})
    compile_s, ms = step_time_ms(cfg)
    assert compile_s < COMPILE_LIMIT_S, f"run loop compiled in {compile_s:.0f} s"
    assert ms < LIMIT_MS, f"{ms:.0f} ms per step at T{trunc}"


def test_locked_ocean_planet_with_band_radiation_is_fast_on_the_gpu():
    need_gpu()
    if not any((DATA / "ktables").glob("1H2-16O__*.h5")) or not (DATA / "cia").is_dir():
        pytest.skip("k-tables or CIA data not there (python -m exogcm.fetch)")
    from exogcm.planets.builder import preset
    compile_s, ms = step_time_ms(preset(LOCKED))
    assert compile_s < COMPILE_LIMIT_S, f"run loop compiled in {compile_s:.0f} s"
    assert ms < LIMIT_MS, f"{ms:.0f} ms per step"
