"""Model speed with gray vs band radiation (Mars preset, T21 L10, one sol)."""
import time

import jax

jax.config.update("jax_enable_x64", True)
from exogcm.dycore import run, startup, to_grid  # noqa: E402
from exogcm.planets.builder import build, merge, preset  # noqa: E402

for rad in ("gray", "band"):
    notes = []
    dc, phys, s, *_ = build(merge(preset("Mars (CO2 freeze-out)"), {"atmosphere": {"radiation": rad}}),
                            notes=notes)
    n = round(dc.params.sidereal_day / dc.settings.timestep)
    s = jax.jit(lambda x: startup(dc, x, phys))(s)
    f = jax.jit(lambda x: run(dc, x, n, phys))
    jax.block_until_ready(f(s))
    t0 = time.time()
    s2 = jax.block_until_ready(f(s))
    dt = time.time() - t0
    g = to_grid(dc, s2.current)
    print(f"{rad}: {n} steps in {dt:.2f} s ({dt / n * 1e3:.1f} ms/step), "
          f"T {float(g.T.min()):.1f}-{float(g.T.max()):.1f} K", notes if rad == "band" else "")
