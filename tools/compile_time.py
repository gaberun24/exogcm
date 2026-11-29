"""Where the start-up time of a run goes: model build, XLA compilation of the start-up steps
and of the run loop (timed apart from the stepping), and the stepping itself.

    python tools/compile_time.py                       # Mars with band radiation
    python tools/compile_time.py "<preset name>" [N]   # any preset, N steps (default 48)

XLA_FLAGS from the environment apply (GPU tuning experiments).
"""
import os
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
from exogcm.dycore import run, startup  # noqa: E402
from exogcm.planets.builder import build, merge, preset  # noqa: E402

if len(sys.argv) > 1:
    cfg = preset(sys.argv[1])
else:
    cfg = merge(preset("Mars (CO2 freeze-out)"), {"atmosphere": {"radiation": "band"}})
n = int(sys.argv[2]) if len(sys.argv) > 2 else 48
if os.environ.get("XLA_FLAGS"):
    print("XLA_FLAGS", os.environ["XLA_FLAGS"], flush=True)
t0 = time.time()
dc, phys, s, *_ = build(cfg)
t1 = time.time()
print(f"build {t1 - t0:.1f} s", flush=True)
f = jax.jit(lambda x: startup(dc, x, phys)).lower(s).compile()
t2 = time.time()
s = jax.block_until_ready(f(s))
t3 = time.time()
print(f"start-up: compile {t2 - t1:.1f} s, run {t3 - t2:.2f} s", flush=True)
g = jax.jit(lambda x: run(dc, x, n, phys)).lower(s).compile()
t4 = time.time()
s = jax.block_until_ready(g(s))
t5 = time.time()
s = jax.block_until_ready(g(s))
t6 = time.time()
print(f"run loop: compile {t4 - t3:.1f} s, {n} steps {t5 - t4:.2f} s, again {t6 - t5:.2f} s "
      f"({1e3 * (t6 - t5) / n:.1f} ms/step)", flush=True)
