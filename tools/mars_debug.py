"""Step the Mars-like test planet sol by sol and print diagnostics until something breaks."""
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from exogcm import Config  # noqa: E402
from exogcm.dycore import run, startup, to_grid  # noqa: E402
from exogcm.planets.mars import mars_setup  # noqa: E402

sols = int(sys.argv[1]) if len(sys.argv) > 1 else 10
spd = int(sys.argv[2]) if len(sys.argv) > 2 else 96
dc, phys, s = mars_setup(Config(nlat=32, nlev=10), steps_per_sol=spd, T_init=170.0)
s = startup(dc, s, phys)
adv = jax.jit(lambda x: run(dc, x, spd // 8, phys))
for k in range(sols * 8):
    s = adv(s)
    g = to_grid(dc, s.current)
    ok = bool(np.all(np.isfinite(np.asarray(g.T))))
    if k % 8 == 0 or not ok:
        print(f"sol {k / 8:6.3f}: T {float(jnp.min(g.T)):7.1f}..{float(jnp.max(g.T)):7.1f} "
              f"Ts {float(jnp.min(s.surface.Ts)):6.1f}..{float(jnp.max(s.surface.Ts)):6.1f} "
              f"ps {float(jnp.min(g.ps)):6.1f}..{float(jnp.max(g.ps)):6.1f} "
              f"mean_ps {float(s.current.mean_ps):6.1f} "
              f"ice {float(dc.global_mean(s.surface.ice)):7.3f} "
              f"|u|max {float(jnp.max(jnp.abs(g.u))):6.1f}", flush=True)
    if not ok:
        Tl = np.asarray(g.T)
        bad = np.argwhere(~np.isfinite(Tl))
        print("first bad (lev, lat, lon):", bad[:5], flush=True)
        break
