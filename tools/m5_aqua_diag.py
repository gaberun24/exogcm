"""M5 diagnostics: aquaplanet water vapour, rain, temperature and humidity profiles over time.

    python tools/m5_aqua_diag.py [days] [nokuo]
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from exogcm.dycore import run, startup, to_grid  # noqa: E402
from exogcm.physics.moisture import Water  # noqa: E402
from exogcm.planets.builder import build, merge, preset  # noqa: E402

days = int(sys.argv[1]) if len(sys.argv) > 1 else 20
kuo = not (len(sys.argv) > 2 and sys.argv[2] == "nokuo")      # nokuo: without moist convection
cfg = merge(preset("Earth-like aquaplanet (water cycle)"),
            {"run": {"duration_days": days}, "atmosphere": {"moist_convection": kuo}})
print("moist convection:", kuo)
dc, phys, s, *_ = build(cfg)
s = jax.jit(lambda x: startup(dc, x, phys))(s)
adv = jax.jit(lambda x: run(dc, x, 48 * 2, phys))
gm = lambda a: float(dc.global_mean(jnp.asarray(a)))  # noqa: E731
sig = np.asarray(dc.vgrid.sigma)
prev = (0.0, 0.0)
for d in range(0, days + 1, 2):
    g = to_grid(dc, s.current)
    pc, pl = gm(s.surface.precip_conv), gm(s.surface.precip_ls)       # kg/m2 since start
    rate = ((pc - prev[0]) / 2, (pl - prev[1]) / 2) if d else (0.0, 0.0)
    prev = (pc, pl)
    p_lay = sig[:, None, None] * np.asarray(g.ps)[None]
    q, T = np.asarray(g.q), np.asarray(g.T)
    rh = q / np.asarray(Water.q_sat(g.T, p_lay, dc.params.gas_constant))
    dp = np.asarray(dc.vgrid.dsigma)[:, None, None] * np.asarray(g.ps)[None]
    pw = gm((q * dp).sum(0) / dc.params.gravity)
    e = phys.energy_budget(dc, g, s.surface, float(s.step) * dc.settings.timestep)
    print(f"day {d:3d}: pwat {pw:6.1f} kg/m2, Ts {gm(s.surface.Ts):6.1f} K, LH {gm(e['sfc_lh']):6.1f} W/m2 "
          f"(evap {gm(e['sfc_lh']) / 2.501e6 * 86400:.2f} mm/d), rain conv {rate[0]:.2f} + ls {rate[1]:.2f} mm/d, "
          f"SH {gm(e['sfc_sh']):5.1f}, toa_net {gm(e['toa_net']):6.1f}, "
          f"cloud {gm(1 - np.prod(1 - np.asarray(s.surface.cloud), axis=0)):.2f}")
    if d in (0, days):
        print("     T  :", " ".join(f"{gm(T[k]):6.1f}" for k in range(len(sig))))
        print("     RH :", " ".join(f"{gm(rh[k]):6.2f}" for k in range(len(sig))))
        print("     q  :", " ".join(f"{gm(q[k]) * 1e3:6.2f}" for k in range(len(sig))), "g/kg")
        print("     cc :", " ".join(f"{gm(s.surface.cloud[k]):6.2f}" for k in range(len(sig))))
    if d < days:
        s = adv(s)
