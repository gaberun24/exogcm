"""Seasonal CO2 cycle of the Mars-like test planet (M4 acceptance run).

Records once per sol: global-mean surface pressure, CO2 ice mass north and south of the
equator, and the global CO2 budget. Writes an .npz and a PNG.

Usage (WSL):  tools/py.sh tools/mars_run.py --years 2 --precision 64
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--years", type=float, default=2.0)
p.add_argument("--precision", type=int, default=64, choices=(32, 64))
p.add_argument("--steps-per-sol", type=int, default=96)
p.add_argument("--out", default="runs/mars")
args = p.parse_args()

import jax  # noqa: E402

if args.precision == 64:
    jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from exogcm import Config  # noqa: E402
from exogcm.dycore import run, startup, to_grid  # noqa: E402
from exogcm.planets.mars import YEAR, mars_setup  # noqa: E402

cfg = Config(nlat=32, nlev=10, precision=args.precision)
dc, phys, s = mars_setup(cfg, steps_per_sol=args.steps_per_sol, T_init=170.0)
grav = dc.params.gravity
total0 = float(s.current.mean_ps) / grav
s = startup(dc, s, phys)
advance = jax.jit(lambda x: run(dc, x, args.steps_per_sol, phys))
north = jnp.asarray(dc.tr.mu > 0, dc.config.real_dtype)[:, None] * jnp.ones((1, cfg.nlon))


@jax.jit
def diag(s):
    g = to_grid(dc, s.current)
    ice = s.surface.ice
    return (dc.global_mean(g.ps), 2 * dc.global_mean(ice * north),
            2 * dc.global_mean(ice * (1 - north)), dc.global_mean(ice),
            jnp.max(jnp.abs(g.u)), jnp.min(s.surface.Ts), jnp.max(s.surface.Ts))


solar_day = dc.settings.timestep * args.steps_per_sol
nsol = int(args.years * YEAR / solar_day)
rows = []
t0 = time.time()
for k in range(nsol):
    s = advance(s)
    d = [float(x) for x in diag(s)]
    rows.append(d)
    if k % 100 == 0:
        budget = d[0] / grav + d[3]
        print(f"[MARS] sol {k:5d}: mean ps {d[0]:6.1f} Pa, ice N {d[1]:7.1f} S {d[2]:7.1f} kg/m2, "
              f"budget err {budget / total0 - 1:+.2e}, |u|max {d[4]:5.1f}, "
              f"Ts {d[5]:5.1f}..{d[6]:5.1f}", flush=True)
    if not np.isfinite(d[0]):
        print("[MARS] NaN, stopping", flush=True)
        break
wall = time.time() - t0
rows = np.array(rows)
sols = np.arange(1, len(rows) + 1)
ls = np.degrees(np.asarray(phys.orbit.position(jnp.asarray(sols * solar_day))[0])) % 360
print(f"[MARS] {len(rows)} sols in {wall:.0f} s ({wall / len(rows) * 1000:.0f} ms per sol)", flush=True)
yr2 = rows[len(rows) // 2:] if args.years >= 2 else rows
print(f"[MARS] last year: mean ps {yr2[:, 0].min():.0f}..{yr2[:, 0].max():.0f} Pa "
      f"(amplitude {100 * (yr2[:, 0].max() - yr2[:, 0].min()) / yr2[:, 0].mean():.0f} %)", flush=True)
budget_err = (rows[:, 0] / grav + rows[:, 3]) / total0 - 1
print(f"[MARS] max |budget error| {np.abs(budget_err).max():.2e}", flush=True)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
np.savez(out / "mars_cycle.npz", sols=sols, ls=ls, mean_ps=rows[:, 0], ice_n=rows[:, 1],
         ice_s=rows[:, 2], ice=rows[:, 3], umax=rows[:, 4], budget_err=budget_err)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
ax[0].plot(sols, rows[:, 0], "k")
ax[0].set_ylabel("global-mean ps [Pa]")
ax[0].set_title("ExoGCM Mars-like test: seasonal CO2 freeze-out (gray radiation, T21 L10)")
ax[1].plot(sols, rows[:, 1], label="northern hemisphere")
ax[1].plot(sols, rows[:, 2], label="southern hemisphere")
ax[1].set_ylabel("CO2 ice, hemispheric mean [kg/m2]")
ax[1].set_xlabel("sol")
ax[1].legend()
for a in ax:
    for k in range(len(sols)):
        pass
sec = ax[1].secondary_xaxis("top", functions=(lambda x: x, lambda x: x))
sec.set_xticks(sols[::100])
sec.set_xticklabels([f"Ls {v:.0f}" for v in ls[::100]], fontsize=7)
fig.savefig(out / "mars_cycle.png", dpi=110)
print(f"[MARS] figure: {out / 'mars_cycle.png'}", flush=True)
