"""Held-Suarez benchmark for the ExoGCM dry dynamical core.

Spins up from rest, then averages zonal-mean u and T once per model day. Writes an
.npz with the climatology and a PNG figure, and prints timing and headline numbers.

Usage (WSL):  python tools/held_suarez_run.py --precision 32 --spinup 200 --average 300
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--precision", type=int, default=32, choices=(32, 64))
p.add_argument("--nlat", type=int, default=32)
p.add_argument("--nlev", type=int, default=10)
p.add_argument("--spinup", type=int, default=200, help="days")
p.add_argument("--average", type=int, default=300, help="days")
p.add_argument("--out", default="hs_out")
p.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
args = p.parse_args()

import jax  # noqa: E402

jax.config.update("jax_platform_name", args.device)
if args.precision == 64:
    jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from exogcm import Config, Params  # noqa: E402
from exogcm.dycore import Dycore, DycoreSettings, run, startup, to_grid  # noqa: E402
from exogcm.physics.held_suarez import HeldSuarez  # noqa: E402

cfg = Config(nlat=args.nlat, nlev=args.nlev, precision=args.precision)
settings = DycoreSettings(timestep=2700.0 if args.nlat <= 32 else 1800.0)
dc = Dycore.build(cfg, Params(), settings)
hs = HeldSuarez()
steps_per_day = round(86400.0 / settings.timestep)

state = dc.rest_state(jax.random.PRNGKey(0), noise_kelvin=0.5)
state = startup(dc, state, hs)
advance_day = jax.jit(lambda s: run(dc, s, steps_per_day, hs))


def zonal(s):
    g = to_grid(dc, s.current)
    return g.u.mean(-1), g.T.mean(-1), jnp.max(jnp.abs(g.u))


zonal = jax.jit(zonal)

t0 = time.time()
state = advance_day(state)
jax.block_until_ready(state)
t_compile = time.time() - t0
print(f"[HS] T{cfg.truncation} L{cfg.nlev} fp{cfg.precision} on {jax.devices()[0]}; "
      f"first day incl. compile {t_compile:.1f} s", flush=True)

t0 = time.time()
for d in range(1, args.spinup):
    state = advance_day(state)
    if d % 50 == 0:
        print(f"[HS] spin-up day {d}: max|u| = {float(zonal(state)[2]):.1f} m/s", flush=True)
jax.block_until_ready(state)
t_spin = time.time() - t0

u_acc = T_acc = None
t0 = time.time()
for d in range(args.average):
    state = advance_day(state)
    u, T, _ = zonal(state)
    u_acc = u if u_acc is None else u_acc + u
    T_acc = T if T_acc is None else T_acc + T
jax.block_until_ready(state)
t_avg = time.time() - t0
days = args.spinup - 1 + args.average
sec_per_day = (t_spin + t_avg) / days
u_m = np.asarray(u_acc) / args.average
T_m = np.asarray(T_acc) / args.average
lat = dc.tr.lat_deg
sigma = dc.vgrid.sigma

print(f"[HS] {sec_per_day * 1000:.1f} ms per model day "
      f"= {sec_per_day * 365 / 60:.2f} min per model year", flush=True)
jmax = np.unravel_index(np.argmax(u_m), u_m.shape)
print(f"[HS] max zonal-mean u = {u_m.max():.1f} m/s at sigma={sigma[jmax[0]]:.2f}, "
      f"lat={lat[jmax[1]]:.1f}", flush=True)
print(f"[HS] min zonal-mean u = {u_m.min():.1f} m/s; surface-level u at equator = "
      f"{u_m[-1, len(lat) // 2]:.1f} m/s", flush=True)
print(f"[HS] zonal-mean T range {T_m.min():.1f} .. {T_m.max():.1f} K", flush=True)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
tag = f"T{cfg.truncation}L{cfg.nlev}_fp{cfg.precision}_{args.device}"
np.savez(out / f"hs_{tag}.npz", u=u_m, T=T_m, lat=lat, sigma=sigma,
         sec_per_day=sec_per_day, days=days)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    cs = ax[0].contourf(lat, sigma, u_m, levels=np.arange(-20, 41, 4), cmap="RdBu_r",
                        extend="both")
    ax[0].contour(lat, sigma, u_m, levels=[0], colors="k", linewidths=0.8)
    fig.colorbar(cs, ax=ax[0], label="m/s")
    ax[0].set_title(f"Zonal-mean zonal wind ({args.average}-day mean)")
    cs = ax[1].contourf(lat, sigma, T_m, levels=np.arange(180, 321, 10), cmap="viridis")
    fig.colorbar(cs, ax=ax[1], label="K")
    ax[1].set_title("Zonal-mean temperature")
    for a in ax:
        a.invert_yaxis()
        a.set_xlabel("latitude")
        a.set_ylabel("sigma")
    fig.suptitle(f"ExoGCM Held-Suarez test, {tag}")
    fig.savefig(out / f"hs_{tag}.png", dpi=110)
    print(f"[HS] figure: {out / f'hs_{tag}.png'}", flush=True)
except ImportError:
    print("[HS] matplotlib not installed, no figure", flush=True)
