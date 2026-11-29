"""Periodic model output and a progress log.

:func:`simulate` advances the model in jitted chunks, and after every ``output_every``
model seconds (e.g. 3 model hours) it

* writes a snapshot ``snapshots/snap_XXXXXX.npz`` with grid fields
  (u, v, T, ps, and the surface state if there is one), plus coordinates and time;
* appends one line to ``progress.log`` (flushed immediately): model time, wall time,
  speed and a few global means, so a long run can be followed while it runs
  (e.g. ``tail -f progress.log``).

If the physics has an ``energy_budget`` method (PlanetPhysics), the global-mean energy
budget is logged too [W m-2]: ``toa_in`` (stellar), ``toa_out`` (reflected), ``olr``,
``toa_net`` (into the planet), and at the surface ``sfc_sw``, ``sfc_lw_dn``, ``sfc_lw_up``,
``sfc_sh``, ``sfc_net``; the snapshots get the maps ``olr``, ``toa_net`` and ``sfc_net``.

The snapshot format is plain NumPy so that the GUI (M8) and any script can read it
without extra dependencies. A netCDF/zarr writer can be added later behind the same
interface.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from exogcm.dycore.core import Dycore, run, startup, to_grid  # noqa: F401
from exogcm.state import State

# ------------------------------------------------------------ compilation, timed and reported

COMPILE_STAGES = {"startup": "the start-up steps", "run": "the run loop"}
_CACHE_HITS = [0]            # persistent compilation-cache hits so far (jax.monitoring)


def _on_jax_event(event, **_):
    if event == "/jax/compilation_cache/cache_hits":
        _CACHE_HITS[0] += 1


jax.monitoring.register_event_listener(_on_jax_event)


class _Compiled:
    """A function jitted and compiled ahead of time on its first call, so that the XLA
    compilation is timed on its own, apart from the stepping: ``on_start(stage)`` before,
    ``on_done(stage, seconds, from_cache)`` after it. A later call with other argument
    types (shapes, dtypes, weak types) compiles again for those."""

    def __init__(self, fn, stage, on_start, on_done):
        self.jit = jax.jit(fn)
        self.stage, self.on_start, self.on_done = stage, on_start, on_done
        self.exe = None

    def __call__(self, x):
        if self.exe is not None:
            try:
                return self.exe(x)
            except TypeError:                      # other argument types: compile again
                pass
        self.on_start(self.stage)
        t0, hits = time.time(), _CACHE_HITS[0]
        self.exe = self.jit.lower(x).compile()
        self.on_done(self.stage, time.time() - t0, _CACHE_HITS[0] > hits)
        return self.exe(x)


@dataclass
class OutputWriter:
    directory: Path
    dc: Dycore
    write_snapshots: bool = True
    physics: object = None
    _log: object = field(default=None, init=False, repr=False)
    _count: int = field(default=0, init=False)
    _t_wall0: float = field(default=0.0, init=False)

    def __post_init__(self):
        self.directory = Path(self.directory)
        (self.directory / "snapshots").mkdir(parents=True, exist_ok=True)
        self._log = open(self.directory / "progress.log", "a", buffering=1)
        self._t_wall0 = time.time()
        meta = {
            "nlat": self.dc.config.nlat, "nlon": self.dc.config.nlon,
            "nlev": self.dc.config.nlev, "truncation": self.dc.config.truncation,
            "timestep_s": self.dc.settings.timestep,
            "sigma": [float(x) for x in self.dc.vgrid.sigma],
            "lat_deg": [float(x) for x in self.dc.tr.lat_deg],
            "lon_deg": [float(x) for x in np.degrees(self.dc.tr.lon)],
        }
        (self.directory / "meta.json").write_text(json.dumps(meta, indent=1))
        self._write_surface()
        self._diag = jax.jit(self._diagnostics)

    def _write_surface(self):
        """Static surface fields (with a surface map): surface.npz in the run directory."""
        smap = getattr(self.physics, "surface_map", None)
        if smap is None:
            return
        shape = smap.orography.shape
        full = lambda v: np.broadcast_to(np.asarray(v, float), shape)  # noqa: E731
        extra = {}
        swc = getattr(self.physics, "sw_ocean", None)
        if swc is not None:
            extra.update(ocean_lat=np.degrees(swc.grid.latc), ocean_lon=np.degrees(swc.grid.lonc),
                         ocean_sea=swc.grid.sea.astype(float))
        land = getattr(self.physics, "land", None)
        if land is not None:
            extra.update(glacier=np.asarray(land.glacier, float),
                         field_capacity=np.where(land.mask, land.field_capacity, np.nan))
        np.savez(self.directory / "surface.npz", orography=smap.orography,
                 land=smap.land_mask.astype(float), land_fraction=smap.land,
                 ocean_depth=smap.ocean_depth,
                 albedo=full(self.physics.ground_albedo),
                 heat_capacity=full(self.physics.surface_heat_capacity),
                 sea_level=smap.sea_level, source=smap.source, **extra)

    BUDGET_MAPS = ("olr", "toa_net", "sfc_net", "cre_sw", "cre_lw")

    def _diagnostics(self, state: State, t):
        g = to_grid(self.dc, state.current)
        out = {"u": g.u, "v": g.v, "T": g.T, "ps": g.ps,
               "mean_ps": self.dc.global_mean(g.ps),
               "mean_T_bottom": self.dc.global_mean(g.T[-1]),
               "max_wind": jnp.max(jnp.sqrt(g.u**2 + g.v**2))}
        if g.q is not None:                           # water vapour (M5)
            dp = jnp.asarray(self.dc.vgrid.dsigma, g.T.dtype)[:, None, None] * g.ps[None]
            pwat = (g.q * dp).sum(0) / self.dc.params.gravity          # kg m-2 (= mm)
            out["q"] = g.q
            out["map_pwat"] = pwat
            out["pwat"] = self.dc.global_mean(pwat)
            out["q_min"] = jnp.min(g.q)
        if state.surface is not None:
            for name, val in vars(state.surface).items():
                if val is None or not hasattr(val, "ndim"):
                    continue
                out[f"surface_{name}"] = val
                if val.ndim == 2:
                    out[f"mean_surface_{name}"] = self.dc.global_mean(val)
            cloud = getattr(state.surface, "cloud", None)
            if cloud is not None:                     # total cover, random overlap
                total = 1.0 - jnp.prod(1.0 - cloud, axis=0)
                out["map_cloud_total"] = total
                out["cloud_total"] = self.dc.global_mean(total)
            ql = getattr(state.surface, "cloud_water", None)
            if cloud is not None and ql is not None:  # grid-mean liquid water path [g m-2]
                dp = jnp.asarray(self.dc.vgrid.dsigma, g.T.dtype)[:, None, None] * g.ps[None]
                lwp = 1e3 * (cloud * ql * dp).sum(0) / self.dc.params.gravity
                out["map_lwp"] = lwp
                out["lwp"] = self.dc.global_mean(lwp)
            land = getattr(self.physics, "land", None)
            surf = state.surface
            if land is not None and getattr(surf, "soil_T", None) is not None:
                mask = jnp.asarray(land.mask)
                nan = jnp.asarray(jnp.nan, g.ps.dtype)
                out["map_soil_T_top"] = jnp.where(mask, surf.soil_T[0], nan)
                out["map_soil_T_deep"] = jnp.where(mask, surf.soil_T[-1], nan)
                out["map_soil_water"] = jnp.where(mask, surf.soil_water, nan)
                area = self.dc.global_mean(mask.astype(g.ps.dtype))
                for name, val in (("Ts", surf.Ts), ("snow", surf.snow),
                                  ("soil_water", surf.soil_water)):
                    out[f"land_{name}"] = self.dc.global_mean(jnp.where(mask, val, 0.0)) / area
            sea_ice = getattr(self.physics, "sea_ice", None)
            if sea_ice is not None and getattr(surf, "sea_ice", None) is not None:
                # sea ice area of each hemisphere [million km2]
                cov = sea_ice.covered(surf.sea_ice).astype(g.ps.dtype)
                north = jnp.asarray(self.dc.tr.mu > 0, g.ps.dtype)[:, None]
                area = 4.0 * jnp.pi * self.dc.params.radius**2 / 1e12
                out["sea_ice_area_nh"] = self.dc.global_mean(cov * north) * area
                out["sea_ice_area_sh"] = self.dc.global_mean(cov * (1.0 - north)) * area
            ocean = getattr(self.physics, "ocean", None)
            if ocean is not None and getattr(surf, "deep_T", None) is not None:
                omask = jnp.asarray(ocean.mask)
                out["map_deep_T"] = jnp.where(omask, surf.deep_T, jnp.asarray(jnp.nan, g.ps.dtype))
                oarea = self.dc.global_mean(omask.astype(g.ps.dtype))
                out["ocean_deep_T"] = self.dc.global_mean(jnp.where(omask, surf.deep_T, 0.0)) / oarea
                # northward ocean heat transport across the cell edges [PW] (nlat-1,)
                taux, tauy = self.physics.surface_stress(self.dc, g, surf)
                T_ml = surf.sst if surf.sst is not None else surf.Ts
                _, _, oht = ocean.tendencies(T_ml, surf.deep_T, taux, tauy)
                cu, cv, cw = ocean.currents(taux, tauy)
                nan = jnp.asarray(jnp.nan, g.ps.dtype)
                out["map_ocean_u"] = jnp.where(omask, cu, nan)          # m/s, mixed layer
                out["map_ocean_v"] = jnp.where(omask, cv, nan)
                out["map_upwelling"] = jnp.where(omask, cw * 86400.0, nan)   # m/day
                out["oht_pw"] = oht.sum(axis=1) / 1e15
                out["oht_max_nh"] = jnp.max(out["oht_pw"])
                out["oht_max_sh"] = -jnp.min(out["oht_pw"])
            sg = getattr(self.physics, "sea_glacier", None)
            if sg is not None and getattr(surf, "sea_ice", None) is not None:
                ui, vi = sg.velocity(surf.sea_ice, self.dc.tr, surf.Ts)
                flows = jnp.asarray(sg.mask) & (surf.sea_ice > sg.flow_thickness)
                out["map_sea_glacier_speed"] = jnp.where(                   # m/yr, where ice flows
                    flows, jnp.sqrt(ui**2 + vi**2) * 3.15576e7, 0.0)
            swc = getattr(self.physics, "sw_ocean", None)
            if swc is not None and getattr(surf, "sw", None) is not None:
                o = surf.sw                      # on the ocean's own grid (rows south to north)
                out["ocean_u"], out["ocean_v"], out["ocean_h"], out["ocean_T"] = o.u, o.v, o.h, o.T
                from exogcm.physics.sw_ocean import diagnostics as sw_diag
                dg = sw_diag(o, swc.grid, swc.params)
                # PW, (nlat_o+1,); with T - T_abyss: a layer's net volume transport across a
                # latitude (returning below) must not count as heat with its absolute T
                ht = dg["heat_transport_anomaly"].sum(0) / 1e15
                out["ocean_heat_transport_pw"] = ht
                out["oht_max_nh"] = jnp.max(ht)
                out["oht_max_sh"] = -jnp.min(ht)
                out["ocean_kinetic_energy"] = dg["kinetic"]
            budget = getattr(self.physics, "energy_budget", None)
            if budget is not None:
                for name, val in budget(self.dc, g, state.surface, t).items():
                    out[name] = self.dc.global_mean(val)
                    if name in self.BUDGET_MAPS:
                        out[f"map_{name}"] = val
        return out

    def diagnose(self, state: State, model_seconds: float) -> dict:
        """Diagnostics as NumPy arrays (also used for the health check)."""
        t = jnp.asarray(model_seconds, dtype=self.dc.config.real_dtype)
        return {k: np.asarray(v) for k, v in self._diag(state, t).items()}

    def write(self, state: State, model_seconds: float, d: dict | None = None):
        d = self.diagnose(state, model_seconds) if d is None else d
        if not np.all(np.isfinite(d["T"])):
            self.log(f"t={model_seconds / 3600:.2f} h  NON-FINITE VALUES, stopping")
            raise FloatingPointError("model produced NaN/inf")
        if self.write_snapshots:
            fields = {k: v for k, v in d.items() if v.ndim > 0}
            np.savez(self.directory / "snapshots" / f"snap_{self._count:06d}.npz",
                     time_s=model_seconds, step=int(state.step), **fields)
        wall = time.time() - self._t_wall0
        speed = model_seconds / 86400.0 / max(wall, 1e-9) * 3600.0   # model days per hour
        scalars = "  ".join(f"{k}={float(v):.4g}" for k, v in d.items() if v.ndim == 0)
        self.log(f"t={model_seconds / 3600:9.2f} h  wall={wall:8.1f} s  "
                 f"speed={speed:9.1f} model-days/h  {scalars}")
        self._count += 1

    def log(self, line: str):
        self._log.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")

    def close(self):
        self._log.close()


COURANT_LIMIT = 0.85      # halve the time step above this spectral Courant number
MAX_HALVINGS = 5


def courant_number(dc: Dycore, max_wind: float) -> float:
    """Spectral advective Courant number u dt N / a."""
    return max_wind * dc.settings.timestep * dc.config.truncation / dc.params.radius


def _restart_leapfrog(dc: Dycore, state: State, physics, timestep: float):
    """Rebuild the dycore with a new time step and restart the leapfrog from ``state``.

    The step counter is rescaled so that step * timestep keeps the model time (the
    physics uses it for the orbit). Returns (new dycore, restarted state)."""
    new_dc = Dycore.build(dc.config, dc.params, replace(dc.settings, timestep=timestep))
    t = float(state.step) * dc.settings.timestep
    s = state.replace(previous=state.current,
                      step=jnp.asarray(round(t / timestep), dtype=state.step.dtype))
    return new_dc, jax.jit(lambda x: startup(new_dc, x, physics))(s)


def simulate(dc: Dycore, state: State, physics, duration: float, output_every: float,
             out_dir: str | Path, write_snapshots: bool = True, do_startup: bool = True,
             should_stop=None, progress=None, checkpoint_every: int | None = None):
    """Run for ``duration`` model seconds, writing output every ``output_every`` seconds.

    ``should_stop`` is an optional callable checked after every output; if it returns
    True the run ends early. ``progress`` (optional) is called with keyword fields:
    phase ("compiling" while XLA compiles, then "running"), progress (0..1 of the model
    time), eta_s (estimated wall seconds left, from the speed since the compilation ended);
    while compiling also stage ("startup" or "run", see COMPILE_STAGES) and stage_started
    (wall clock), and after each compilation compile_s (seconds per stage, summed),
    compile_fresh_s (the same, only compilations not loaded from the persistent cache) and
    cached (stage -> loaded from the cache). Each compilation is written to progress.log
    with its time. The full state is saved to ``checkpoint.npz``
    in ``out_dir`` at the end (also when stopped) and every ``checkpoint_every`` outputs
    (default: a tenth of the run), so the run can be continued (io/restart.py). The run
    starts at the state's own model time (step x time step) and ends at ``duration``.
    Returns the final state.

    Self-healing: after every output chunk the run is checked. If it produced NaN/inf or
    the spectral Courant number exceeds COURANT_LIMIT, the chunk is discarded, the time
    step is halved and the leapfrog restarted from the last good state (at most
    MAX_HALVINGS times). Every such event is written to progress.log.
    """
    writer = OutputWriter(Path(out_dir), dc, write_snapshots, physics)
    report = progress or (lambda **kw: None)
    compile_s, compile_fresh_s, cached = {}, {}, {}
    clock = None                       # (wall time, model time) when the compiled run began
    t = float(state.step) * dc.settings.timestep
    t_begin = t                        # a continued run starts at the checkpoint's time

    def share(t_now):                  # 0..1 of this run's own span
        return min(1.0, max(0.0, (t_now - t_begin) / max(duration - t_begin, 1e-9)))

    def compile_start(stage):
        writer.log(f"compiling {COMPILE_STAGES[stage]}")
        report(phase="compiling", stage=stage, stage_started=time.time())

    def compile_done(stage, seconds, from_cache):
        nonlocal clock
        compile_s[stage] = round(compile_s.get(stage, 0.0) + seconds, 1)
        if not from_cache:
            compile_fresh_s[stage] = round(compile_fresh_s.get(stage, 0.0) + seconds, 1)
        cached[stage] = bool(from_cache)
        writer.log(f"compiled {COMPILE_STAGES[stage]} in {seconds:.1f} s"
                   + (" (loaded from the compilation cache)" if from_cache else ""))
        fields = dict(compile_s=dict(compile_s), compile_fresh_s=dict(compile_fresh_s),
                      cached=dict(cached))
        if stage == "run":             # stepping starts now: the speed is measured from here
            clock = (time.time(), t)
            report(phase="running", progress=share(t), **fields)
        else:
            report(**fields)

    def make_advance(dc_):
        spo = max(1, round(output_every / dc_.settings.timestep))
        return spo, _Compiled(lambda s: run(dc_, s, spo, physics), "run", compile_start,
                              compile_done)

    spo, advance = make_advance(dc)
    n_out = max(1, math.ceil((duration - t) / (spo * dc.settings.timestep)))   # of this run
    writer.log(f"start: {n_out} outputs every {spo} steps "
               f"({spo * dc.settings.timestep / 3600:.2f} model hours), "
               f"time step {dc.settings.timestep:.0f} s")
    report(phase="compiling", progress=0.0)
    if do_startup:
        state = _Compiled(lambda s: startup(dc, s, physics), "startup", compile_start,
                          compile_done)(state)
    t = float(state.step) * dc.settings.timestep
    writer.write(state, t)
    halvings = 0
    from exogcm.io.restart import CHECKPOINT, save_state
    every = checkpoint_every or max(1, n_out // 10)
    n_written = 0

    def checkpoint(s, t_now):
        save_state(Path(out_dir) / CHECKPOINT, s, dc, physics, t_now)

    try:
        while t < duration - 1e-6 * duration:
            new = advance(state)
            d = writer.diagnose(new, float(new.step) * dc.settings.timestep)
            finite = bool(np.all(np.isfinite(d["T"])))
            cfl = courant_number(dc, float(d["max_wind"])) if finite else float("inf")
            if not finite or cfl > COURANT_LIMIT:
                if halvings >= MAX_HALVINGS:
                    writer.log(f"t={t / 3600:.2f} h  unstable even after {halvings} halvings "
                               f"of the time step, stopping")
                    raise FloatingPointError("model unstable")
                why = "NaN/inf" if not finite else f"Courant number {cfl:.2f}"
                new_dt = dc.settings.timestep / 2
                writer.log(f"t={t / 3600:.2f} h  {why}: discarding the last "
                           f"{spo * dc.settings.timestep / 3600:.2f} h, halving the time step "
                           f"to {new_dt:.0f} s and restarting from the last good state")
                dc, state = _restart_leapfrog(dc, state, physics, new_dt)
                spo, advance = make_advance(dc)
                halvings += 1
                clock = None
                report(phase="compiling", progress=share(t))
                continue
            state = new
            t = float(state.step) * dc.settings.timestep
            writer.write(state, t, d)
            now, frac = time.time(), share(t)
            if clock is None:          # (no timed compilation before this chunk)
                clock = (now, t)
                report(phase="running", progress=frac)
            elif now > clock[0] and t > clock[1]:
                rate = (t - clock[1]) / (now - clock[0])          # model s per wall s
                report(phase="running", progress=frac, eta_s=max(0.0, duration - t) / rate)
            n_written += 1
            if n_written % every == 0:
                checkpoint(state, t)
            if should_stop is not None and should_stop():
                checkpoint(state, t)
                writer.log("stopped by request")
                return state
        checkpoint(state, t)
        writer.log("finished")
    finally:
        writer.close()
    return state
