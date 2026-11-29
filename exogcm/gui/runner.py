"""Run worker: executes one configured run in its own process.

Usage: python -m exogcm.gui.runner <run_dir>

Reads <run_dir>/config.json, writes <run_dir>/status.json (state: starting, running,
finished, stopped, failed; while starting stage "setup", while running also phase:
compiling or running, progress 0..1 and eta_s, the estimated wall seconds left; while
compiling stage and stage_started, afterwards compile_s / compile_fresh_s / cached per stage,
see exogcm.io.simulate; compile_expect_s: the fresh compilation times of the latest
earlier run of the same model, if any), snapshots and progress.log (via exogcm.io).
A file named STOP in the run directory ends the run after the next output.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path


def write_status(run_dir: Path, **fields):
    path = run_dir / "status.json"
    status = json.loads(path.read_text()) if path.exists() else {}
    status.update(fields, updated=time.time())
    tmp = run_dir / "status.json.tmp"
    tmp.write_text(json.dumps(status))
    tmp.replace(path)


def model_key(cfg: dict) -> str:
    """The configuration without what does not change the compiled model much (the run's
    name, length, output interval and restart source): runs with the same key compile alike."""
    c = json.loads(json.dumps(cfg))
    for k in ("name", "duration_days", "output_every_hours", "restart_from"):
        c.get("run", {}).pop(k, None)
    return json.dumps(c, sort_keys=True)


def similar_compile_times(run_dir: Path, cfg: dict):
    """Fresh compilation times [s] per stage of the latest earlier run in the same runs
    folder with the same model (model_key), or None."""
    key, best = model_key(cfg), None
    for d in run_dir.parent.iterdir():
        if d == run_dir or not (d / "status.json").is_file():
            continue
        try:
            st = json.loads((d / "status.json").read_text())
            if not st.get("compile_fresh_s"):
                continue
            c = json.loads((d / "config.json").read_text())
        except (OSError, ValueError):
            continue
        if model_key(c) == key and (best is None or st.get("started", 0) > best[0]):
            best = (st.get("started", 0), st["compile_fresh_s"])
    return best[1] if best else None


def main(run_dir: str) -> int:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    t_setup = time.time()
    try:
        expect = similar_compile_times(run_dir, cfg)
    except OSError:
        expect = None
    write_status(run_dir, state="starting", started=t_setup, stage="setup",
                 stage_started=t_setup, **({"compile_expect_s": expect} if expect else {}))
    try:
        import jax
        if int(cfg.get("run", {}).get("precision", 64)) == 64:
            jax.config.update("jax_enable_x64", True)
        from exogcm.io import simulate
        from exogcm.planets.builder import build

        notes: list[str] = []
        dc, physics, state, spo, n_out = build(cfg, notes=notes)
        dt = dc.settings.timestep
        notes.append(f"model built in {time.time() - t_setup:.1f} s")
        with open(run_dir / "progress.log", "a") as log:
            for n in notes:
                log.write(time.strftime("%Y-%m-%d %H:%M:%S ") + "setup: " + n + "\n")
        # continue from another run's checkpoint (run.restart_from: a run id in the same runs
        # folder or a path to a checkpoint.npz), also at another resolution
        t0, startup = 0.0, True
        src = cfg.get("run", {}).get("restart_from")
        if src:
            from exogcm.io.restart import CHECKPOINT, load_state
            ck = Path(src)
            if not ck.suffix:
                ck = run_dir.parent / str(src) / CHECKPOINT
            state, startup, t0 = load_state(ck, state, dc, physics)
            with open(run_dir / "progress.log", "a") as log:
                log.write(time.strftime("%Y-%m-%d %H:%M:%S ") + f"setup: continuing from {src} "
                          f"at {t0 / 86400:.1f} model days"
                          + (" (new resolution or time step)" if startup else "") + "\n")
        write_status(run_dir, state="running", n_outputs=n_out + 1,
                     output_every_s=spo * dt, timestep_s=dt, stage=None,
                     stage_started=time.time(), device=str(jax.devices()[0]))
        simulate(dc, state, physics, duration=t0 + n_out * spo * dt, output_every=spo * dt,
                 do_startup=startup,
                 out_dir=run_dir, should_stop=lambda: (run_dir / "STOP").exists(),
                 progress=lambda **kw: write_status(run_dir, **kw))
        final = "stopped" if (run_dir / "STOP").exists() else "finished"
        write_status(run_dir, state=final, ended=time.time(), phase=final, eta_s=0.0,
                     **({"progress": 1.0} if final == "finished" else {}))
        return 0
    except Exception as e:  # noqa: BLE001 - report every failure to the GUI
        write_status(run_dir, state="failed", ended=time.time(), error=f"{type(e).__name__}: {e}",
                     traceback=traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
