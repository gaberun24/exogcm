"""Local HTTP server for the ExoGCM GUI (standard library only).

Endpoints (all JSON unless noted):

    GET  /                                   the single-page UI (HTML)
    GET  /api/presets                        presets, default config, gas species
    POST /api/validate        {config}       list of problems (they block a run) and remarks
    GET  /api/runs                           all runs with status
    POST /api/runs            {config}       start a run (separate process)
    GET  /api/runs/<id>                      status, config, grid metadata
    GET  /api/runs/<id>/progress             time series parsed from progress.log
    GET  /api/runs/<id>/snapshot?index=N&field=F&level=K
                                             one field of one snapshot (2-D array)
    GET  /api/runs/<id>/download             the whole run directory as a .zip (attachment)
    POST /api/runs/<id>/stop                 ask the run to stop after its next output
    GET  /api/data                           the downloadable data sets: installed or not
    POST /api/data/fetch      {name}         download a set (or the group "basic" / "all") in
                                             the background; /api/data shows the progress
    POST /api/presets         {name, config} keep a configuration as one of the user's own
                                             presets ({delete: name} removes one)
    POST /api/terrain         {params}       generate a terrain (planets/terrain.py): a preview
                                             of it and the key of the draft
    POST /api/terrain/save    {key, name}    keep a generated terrain as a surface map
    POST /api/interior        {radius_km, gravity, age_gyr, ...}
                                             the planet's heat flow (planets/interior.py)
    GET  /api/maps                           surface maps: imported elevation fields
                                             (data/maps/*.npz) and PlaSim Earth maps
    POST /api/maps?name=N&filename=F[&min_m=A&max_m=B]
                                             import an elevation map (raw file body:
                                             .png with heights A..B, .npy or .npz)
    POST /api/maps/preview    {config}       the configuration's surface map on its grid
    POST /api/estimate        {config}       quick estimate of the surface temperature from the
                                             gases and the pressure (one column of air in
                                             equilibrium, exogcm.estimate; seconds)

Runs live in ``<runs_dir>/<id>/`` (config.json, status.json, progress.log, meta.json,
snapshots/). The server can be restarted at any time; it rediscovers runs from disk.
"""
from __future__ import annotations

import json
import math
import os
import re
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from exogcm import fetch, paths
from exogcm.planets.builder import (DEFAULT_CONFIG, DEFAULT_MAP, PRESETS, TRUNCATIONS,
                                       delete_preset, load_surface_map, maps_dir, merge,
                                       missing_data, preset, remarks, save_preset, user_presets,
                                       validate, validate_map)
from exogcm.planets import interior, terrain
from exogcm.planets.surface_map import Elevation, read_elevation, save_elevation
from exogcm.species import SPECIES

STATIC = Path(__file__).parent / "static"
REPO_ROOT = paths.PACKAGE_ROOT             # the folder that holds the package: on the helpers' path

FIELDS = {
    "surface_Ts": ("Surface temperature", "K", "2d"),
    "surface_ice": ("Surface ice (frost of the condensing gas)", "kg/m²", "2d"),
    "ps": ("Surface pressure", "Pa", "2d"),
    "q": ("Specific humidity", "kg/kg", "3d"),
    "map_pwat": ("Column water vapour", "kg/m²", "2d"),
    "map_cloud_total": ("Total cloud cover", "fraction", "2d"),
    "surface_cloud": ("Cloud cover", "fraction", "3d"),
    "zonal_surface_cloud": ("Zonal-mean cloud cover", "fraction", "zonal"),
    "map_lwp": ("Cloud liquid water path (grid mean)", "g/m²", "2d"),
    "surface_cloud_water": ("Cloud liquid water (in cloud)", "kg/kg", "3d"),
    "map_cre_sw": ("Cloud radiative effect, stellar (TOA)", "W/m²", "2d"),
    "map_cre_lw": ("Cloud radiative effect, longwave (TOA)", "W/m²", "2d"),
    "rate_precip": ("Precipitation (since the previous output)", "mm/day", "rate"),
    "rate_precip_conv": ("Convective precipitation (since the previous output)", "mm/day", "rate"),
    "rate_precip_ls": ("Large-scale precipitation (since the previous output)", "mm/day", "rate"),
    "surface_snow": ("Snow (water equivalent; on land and sea ice)", "mm", "2d"),
    "surface_sea_ice": ("Sea ice thickness", "m", "2d"),
    "surface_sst": ("Ocean mixed-layer temperature", "K", "2d"),
    "map_deep_T": ("Deep ocean layer temperature", "K", "2d"),
    "map_sea_glacier_speed": ("Sea-glacier flow speed", "m/yr", "2d"),
    "map_ocean_u": ("Ocean surface current, eastward (Ekman)", "m/s", "2d"),
    "map_ocean_v": ("Ocean surface current, northward (Ekman)", "m/s", "2d"),
    "map_upwelling": ("Upwelling (+) / downwelling (−) of the deep layer", "m/day", "2d"),
    "map_soil_water": ("Soil water", "mm", "2d"),
    "map_soil_T_top": ("Soil temperature, top layer (0–0.4 m)", "K", "2d"),
    "map_soil_T_deep": ("Soil temperature, deepest layer (6–12 m)", "K", "2d"),
    "rate_snowfall": ("Snowfall (since the previous output)", "mm/day", "rate"),
    "rate_runoff": ("Runoff (since the previous output)", "mm/day", "rate"),
    "map_olr": ("Outgoing longwave radiation", "W/m²", "2d"),
    "map_toa_net": ("Net flux at the top of the atmosphere", "W/m²", "2d"),
    "map_sfc_net": ("Net flux into the surface", "W/m²", "2d"),
    "static_orography": ("Surface height above sea level (model, smoothed)", "m", "static"),
    "static_land": ("Land (1) and sea (0)", "", "static"),
    "static_ocean_depth": ("Ocean depth", "m", "static"),
    "static_albedo": ("Surface albedo (without snow and ice)", "", "static"),
    "static_glacier": ("Glaciers", "", "static"),
    "static_field_capacity": ("Soil water capacity", "mm", "static"),
    "T": ("Temperature", "K", "3d"),
    "u": ("Zonal wind", "m/s", "3d"),
    "v": ("Meridional wind", "m/s", "3d"),
    "zonal_T": ("Zonal-mean temperature", "K", "zonal"),
    "zonal_u": ("Zonal-mean zonal wind", "m/s", "zonal"),
}
_PAIR = re.compile(r"(\w+)=\s*([-+0-9.eE]+|nan|inf)")


def _clean(x):
    """Make NumPy/NaN values JSON-safe."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


MAP_NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
MAX_UPLOAD = 300 * 1024 * 1024


class MapStore:
    """Surface maps for the GUI: imported elevation fields in <data>/maps/<name>.npz and the
    PlaSim Earth maps in <data>/maps/plasim/T<N>/."""

    def __init__(self, directory: Path | None = None):
        self.dir = Path(directory) if directory is not None else maps_dir()
        self._tr = {}

    def list(self) -> list[dict]:
        out = []
        if self.dir.is_dir():
            for f in sorted(self.dir.glob("*.npz")):
                try:
                    e = read_elevation(f)
                    with np.load(f) as z:
                        meta = json.loads(str(z["meta"])) if "meta" in z else {}
                except Exception as err:  # noqa: BLE001 - list the others anyway
                    out.append({"name": f.stem, "source": f.stem, "kind": "broken",
                                "error": str(err)})
                    continue
                out.append({"name": f.stem, "source": f.stem, "kind": "elevation",
                            "shape": list(e.z.shape), "meta": meta, **e.hypsometry()})
            for d in sorted((self.dir / "plasim").glob("T*")):
                if any(d.glob("*_surf_0129.sra")):
                    out.append({"name": f"Earth (PlaSim {d.name})", "source": f"plasim:{d.name}",
                                "kind": "plasim", "truncation": int(d.name[1:])})
        return out

    def upload(self, name: str, filename: str, data: bytes, min_m=None, max_m=None) -> dict:
        if not MAP_NAME.match(name or ""):
            raise ValueError("map name: 1-40 letters, digits, - or _")
        suffix = Path(filename or "").suffix.lower()
        if suffix not in (".png", ".npy", ".npz"):
            raise ValueError("upload a .png (with min_m and max_m), .npy or .npz elevation map")
        self.dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / ("upload" + suffix)
            src.write_bytes(data)
            elev = read_elevation(src, None if min_m is None else float(min_m),
                                  None if max_m is None else float(max_m))
        stored = save_elevation(elev, self.dir / f"{name}.npz",
                                {"original": filename, "original_shape": list(elev.z.shape),
                                 "min_m": min_m, "max_m": max_m, "imported": time.time()})
        return {"name": name, "source": name, "kind": "elevation",
                "shape": list(stored.z.shape), **stored.hypsometry()}

    def _transform(self, truncation: int):
        if truncation not in self._tr:
            from exogcm.config import Config
            from exogcm.grid.spectral import SpectralTransform
            cfg = Config(nlat=TRUNCATIONS[truncation], nlev=3)
            self._tr[truncation] = (cfg, SpectralTransform.build(cfg))
        return self._tr[truncation]

    def preview(self, config: dict) -> dict:
        cfg = merge(DEFAULT_CONFIG, config)
        m = cfg["surface"].get("map")
        if not m:
            raise ValueError("no surface map in this configuration")
        m = merge(DEFAULT_MAP, m)
        errs = validate_map(m, cfg)
        if errs:
            raise ValueError("; ".join(errs))
        trunc = int(cfg["run"]["truncation"])
        mc, tr = self._transform(trunc)
        smap = load_surface_map(m, mc, tr, self.dir.parent)
        out = {"source": smap.source, "truncation": trunc,
               "sea_level_m": smap.sea_level,
               "land_fraction": smap.land_fraction(tr.weights),
               "orography": np.round(smap.orography, 1), "land": smap.land_mask.astype(int),
               "ocean_depth": np.round(smap.ocean_depth, 1),
               "max_height_m": float(smap.orography.max())}
        if not str(m["source"]).startswith("plasim:"):
            p = m["source"]
            elev = read_elevation(self.dir / (p if p.endswith(".npz") else p + ".npz"))
            out["ocean_fraction"] = elev.ocean_fraction(smap.sea_level)
            out["water_layer_m"] = elev.water_layer(smap.sea_level)
        return out


class Estimator:
    """The quick temperature estimate (exogcm.estimate) in a helper process on the CPU: it
    never takes the GPU from a run, and it keeps the gas tables of the last mixtures, so the
    next estimate with the same gases takes a second. Started at the first request."""

    KEYS = (("run", ("levels",)), ("planet", ("gravity",)),
            ("orbit", ("stellar_flux", "star_temperature")),
            ("atmosphere", ("radiation", "surface_pressure", "composition", "condensable", "water",
                            "water_continuum", "lw_optical_depth", "optical_depth_ps_exponent",
                            "lw_vapour_absorption")))

    def __init__(self, timeout: float = 240.0):
        self.proc = None
        self.lock = threading.Lock()
        self.cache: dict[str, dict] = {}
        self.timeout = timeout

    def key(self, cfg: dict) -> str:
        part = {sec: {k: cfg.get(sec, {}).get(k) for k in keys} for sec, keys in self.KEYS}
        s = cfg.get("surface", {})
        part["albedo"] = [s.get("albedo"), (s.get("map") or {}).get("land_albedo")]
        return json.dumps(part, sort_keys=True)

    def _line(self, deadline: float) -> dict:
        """The next JSON object the helper prints (other output is skipped)."""
        buf = b""
        fd = self.proc.stdout.fileno()
        while True:
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    self._rest = buf
                    return obj
            left = deadline - time.time()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise TimeoutError("the estimate took too long")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError("the estimate helper stopped")
            buf += chunk

    def _start(self):
        env = dict(os.environ, JAX_PLATFORMS="cpu", OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen([sys.executable, "-m", "exogcm.estimate", "--serve"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, env=env,
                                     cwd=str(REPO_ROOT))
        self._line(time.time() + 120.0)                         # {"ready": true}

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
        self.proc = None

    def estimate(self, cfg: dict) -> dict:
        key = self.key(cfg)
        if key in self.cache:
            return self.cache[key]
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            try:
                if self.proc is None or self.proc.poll() is not None:
                    self._start()
                self.proc.stdin.write((json.dumps({"config": cfg}) + "\n").encode())
                self.proc.stdin.flush()
                out = self._line(time.time() + self.timeout)
            except Exception:
                self.stop()
                raise
            if "error" in out:
                raise ValueError(out["error"])
            if len(self.cache) > 200:
                self.cache.clear()
            self.cache[key] = out["result"]
            return out["result"]


class RunManager:
    def __init__(self, runs_dir: Path):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.procs: dict[str, subprocess.Popen] = {}

    def _dir(self, run_id: str) -> Path:
        d = (self.runs_dir / run_id).resolve()
        if d.parent != self.runs_dir.resolve() or not d.is_dir():
            raise KeyError(run_id)
        return d

    def start(self, config: dict) -> str:
        cfg = merge(DEFAULT_CONFIG, config)
        errs = validate(cfg)
        if errs:
            raise ValueError("; ".join(errs))
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(cfg["run"].get("name") or "run"))[:40]
        run_id = time.strftime("%Y%m%d-%H%M%S") + "_" + name
        d = self.runs_dir / run_id
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps(cfg, indent=1))
        (d / "status.json").write_text(json.dumps({"state": "queued", "created": time.time()}))
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        log = open(d / "worker.log", "w")
        self.procs[run_id] = subprocess.Popen(
            [sys.executable, "-u", "-m", "exogcm.gui.runner", str(d)],
            cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
        return run_id

    def status(self, run_id: str) -> dict:
        d = self._dir(run_id)
        st = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
        proc = self.procs.get(run_id)
        if st.get("state") in ("queued", "starting", "running") and proc is not None \
                and proc.poll() is not None and proc.returncode != 0:
            st["state"] = "failed"
            st.setdefault("error", f"worker exited with code {proc.returncode}")
        snaps = d / "snapshots"
        st["n_snapshots"] = len(list(snaps.glob("snap_*.npz"))) if snaps.exists() else 0
        st["checkpoint"] = (d / "checkpoint.npz").exists()
        st["id"] = run_id
        cfg = json.loads((d / "config.json").read_text())
        st["name"] = cfg["run"].get("name", run_id)
        return st

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.runs_dir.iterdir(), reverse=True):
            if (d / "config.json").exists():
                try:
                    out.append(self.status(d.name))
                except (KeyError, json.JSONDecodeError):
                    pass
        return out

    def detail(self, run_id: str) -> dict:
        d = self._dir(run_id)
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else None
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        cfg = json.loads((d / "config.json").read_text())
        src = (((cfg.get("config", cfg).get("surface") or {}).get("map")) or {}).get("source")
        return {"status": self.status(run_id), "size_bytes": size,
                "config": cfg, "meta": meta,
                "surface_map": (d / "surface.npz").exists(),
                "fields": self.available_fields(run_id),
                # a finer elevation map than the model's own terrain exists (see terrain())
                "terrain": bool(src) and not str(src).startswith("plasim:")}

    def available_fields(self, run_id: str) -> list[str]:
        """The fields of FIELDS this run has data for (from its latest output and its
        surface file)."""
        d = self._dir(run_id)
        files = sorted((d / "snapshots").glob("snap_*.npz"))
        if not files:
            return []
        static = set()
        if (d / "surface.npz").exists():
            with np.load(d / "surface.npz") as sz:
                static = set(sz.files)
        out = []
        with np.load(files[-1]) as z:
            have = set(z.files)
        for name, (_, _, kind) in FIELDS.items():
            if kind == "static":
                ok = name.split("_", 1)[1] in static
            elif kind == "rate":
                ok = all(n in have for n in self.RATES[name])
            elif kind == "zonal":
                ok = name.split("_", 1)[1] in have
            else:
                ok = name in have
            if ok:
                out.append(name)
        return out

    def archive(self, run_id: str):
        """The run directory as a zip in a temporary file (caller closes it), files under <id>/."""
        d = self._dir(run_id)
        tmp = tempfile.TemporaryFile()
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for f in sorted(d.rglob("*")):
                if f.is_file() and f.name not in ("STOP", "status.json.tmp"):
                    z.write(f, f"{run_id}/{f.relative_to(d).as_posix()}")
        tmp.seek(0)
        return tmp

    def progress(self, run_id: str) -> dict:
        d = self._dir(run_id)
        series: dict[str, list] = {}
        log = d / "progress.log"
        lines = log.read_text().splitlines() if log.exists() else []
        for line in lines:
            pairs = dict(_PAIR.findall(line))
            if "t" not in pairs:
                continue
            for k, v in pairs.items():
                series.setdefault(k, []).append(float(v))
        return {"series": series, "log_tail": lines[-8:]}

    def snapshot(self, run_id: str, index: int, field: str, level: int) -> dict:
        d = self._dir(run_id)
        files = sorted((d / "snapshots").glob("snap_*.npz"))
        if not files:
            raise KeyError("no snapshots yet")
        index = max(0, min(index, len(files) - 1)) if index >= 0 else len(files) - 1
        if field not in FIELDS:
            raise KeyError(field)
        label, units, kind = FIELDS[field]
        with np.load(files[index]) as z:
            if kind == "static":
                surf = d / "surface.npz"
                if not surf.exists():
                    raise KeyError(f"{field} not in this run (no surface map)")
                with np.load(surf) as sz:
                    arr = np.asarray(sz[field.split("_", 1)[1]], float)
            elif kind == "rate":
                arr = self._rate(files, index, field)
            elif kind == "zonal":
                arr = z[field.split("_", 1)[1]].mean(axis=-1)          # (nlev, nlat)
            elif kind == "3d":
                level = max(0, min(level, z[field].shape[0] - 1))
                arr = z[field][level]
            else:
                if field not in z:
                    raise KeyError(f"{field} not in this run")
                arr = z[field]
            t = float(z["time_s"])
        return _clean({"index": index, "count": len(files), "time_s": t, "field": field,
                       "label": label, "units": units, "kind": kind, "level": level,
                       "shape": list(arr.shape), "min": float(np.nanmin(arr)),
                       "max": float(np.nanmax(arr)), "data": np.round(arr, 4)})

    def flow(self, run_id: str, index: int, average: int = 1, level: int = -1) -> dict:
        """Velocities for the flow animation, from output ``index`` or the mean of the
        ``average`` outputs ending there: the wind at the lowest level and aloft (``level``,
        default the one nearest sigma = 0.3) on the model grid, and the ocean: with the
        shallow-water ocean the currents of its layers at the cell centres of its own grid,
        with the two-layer ocean the wind-driven drift of the mixed layer on the model grid.
        Grids are described by their latitudes [deg], first longitude and number of
        longitudes; ``center_lon`` is the substellar longitude of a tidally locked planet."""
        d = self._dir(run_id)
        files = sorted((d / "snapshots").glob("snap_*.npz"))
        if not files:
            raise KeyError("no snapshots yet")
        index = max(0, min(index, len(files) - 1)) if index >= 0 else len(files) - 1
        pick = files[max(0, index - max(1, average) + 1): index + 1]
        acc: dict[str, np.ndarray] = {}
        t = 0.0
        for f in pick:
            with np.load(f) as z:
                for k in ("u", "v", "ocean_u", "ocean_v", "map_ocean_u", "map_ocean_v"):
                    if k in z:
                        acc[k] = acc.get(k, 0.0) + np.asarray(z[k], float)
                t = float(z["time_s"])
        if "u" not in acc:
            raise KeyError("no winds in this run")
        n = len(pick)
        meta = json.loads((d / "meta.json").read_text())
        cfg = json.loads((d / "config.json").read_text())
        cfg = cfg.get("config", cfg)
        sigma = np.asarray(meta["sigma"], float)
        low = sigma.size - 1
        high = level if 0 <= level < sigma.size else int(np.abs(sigma - 0.3).argmin())
        u, v = acc["u"] / n, acc["v"] / n
        orbit = cfg.get("orbit", {})
        locked = bool(orbit.get("tidally_locked"))
        out = {"index": index, "count": len(files), "time_s": t, "averaged": n,
               "radius": float(cfg["planet"]["radius_km"]) * 1000.0,
               "tidally_locked": locked,
               "center_lon": float(orbit.get("substellar_lon", 0.0)) if locked else 0.0,
               "wind": {"lat": meta["lat_deg"], "lon0": float(meta["lon_deg"][0]),
                        "nlon": len(meta["lon_deg"]), "levels": [low, high],
                        "sigma": [float(sigma[low]), float(sigma[high])],
                        "u": np.round(u[[low, high]], 3), "v": np.round(v[[low, high]], 3)}}
        surf = d / "surface.npz"
        if surf.exists():
            with np.load(surf) as sz:
                if "land" in sz:
                    out["land"] = (np.asarray(sz["land"]) > 0.5).astype(int)
                if "ocean_u" in acc and "ocean_lat" in sz:
                    sea = np.asarray(sz["ocean_sea"]) > 0.5
                    ou, ov = acc["ocean_u"] / n, acc["ocean_v"] / n
                    uc = 0.5 * (ou + np.roll(ou, 1, axis=-1))           # faces -> cell centres
                    vc = 0.5 * (ov[:, 1:] + ov[:, :-1])
                    lon = np.asarray(sz["ocean_lon"], float)
                    out["ocean"] = {"lat": np.asarray(sz["ocean_lat"], float),
                                    "lon0": float(lon[0]), "nlon": int(lon.size),
                                    "sea": sea.astype(int),
                                    "u": np.round(np.where(sea, uc, 0.0), 5),
                                    "v": np.round(np.where(sea, vc, 0.0), 5)}
                elif "map_ocean_u" in acc and "land" in sz:
                    # the two-layer ocean: the wind-driven drift of its mixed layer, on the
                    # model grid (one layer; the deep return flow is not written out)
                    sea = np.asarray(sz["land"]) < 0.5
                    ou = np.nan_to_num(acc["map_ocean_u"] / n)
                    ov = np.nan_to_num(acc["map_ocean_v"] / n)
                    out["ocean"] = {"lat": meta["lat_deg"], "lon0": float(meta["lon_deg"][0]),
                                    "nlon": len(meta["lon_deg"]), "sea": sea.astype(int),
                                    "kind": "ekman_drift",
                                    "u": np.round(np.where(sea, ou, 0.0), 5)[None],
                                    "v": np.round(np.where(sea, ov, 0.0), 5)[None]}
        return _clean(out)

    def terrain(self, run_id: str, maps_dir: Path, nx: int = 720) -> dict:
        """The elevation map the run was made from, at about ``nx`` columns (block means of
        the full map), as heights above the run's sea level: the real terrain, where the
        model only sees its smoothed version. Rows north to south on a regular grid."""
        d = self._dir(run_id)
        cfg = json.loads((d / "config.json").read_text())
        cfg = cfg.get("config", cfg)
        src = ((cfg.get("surface") or {}).get("map") or {}).get("source")
        if not src or not (d / "surface.npz").exists():
            raise KeyError("this run has no surface map")
        if str(src).startswith("plasim:"):
            raise KeyError("the PlaSim maps have no finer terrain than the model's")
        path = Path(src)
        if not path.is_absolute():
            path = Path(maps_dir) / (src if str(src).endswith(".npz") else f"{src}.npz")
        if not path.exists():
            raise KeyError(f"the map {src} is not on this machine")
        with np.load(d / "surface.npz") as sz:
            sea = float(sz["sea_level"])
        e = read_elevation(path)
        z = np.asarray(e.z, float)
        ny, nx0 = z.shape
        k = max(1, nx0 // max(16, int(nx)))
        z = z[: ny - ny % k, : nx0 - nx0 % k].reshape(ny // k, k, nx0 // k, k).mean(axis=(1, 3)) - sea
        ny2, nx2 = z.shape
        return _clean({"field": "static_orography", "kind": "static", "units": "m",
                       "label": "Surface height above sea level (the map itself)",
                       "shape": [ny2, nx2], "nlon": nx2, "lon0": float(e.lon_start) + 180.0 / nx2,
                       "lat": 90.0 - (np.arange(ny2) + 0.5) * 180.0 / ny2,
                       "min": float(z.min()), "max": float(z.max()), "data": np.round(z).astype(int)})

    RATES = {"rate_precip": ("surface_precip_conv", "surface_precip_ls"),
             "rate_precip_conv": ("surface_precip_conv",),
             "rate_precip_ls": ("surface_precip_ls",),
             "rate_snowfall": ("surface_snowfall",),
             "rate_runoff": ("surface_runoff",)}

    def _rate(self, files, index: int, field: str):
        """Mean rate [per day] of accumulated fields between output index-1 and index
        (from the start of the run for the first output)."""
        names = self.RATES[field]

        def total(f):
            with np.load(f) as z:
                if names[0] not in z:
                    raise KeyError(f"{field} not in this run")
                return sum(z[n] for n in names), float(z["time_s"])
        acc, t = total(files[index])
        acc0, t0 = total(files[index - 1]) if index > 0 else (0.0 * acc, 0.0)
        return (acc - acc0) * 86400.0 / (t - t0) if t > t0 else 0.0 * acc

    def stop(self, run_id: str):
        (self._dir(run_id) / "STOP").touch()


class DataFetcher:
    """Downloads of the data sets, one at a time, in a background thread."""

    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir)
        self.lock = threading.Lock()
        self.queue: list[str] = []
        self.errors: dict[str, str] = {}
        self.thread: threading.Thread | None = None

    def status(self) -> dict:
        st = fetch.status(self.dir)
        for name, s in st["sets"].items():
            s["queued"] = name in self.queue
            s["error"] = self.errors.get(name)
        return st

    def start(self, name: str) -> dict:
        names = fetch.GROUPS.get(name, [name])
        for n in names:
            if n not in fetch.DATASETS:
                raise ValueError(f"unknown data set '{n}'")
        with self.lock:
            st = fetch.status(self.dir)["sets"]
            for n in names:
                if not st[n]["installed"] and n not in self.queue:
                    self.queue.append(n)
                    self.errors.pop(n, None)
            if self.queue and (self.thread is None or not self.thread.is_alive()):
                self.thread = threading.Thread(target=self._work, daemon=True)
                self.thread.start()
        return self.status()

    def _work(self):
        while True:
            with self.lock:
                if not self.queue:
                    return
                name = self.queue[0]
            try:
                fetch.fetch(name, self.dir)
            except Exception as e:  # noqa: BLE001 - shown on the Data card
                self.errors[name] = str(e)
            with self.lock:
                self.queue.remove(name)


def _difference(base: dict, cfg: dict) -> dict:
    """What of ``cfg`` differs from ``base`` (so that merge(base, result) gives cfg back)."""
    out = {}
    for k, v in cfg.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict) and k != "composition":
            d = _difference(base[k], v)
            if d:
                out[k] = d
        elif k not in base or base[k] != v:
            out[k] = v
    return out


class TerrainMaker:
    """Generated terrains for the Planet tab. A terrain is made in a helper process (the
    river erosion is a Python loop that would hold up the server) and kept as a draft until
    the user saves it as a surface map; the same parameters give the same draft."""

    def __init__(self, maps: MapStore):
        self.maps = maps
        self.dir = Path(tempfile.mkdtemp(prefix="exogcm_terrain_"))
        self.guard = threading.Lock()
        self.making: dict[str, threading.Event] = {}
        self.slots = threading.Semaphore(3)          # a large map must not hold up the previews

    def _draft(self, key: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{16}", key or ""):
            raise KeyError("no such terrain draft")
        return self.dir / f"{key}.npz"

    def generate(self, params: dict, nx: int = 512) -> dict:
        import hashlib
        p = terrain.check(params or {})
        key = hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
        path = self._draft(key)
        while not path.exists():
            with self.guard:
                done = self.making.get(key)
                mine = done is None
                if mine:
                    done = self.making[key] = threading.Event()
            if not mine:                              # this very map is being made: wait for it
                done.wait(1800)
                continue
            try:
                with self.slots:
                    self._make(key, p, path)
            finally:
                with self.guard:
                    self.making.pop(key, None)
                done.set()
        return self.preview(key, nx)

    def _make(self, key: str, p: dict, path: Path):
        with self.guard:                              # keep the newest drafts only
            for old in sorted(self.dir.glob("*.npz"), key=lambda f: f.stat().st_mtime)[:-12]:
                if old.stem not in self.making and not old.name.endswith(".tmp.npz"):
                    old.unlink(missing_ok=True)
                    old.with_suffix(".json").unlink(missing_ok=True)
        pj, tmp = self.dir / f"{key}.json", self.dir / f"{key}.tmp.npz"
        pj.write_text(json.dumps(p))
        r = subprocess.run([sys.executable, "-m", "exogcm.planets.terrain", str(pj), str(tmp)],
                           capture_output=True, text=True, timeout=1800, cwd=str(REPO_ROOT))
        if r.returncode != 0 or not tmp.exists():
            raise RuntimeError("the terrain generator failed: " + (r.stderr or "").strip()[-300:])
        tmp.replace(path)

    def preview(self, key: str, nx: int = 512) -> dict:
        path = self._draft(key)
        if not path.exists():
            raise KeyError("no such terrain draft")
        with np.load(path) as f:
            z, info = np.asarray(f["elevation"], np.float32), json.loads(str(f["meta"]))
            plate = np.asarray(f["plate"]) if "plate" in f else None
            edge = np.asarray(f["boundary_km"]) if "boundary_km" in f else None
        H, W = z.shape
        k = max(1, W // max(64, min(int(nx), W)))
        zs = z[:H - H % k, :W - W % k].reshape(H // k, k, W // k, k).mean((1, 3))
        out = {"key": key, "info": info, "shape": list(zs.shape), "lon_start": -180.0,
               "z": np.round(zs).astype(int)}
        if plate is not None:
            out["plate"] = plate[k // 2::k, k // 2::k][:zs.shape[0], :zs.shape[1]].astype(int)
            # a boundary line about one preview pixel wide
            near = edge[:H - H % k, :W - W % k].reshape(H // k, k, W // k, k).min((1, 3))
            out["boundary"] = (near < 0.6 * info["pixel_km"] * k).astype(int)
        return _clean(out)

    def save(self, key: str, name: str) -> dict:
        if not MAP_NAME.match(name or ""):
            raise ValueError("map name: 1-40 letters, digits, - or _")
        path = self._draft(key)
        if not path.exists():
            raise KeyError("no such terrain draft (generate it again)")
        with np.load(path) as f:
            z, info = np.asarray(f["elevation"], np.float32), json.loads(str(f["meta"]))
        self.maps.dir.mkdir(parents=True, exist_ok=True)
        stored = save_elevation(Elevation(z, -180.0, name), self.maps.dir / f"{name}.npz",
                                {"generated": info["parameters"], "radius_km": info["parameters"]["radius_km"],
                                 "suggested_sea_level_m": info["suggested_sea_level_m"],
                                 "original_shape": list(z.shape), "imported": time.time()})
        return {"name": name, "source": name, "kind": "elevation", "shape": list(stored.z.shape),
                "suggested_sea_level_m": info["suggested_sea_level_m"], **stored.hypsometry()}


def make_handler(manager: RunManager, maps: MapStore | None = None,
                 estimator: Estimator | None = None):
    maps = maps if maps is not None else MapStore()
    estimator = estimator if estimator is not None else Estimator()
    terrains = TerrainMaker(maps)
    fetcher = DataFetcher(maps.dir.parent)

    class Handler(BaseHTTPRequestHandler):
        server_version = "ExoGCM"

        def log_message(self, fmt, *args):  # quiet
            pass

        def _send(self, code: int, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(_clean(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_zip(self, run_id: str):
            tmp = manager.archive(run_id)
            try:
                size = os.fstat(tmp.fileno()).st_size
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(size))
                self.send_header("Content-Disposition", f'attachment; filename="{run_id}.zip"')
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                shutil.copyfileobj(tmp, self.wfile, 1 << 20)
            finally:
                tmp.close()

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if not parts:
                    return self._send(200, (STATIC / "index.html").read_bytes(),
                                      "text/html; charset=utf-8")
                if parts == ["api", "data"]:
                    return self._send(200, fetcher.status())
                if parts == ["api", "presets"]:
                    return self._send(200, {
                        "default": DEFAULT_CONFIG,
                        "presets": {**{n: preset(n) for n in PRESETS},
                                    **{n: merge(DEFAULT_CONFIG, c)
                                       for n, c in user_presets(maps.dir.parent).items()}},
                        "own_presets": sorted(user_presets(maps.dir.parent)),
                        "truncations": sorted(TRUNCATIONS),
                        "terrain": {"defaults": terrain.DEFAULTS, "ranges": terrain.RANGES,
                                    "limits_1g": terrain.limits(terrain.G_EARTH)},
                        "species": [{"name": s.name, "condensable": s.condensable,
                                     "molar_mass_g": s.molar_mass * 1000,
                                     "t_triple": s.t_triple, "p_triple": s.p_triple,
                                     "l_sublimation": s.l_sublimation,
                                     "l_vaporisation": s.l_vaporisation}
                                    for s in SPECIES.values()],
                        "fields": {k: {"label": v[0], "units": v[1], "kind": v[2]}
                                   for k, v in FIELDS.items()}})
                if parts == ["api", "runs"]:
                    return self._send(200, manager.list())
                if parts == ["api", "maps"]:
                    return self._send(200, maps.list())
                if len(parts) == 3 and parts[:2] == ["api", "runs"]:
                    return self._send(200, manager.detail(parts[2]))
                if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "progress":
                    return self._send(200, manager.progress(parts[2]))
                if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "download":
                    return self._send_zip(parts[2])
                if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "terrain":
                    return self._send(200, manager.terrain(parts[2], maps.dir,
                                                           int(q.get("nx", 720))))
                if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "flow":
                    return self._send(200, manager.flow(
                        parts[2], int(q.get("index", -1)), int(q.get("average", 1)),
                        int(q.get("level", -1))))
                if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "snapshot":
                    return self._send(200, manager.snapshot(
                        parts[2], int(q.get("index", -1)), q.get("field", "surface_Ts"),
                        int(q.get("level", -1))))
                return self._send(404, {"error": "not found"})
            except KeyError as e:
                return self._send(404, {"error": f"not found: {e}"})
            except Exception as e:  # noqa: BLE001
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def do_POST(self):
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if parts == ["api", "maps"]:
                    n = int(self.headers.get("Content-Length") or 0)
                    if n <= 0 or n > MAX_UPLOAD:
                        raise ValueError(f"the map file must be 1 byte to {MAX_UPLOAD >> 20} MB")
                    data = self.rfile.read(n)
                    return self._send(201, maps.upload(q.get("name", ""), q.get("filename", ""),
                                                       data, q.get("min_m"), q.get("max_m")))
                if parts == ["api", "maps", "preview"]:
                    return self._send(200, maps.preview(self._body().get("config") or {}))
                if parts == ["api", "data", "fetch"]:
                    return self._send(202, fetcher.start(str(self._body().get("name", ""))))
                if parts == ["api", "terrain"]:
                    b = self._body()
                    return self._send(200, terrains.generate(b.get("params") or {}, int(b.get("nx", 512))))
                if parts == ["api", "terrain", "save"]:
                    b = self._body()
                    return self._send(201, terrains.save(str(b.get("key", "")), str(b.get("name", ""))))
                if parts == ["api", "interior"]:
                    b = self._body()
                    allowed = ("radius_km", "gravity", "age_gyr", "urey", "mantle_share", "star_mass",
                               "distance_au", "eccentricity", "k2_over_q")
                    try:
                        args = {k: float(b[k]) for k in allowed if b.get(k) is not None}
                        return self._send(200, interior.heat_flow(**args))
                    except TypeError as e:
                        raise ValueError(str(e)) from None
                if parts == ["api", "estimate"]:
                    cfg = merge(DEFAULT_CONFIG, self._body().get("config"))
                    errs = validate(cfg)
                    if errs:
                        return self._send(400, {"error": "; ".join(errs)})
                    return self._send(200, {"estimate": estimator.estimate(cfg)})
                if parts == ["api", "presets"]:
                    # keep the settings of the form as one of the user's own presets (only
                    # what differs from the defaults is stored), or delete one
                    b = self._body()
                    if b.get("delete"):
                        if not delete_preset(str(b["delete"]), maps.dir.parent):
                            raise KeyError(b["delete"])
                        return self._send(200, {"ok": True})
                    cfg = merge(DEFAULT_CONFIG, b.get("config"))
                    errs = validate(cfg)
                    if errs:
                        return self._send(400, {"error": "; ".join(errs)})
                    cfg["run"]["restart_from"] = None
                    f = save_preset(str(b.get("name", "")), _difference(DEFAULT_CONFIG, cfg), maps.dir.parent)
                    return self._send(201, {"name": str(b.get("name", "")).strip(), "file": f.name})
                if parts == ["api", "validate"]:
                    cfg = merge(DEFAULT_CONFIG, self._body().get("config"))
                    probs = validate(cfg)
                    return self._send(200, {"problems": probs + (missing_data(cfg, maps.dir.parent) if not probs else []),
                                            "remarks": remarks(cfg)})
                if parts == ["api", "runs"]:
                    sent = self._body().get("config") or {}
                    full = merge(DEFAULT_CONFIG, sent)
                    lack = missing_data(full, maps.dir.parent) if not validate(full) else []
                    if lack:
                        return self._send(400, {"error": " ".join(lack)})
                    run_id = manager.start(sent)
                    return self._send(201, {"id": run_id})
                if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "stop":
                    manager.stop(parts[2])
                    return self._send(200, {"ok": True})
                return self._send(404, {"error": "not found"})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except KeyError as e:
                return self._send(404, {"error": f"not found: {e}"})
            except Exception as e:  # noqa: BLE001
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8050, runs_dir: str | Path | None = None,
          maps_directory: str | Path | None = None):
    runs_dir = Path(runs_dir) if runs_dir else paths.runs_dir()
    manager = RunManager(runs_dir)
    httpd = ThreadingHTTPServer((host, port), make_handler(manager, MapStore(maps_directory)))
    return httpd, manager
