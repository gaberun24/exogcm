"""Save a run's full state and continue it later, also at another horizontal resolution.

**Checkpoint** (``checkpoint.npz`` in the run directory): every array of the model state
(both leapfrog time levels of the spectral fields, the step counter, every field of the
surface state) under its tree path, plus what a change of resolution needs: the old grid's
latitudes and longitudes, its land mask and surface height, the time step and truncation.

**Continuing at the same resolution** loads the arrays into the new model's state: the run
goes on exactly as if it had not stopped (both time levels are restored).

**Continuing at another resolution** (spin-up cheaply at a low resolution, then refine):

* spectral fields (vorticity, divergence, temperature, ln ps; humidity if spectral) are
  copied coefficient by coefficient (m, n): a finer truncation gets zeros above the old one,
  a coarser one drops them (exact for the resolved scales);
* ln ps is brought into hydrostatic balance with the new grid's mountains:
  ln ps_new = ln ps - (phi_s,new - phi_s,old) / (R T_low), with the old surface height and the
  lowest level's temperature interpolated to the new grid;
* grid-point fields (humidity with grid transport, surface temperatures, soil, snow, sea
  ice, the deep ocean) are interpolated bilinearly. A field that only exists on land (or
  only on the sea) is first extended into the other cells from its nearest neighbours of
  its own kind, so that a new coastline takes values from its own side;
* precipitation and runoff totals start again from zero, the clouds are diagnosed again in
  the first step; the leapfrog restarts (both levels equal, one start-up step);
* the model time goes on: the new step counter is the old model time over the new time step.
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from exogcm.grid.spectral import spectral_indices

CHECKPOINT = "checkpoint.npz"

LAND_FIELDS = {"soil_T", "soil_water"}
SEA_FIELDS = {"sst", "sea_ice", "deep_T"}
SPLIT_FIELDS = {"Ts", "snow", "ice"}      # land and sea interpolated separately
RESET_FIELDS = {"precip_conv", "precip_ls", "runoff", "snowfall", "cloud", "cloud_water"}


def _key(path) -> str:
    out = []
    for p in path:
        out.append(str(getattr(p, "name", getattr(p, "key", getattr(p, "idx", p)))))
    return "/".join(out)


def _leaves(state):
    return {_key(p): np.asarray(v) for p, v in
            jax.tree_util.tree_flatten_with_path(state)[0]}


def save_state(path, state, dc, physics=None, model_seconds: float | None = None):
    """Write the full state and the grid description to ``path`` (npz)."""
    arrays = {"state/" + k: v for k, v in _leaves(state).items()}
    lat = np.degrees(np.arcsin(np.asarray(dc.tr.mu, float)))
    lon = np.degrees(np.asarray(dc.tr.lon, float))
    smap = getattr(physics, "surface_map", None)
    shape = (dc.config.nlat, dc.config.nlon)
    land = np.zeros(shape, bool)
    oro = np.zeros(shape)
    if smap is not None:
        land, oro = smap.land_mask, np.asarray(smap.orography, float)
    elif getattr(physics, "boundary_layer", None) is not None and \
            physics.boundary_layer.land is not None:
        land = np.broadcast_to(np.asarray(physics.boundary_layer.land, bool), shape)
    meta = {"truncation": int(dc.config.truncation), "nlev": int(dc.config.nlev),
            "nlat": int(dc.config.nlat), "nlon": int(dc.config.nlon),
            "timestep": float(dc.settings.timestep),
            "model_seconds": float(model_seconds if model_seconds is not None
                                   else int(state.step) * dc.settings.timestep),
            "gas_constant": float(dc.params.gas_constant), "gravity": float(dc.params.gravity)}
    path = Path(path)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays, grid_lat=lat, grid_lon=lon, grid_land=land, grid_orography=oro,
             meta=json.dumps(meta))
    tmp.replace(path)
    return meta


def read_checkpoint(path) -> tuple[dict, dict]:
    """(arrays by tree path, meta) of a checkpoint file."""
    with np.load(path) as z:
        arrays = {k[len("state/"):]: z[k] for k in z.files if k.startswith("state/")}
        meta = json.loads(str(z["meta"]))
        meta["lat"], meta["lon"] = z["grid_lat"], z["grid_lon"]
        meta["land"], meta["orography"] = z["grid_land"].astype(bool), z["grid_orography"]
    return arrays, meta


def load_state(path, template, dc, physics=None):
    """The state of a checkpoint in the shape of ``template`` (the new model's initial
    state). Returns (state, needs_startup, model_seconds)."""
    arrays, meta = read_checkpoint(path)
    same = (meta["truncation"] == dc.config.truncation and meta["nlev"] == dc.config.nlev)
    if meta["nlev"] != dc.config.nlev:
        raise ValueError(f"the checkpoint has {meta['nlev']} levels, the model "
                         f"{dc.config.nlev}: only the horizontal resolution may change")
    if same:
        leaves, tree = jax.tree_util.tree_flatten_with_path(template)
        out = []
        for p, v in leaves:
            k = _key(p)
            if k not in arrays:
                raise KeyError(f"{k} is not in the checkpoint (different physics?)")
            a = arrays[k]
            if a.shape != v.shape:
                raise ValueError(f"{k}: checkpoint {a.shape}, model {v.shape}")
            out.append(jnp.asarray(a, v.dtype))
        state = jax.tree_util.tree_unflatten(tree, out)
        if abs(meta["timestep"] - dc.settings.timestep) > 1e-6 * meta["timestep"]:
            step = round(meta["model_seconds"] / dc.settings.timestep)
            prev = state.current
            return state.replace(previous=prev, step=jnp.asarray(step, state.step.dtype)), \
                True, meta["model_seconds"]
        return state, False, meta["model_seconds"]
    return regrid_state(arrays, meta, template, dc, physics), True, meta["model_seconds"]


# ------------------------------------------------------------------ regridding

def _spectral(a_old, trunc_old, trunc_new):
    """Copy coefficients (m, n) from one truncation to another (last axis)."""
    mo, no = spectral_indices(trunc_old)
    mn, nn = spectral_indices(trunc_new)
    index = {(int(m), int(n)): i for i, (m, n) in enumerate(zip(mo, no))}
    out = np.zeros(a_old.shape[:-1] + (mn.size,), a_old.dtype)
    for j, (m, n) in enumerate(zip(mn, nn)):
        i = index.get((int(m), int(n)))
        if i is not None:
            out[..., j] = a_old[..., i]
    return out


def _extend(field, valid, iterations=200):
    """Fill the cells where ``valid`` is False from their valid neighbours (iterated
    nearest-neighbour averaging; periodic in longitude)."""
    f = np.where(valid, field, 0.0).astype(float)
    w = valid.astype(float)
    if not valid.any():
        return np.asarray(field, float)
    filled = valid.copy()
    for _ in range(iterations):
        if filled.all():
            break
        s = np.zeros_like(f)
        c = np.zeros_like(f)
        for shift, axis in ((1, -1), (-1, -1), (1, -2), (-1, -2)):
            if axis == -1:
                fs, ws = np.roll(f * w, shift, axis), np.roll(w, shift, axis)
            else:
                fs = np.zeros_like(f)
                ws = np.zeros_like(f)
                if shift == 1:
                    fs[..., 1:, :], ws[..., 1:, :] = (f * w)[..., :-1, :], w[..., :-1, :]
                else:
                    fs[..., :-1, :], ws[..., :-1, :] = (f * w)[..., 1:, :], w[..., 1:, :]
            s, c = s + fs, c + ws
        new = (~filled) & (c > 0)
        f = np.where(new, s / np.maximum(c, 1e-30), f)
        w = np.where(new, 1.0, w)
        filled = filled | new
    return f


def _interp(field, lat_o, lon_o, lat_n, lon_n):
    """Bilinear interpolation of (..., nlat_o, nlon_o) on a lat/lon grid (rows north to
    south, longitudes 0..360) to a new grid; periodic in longitude, constant beyond the
    outermost rows."""
    lat_o = np.asarray(lat_o, float)
    lon_o = np.asarray(lon_o, float)
    # latitude weights (rows are descending)
    order = np.argsort(lat_o)
    la = lat_o[order]
    f = np.take(field, order, axis=-2)
    jn = np.clip(np.searchsorted(la, lat_n) - 1, 0, la.size - 2)
    t = np.clip((lat_n - la[jn]) / (la[jn + 1] - la[jn]), 0.0, 1.0)
    rows = f[..., jn, :] * (1 - t)[:, None] + f[..., jn + 1, :] * t[:, None]
    # longitude weights (periodic)
    dl = 360.0 / lon_o.size
    x = (np.mod(lon_n - lon_o[0], 360.0)) / dl
    i0 = np.floor(x).astype(int) % lon_o.size
    i1 = (i0 + 1) % lon_o.size
    s = x - np.floor(x)
    return rows[..., i0] * (1 - s) + rows[..., i1] * s


def regrid_state(arrays, meta, template, dc, physics=None):
    """Bring a checkpoint of another truncation onto the model of ``dc``."""
    to, tn = meta["truncation"], int(dc.config.truncation)
    lat_o, lon_o = meta["lat"], meta["lon"]
    lat_n = np.degrees(np.arcsin(np.asarray(dc.tr.mu, float)))
    lon_n = np.degrees(np.asarray(dc.tr.lon, float))
    interp = lambda a: _interp(a, lat_o, lon_o, lat_n, lon_n)  # noqa: E731
    land_o = meta["land"]
    shape_n = (dc.config.nlat, dc.config.nlon)
    smap = getattr(physics, "surface_map", None)
    land_n = smap.land_mask if smap is not None else (
        interp(land_o.astype(float)) >= 0.5)
    oro_n = np.asarray(smap.orography, float) if smap is not None else np.zeros(shape_n)

    cur = template.current
    spec = {}
    for name in ("vorticity", "divergence", "temperature", "log_ps"):
        a = arrays[f"current/{name}"]
        spec[name] = jnp.asarray(_spectral(a, to, tn), getattr(cur, name).dtype)
    # hydrostatic adjustment of ln ps to the new mountains
    lnps_g = np.asarray(dc.tr.spec_to_grid(spec["log_ps"]))
    R, g = meta["gas_constant"], meta["gravity"]
    from exogcm.state import SpectralFields
    f_tmp = SpectralFields(vorticity=spec["vorticity"], divergence=spec["divergence"],
                           temperature=spec["temperature"], log_ps=spec["log_ps"],
                           mean_ps=cur.mean_ps, humidity=None)
    from exogcm.dycore.core import to_grid
    T_low = np.asarray(to_grid(dc, f_tmp).T[-1])
    oro_o_n = interp(meta["orography"])
    lnps_g = lnps_g - g * (oro_n - oro_o_n) / (R * T_low)
    spec["log_ps"] = dc.tr.grid_to_spec(jnp.asarray(lnps_g, T_low.dtype)).astype(cur.log_ps.dtype)
    hum = None
    if cur.humidity is not None and "current/humidity" in arrays:
        q = arrays["current/humidity"]
        if np.iscomplexobj(q):
            hum = jnp.asarray(_spectral(q, to, tn), cur.humidity.dtype)
        else:
            hum = jnp.asarray(np.maximum(interp(q), 0.0), cur.humidity.dtype)
    mean_ps = jnp.asarray(arrays["current/mean_ps"], cur.mean_ps.dtype)
    f = SpectralFields(vorticity=spec["vorticity"], divergence=spec["divergence"],
                       temperature=spec["temperature"], log_ps=spec["log_ps"],
                       mean_ps=mean_ps, humidity=hum)

    surf = template.surface
    if surf is not None:
        new = {}
        for name, v in vars(surf).items():
            key = f"surface/{name}"
            if v is not None and not hasattr(v, "ndim"):
                # a nested state on its own grid (the shallow-water ocean): copied as it is
                # when its shapes match (its grid does not depend on the model resolution)
                leaves, tree = jax.tree_util.tree_flatten_with_path(v)
                got = [arrays.get(f"{key}/{_key(p)}") for p, _ in leaves]
                if all(g is not None and g.shape == lv.shape for g, (_, lv) in zip(got, leaves)):
                    v = jax.tree_util.tree_unflatten(
                        tree, [jnp.asarray(g, lv.dtype) for g, (_, lv) in zip(got, leaves)])
                new[name] = v
                continue
            if v is None or key not in arrays or name in RESET_FIELDS:
                new[name] = v
                continue
            a = np.asarray(arrays[key], float)
            if name in LAND_FIELDS:
                b = interp(_extend(a, np.broadcast_to(land_o, a.shape)))
            elif name in SEA_FIELDS:
                b = interp(_extend(a, np.broadcast_to(~land_o, a.shape)))
            elif name in SPLIT_FIELDS and land_o.any() and (~land_o).any():
                b = np.where(land_n, interp(_extend(a, land_o)), interp(_extend(a, ~land_o)))
            else:
                b = interp(a)
            new[name] = jnp.asarray(b, v.dtype)
        surf = type(surf)(**new)
        surf = _fix_surface(surf, physics, land_n)
    step = round(meta["model_seconds"] / dc.settings.timestep)
    return template.replace(current=f, previous=f, surface=surf,
                            step=jnp.asarray(step, template.step.dtype))


def _fix_surface(surf, physics, land_n):
    """Make the regridded surface consistent with the new masks."""
    vals = dict(vars(surf))
    land = jnp.asarray(land_n)
    li = getattr(physics, "land", None)
    si = getattr(physics, "sea_ice", None)
    if li is not None and vals.get("snow") is not None:
        glacier = jnp.asarray(li.glacier)
        if li.max_snow:
            vals["snow"] = jnp.where(glacier, li.max_snow, vals["snow"])
        vals["soil_T"] = jnp.where(glacier[None], jnp.minimum(vals["soil_T"], 273.16),
                                   vals["soil_T"])
        vals["soil_water"] = jnp.clip(jnp.where(land, vals["soil_water"], 0.0), 0.0,
                                      jnp.asarray(li.field_capacity))
    if si is not None and vals.get("sea_ice") is not None:
        ocean = jnp.asarray(si.mask)
        vals["sea_ice"] = jnp.where(ocean, jnp.maximum(vals["sea_ice"], 0.0), 0.0)
        vals["sst"] = jnp.where(ocean, jnp.maximum(vals["sst"], si.freezing_point), vals["sst"])
        covered = ocean & (vals["sea_ice"] >= si.min_thickness)
        vals["Ts"] = jnp.where(ocean & ~covered, vals["sst"], vals["Ts"])
        if li is None:
            vals["snow"] = jnp.where(ocean, jnp.maximum(vals["snow"], 0.0), 0.0)
        else:
            vals["snow"] = jnp.where(land | ocean, jnp.maximum(vals["snow"], 0.0), 0.0)
            vals["snow"] = jnp.where(ocean & ~covered, 0.0, vals["snow"])
    return type(surf)(**vals)
