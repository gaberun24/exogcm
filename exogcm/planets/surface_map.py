"""Planet surface maps: topography, land and sea, ocean depth (the "maps" step after M5).

A map starts from an **elevation field** on a regular latitude-longitude grid (rows from
the north pole to the south pole, columns eastward from ``lon_start`` degrees), in metres
above an arbitrary datum, including the sea floor. A **sea level** turns it into land and
ocean: given directly (``sea_level_m``), as the ocean's share of the surface
(``ocean_fraction``), or as the amount of water, a global-equivalent layer depth
(``water_layer_m``: the ocean volume divided by the planet's surface area).

On the model's Gaussian grid every cell gets (:func:`regrid`)

* the land fraction (pixels above sea level, area-weighted), and the cell is land where it
  is at least one half (``SurfaceMap.land_mask``; the physics is per cell, as in PlaSim);
* the orography, the cell mean of the surface height above sea level (the sea surface
  counts as 0), smoothed spectrally (Lander-Hoskins filter, f(N) = 0.1 by default) so that
  the truncated spectral mountains do not ring over the oceans;
* the mean ocean depth of the ocean part (0 where there is no ocean).

Cells are bounded by latitudes whose sines differ by the Gaussian weights (the cell areas
are the model's quadrature weights) and by meridians halfway between the grid longitudes.

Readers (:func:`read_elevation`): NumPy ``.npy``/``.npz`` (array ``elevation`` [m],
optional ``lon_start``), 8- or 16-bit grayscale PNG with the heights of the darkest and
brightest value (Pillow), and PlaSim/ExoPlaSim surface files (``*_surf_0129.sra``: surface
geopotential; with ``*_surf_0172.sra``: land mask) on the model's own grid
(:func:`read_plasim`). tools/import_map.py imports a map from the command line.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GRAVITY_EARTH = 9.80665
MAX_STORED = (1024, 2048)          # rows, columns kept of an imported elevation field


@dataclass(frozen=True, eq=False)
class Elevation:
    """An elevation field [m] on a regular grid, rows north to south."""
    z: np.ndarray                  # (ny, nx)
    lon_start: float = -180.0      # western edge of the first column [deg]
    name: str = ""

    @property
    def lat_centres(self) -> np.ndarray:
        ny = self.z.shape[0]
        return 90.0 - (np.arange(ny) + 0.5) * 180.0 / ny

    @property
    def lon_centres(self) -> np.ndarray:
        nx = self.z.shape[1]
        return self.lon_start + (np.arange(nx) + 0.5) * 360.0 / nx

    def area_weights(self) -> np.ndarray:
        """Area of each pixel as a fraction of the sphere, (ny, nx)."""
        ny, nx = self.z.shape
        edges = np.radians(90.0 - np.arange(ny + 1) * 180.0 / ny)
        band = 0.5 * (np.sin(edges[:-1]) - np.sin(edges[1:]))       # sums to 1
        return np.repeat(band[:, None] / nx, nx, axis=1)

    def coarsened(self, max_shape=MAX_STORED) -> "Elevation":
        """Block-mean to at most max_shape (integer factors), for storage."""
        z = self.z
        fy = max(1, int(np.ceil(z.shape[0] / max_shape[0])))
        fx = max(1, int(np.ceil(z.shape[1] / max_shape[1])))
        while z.shape[0] % fy:
            fy += 1
        while z.shape[1] % fx:
            fx += 1
        if fy == 1 and fx == 1:
            return self
        zc = z.reshape(z.shape[0] // fy, fy, z.shape[1] // fx, fx).mean(axis=(1, 3))
        return Elevation(z=zc, lon_start=self.lon_start, name=self.name)

    # ------------------------------------------------------------ sea level

    def ocean_fraction(self, sea_level: float) -> float:
        return float((self.area_weights() * (self.z < sea_level)).sum())

    def water_layer(self, sea_level: float) -> float:
        """Ocean volume / planet area [m] for a sea level."""
        return float((self.area_weights() * np.maximum(sea_level - self.z, 0.0)).sum())

    def sea_level_for(self, sea_level_m=None, ocean_fraction=None, water_layer_m=None) -> float:
        """The sea level [m] from exactly one of the three ways of giving it."""
        given = [x is not None for x in (sea_level_m, ocean_fraction, water_layer_m)]
        if sum(given) != 1:
            raise ValueError("give exactly one of sea_level_m, ocean_fraction, water_layer_m")
        if sea_level_m is not None:
            return float(sea_level_m)
        w = self.area_weights().ravel()
        z = self.z.ravel()
        if ocean_fraction is not None:
            f = float(ocean_fraction)
            if not 0.0 <= f <= 1.0:
                raise ValueError("ocean_fraction must be in [0, 1]")
            order = np.argsort(z)
            cum = np.cumsum(w[order])
            if f <= 0.0:
                return float(z.min())
            if f >= 1.0:
                return float(z.max()) + 1.0
            zs = z[order]
            i = min(int(np.searchsorted(cum, f)), z.size - 2)   # pixels 0..i: ocean
            lo, hi = zs[i], zs[i + 1]
            return float(0.5 * (lo + hi) if hi > lo else np.nextafter(lo, np.inf))
        v = float(water_layer_m)
        if v < 0:
            raise ValueError("water_layer_m must not be negative")
        lo, hi = float(z.min()), float(z.max()) + v + 1.0
        for _ in range(80):                                   # bisection on a monotone volume
            mid = 0.5 * (lo + hi)
            if (w * np.maximum(mid - z, 0.0)).sum() < v:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def hypsometry(self, n: int = 21) -> dict:
        """Elevation quantiles by area (for the GUI's sea-level slider)."""
        w = self.area_weights().ravel()
        z = self.z.ravel()
        order = np.argsort(z)
        cum = np.cumsum(w[order])
        qs = np.linspace(0.0, 1.0, n)
        return {"fraction_below": [float(q) for q in qs],
                "elevation_m": [float(z[order][min(int(np.searchsorted(cum, q)), z.size - 1)])
                                for q in qs],
                "min_m": float(z.min()), "max_m": float(z.max())}


@dataclass(frozen=True, eq=False)
class SurfaceMap:
    """A planet's surface on the model grid (nlat, nlon), rows north to south, longitudes
    as the model's (0, 360/nlon, ...)."""
    orography: np.ndarray          # surface height above sea level [m], cell mean, smoothed
    land: np.ndarray               # land fraction [0..1]
    ocean_depth: np.ndarray        # mean depth of the ocean part [m] (0: no ocean)
    sea_level: float = 0.0         # [m] on the source's datum
    source: str = ""
    # optional land surface types (PlaSim's Earth files): glaciers (True on land), soil
    # water field capacity [kg m-2] and snow-free land albedo (annual mean)
    glacier: np.ndarray | None = None
    field_capacity: np.ndarray | None = None
    land_albedo: np.ndarray | None = None
    roughness: np.ndarray | None = None        # land roughness length [m] (PlaSim code 173)

    @property
    def land_mask(self) -> np.ndarray:
        return self.land >= 0.5

    def land_fraction(self, weights) -> float:
        w = np.asarray(weights, float)
        return float((self.land_mask.mean(axis=1) * w).sum() / w.sum())

    def save(self, path):
        extra = {k: getattr(self, k) for k in ("glacier", "field_capacity", "land_albedo",
                                               "roughness")
                 if getattr(self, k) is not None}
        np.savez_compressed(path, orography=self.orography, land=self.land,
                            ocean_depth=self.ocean_depth, sea_level=self.sea_level,
                            source=self.source, **extra)


# ------------------------------------------------------------------- readers

def read_elevation(path, min_m: float | None = None, max_m: float | None = None,
                   lon_start: float | None = None) -> Elevation:
    """Read an elevation field from .npy, .npz or a grayscale PNG (heights min_m..max_m)."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".npy":
        z = np.load(path)
        ls = -180.0
    elif suf == ".npz":
        with np.load(path) as f:
            key = "elevation" if "elevation" in f else list(f.keys())[0]
            z = f[key]
            ls = float(f["lon_start"]) if "lon_start" in f else -180.0
    elif suf == ".png":
        if min_m is None or max_m is None:
            raise ValueError("a PNG elevation map needs min_m and max_m (heights of 0 and of the "
                             "brightest value)")
        from PIL import Image
        im = Image.open(path)
        a = np.asarray(im)
        if a.ndim == 3:
            a = a[..., :3].mean(-1)
        top = 65535.0 if (im.mode.startswith("I") or a.dtype == np.uint16
                          or a.max() > 255) else 255.0
        z = float(min_m) + (a.astype(np.float64) / top) * (float(max_m) - float(min_m))
        ls = -180.0
    else:
        raise ValueError(f"unknown elevation file type {suf!r} (.npy, .npz or .png)")
    z = np.asarray(z, float)
    if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 2:
        raise ValueError("the elevation must be a 2-D array (latitude x longitude)")
    if not np.all(np.isfinite(z)):
        raise ValueError("the elevation contains NaN or infinite values")
    return Elevation(z=z, lon_start=ls if lon_start is None else float(lon_start),
                     name=path.stem)


def _read_sra_records(path) -> list[np.ndarray]:
    """All records of a PlaSim .sra file (8 integer header words, then nlon * nlat values)."""
    words = Path(path).read_text().split()
    out, i = [], 0
    while i + 8 <= len(words):
        head = [int(x) for x in words[i:i + 8]]
        nlon, nlat = head[4], head[5]
        n = nlon * nlat
        out.append(np.array(words[i + 8:i + 8 + n], float).reshape(nlat, nlon))
        i += 8 + n
    return out


def _read_sra(path):
    return _read_sra_records(path)[0]


def read_plasim(orography_sra, mask_sra=None, gravity: float = GRAVITY_EARTH,
                source: str = "", glacier_sra=None, capacity_sra=None,
                albedo_sra=None, roughness_sra=None) -> SurfaceMap:
    """PlaSim/ExoPlaSim surface files on the model grid: code 129 (surface geopotential
    [m2 s-2]) and optionally 172 (land-sea mask), 232 (glacier fraction; > 0.5 on land is
    a glacier), 229 (soil water field capacity [m]), 174 (background albedo, monthly:
    the annual mean on land is used) and 173 (roughness length [m]); no ocean depth."""
    phi = _read_sra(orography_sra)
    oro = phi / gravity
    land = (_read_sra(mask_sra) > 0.5).astype(float) if mask_sra is not None \
        else (oro > 0).astype(float)
    is_land = land >= 0.5
    glacier = (_read_sra(glacier_sra) > 0.5) & is_land if glacier_sra is not None else None
    cap = 1000.0 * _read_sra(capacity_sra) if capacity_sra is not None else None
    alb = None
    if albedo_sra is not None:
        recs = _read_sra_records(albedo_sra)
        alb = np.mean(recs[1:13] if len(recs) >= 13 else recs, axis=0)
    z0 = _read_sra(roughness_sra) if roughness_sra is not None else None
    return SurfaceMap(orography=oro, land=land, ocean_depth=np.zeros_like(oro),
                      sea_level=0.0, source=source or Path(orography_sra).name,
                      glacier=glacier, field_capacity=cap, land_albedo=alb, roughness=z0)


# ------------------------------------------------------------------ regrid

def model_cells(mu, weights, nlon: int):
    """Latitude edges [deg] (nlat+1, north to south) with cell areas = Gaussian weights, and
    longitude edges [deg] (nlon+1) halfway between the grid longitudes 0, 360/nlon, ..."""
    w = np.asarray(weights, float)
    w = 2.0 * w / w.sum()
    s = np.concatenate([[1.0], 1.0 - np.cumsum(w)])
    s[-1] = -1.0
    lat_e = np.degrees(np.arcsin(np.clip(s, -1.0, 1.0)))
    dl = 360.0 / nlon
    lon_e = (np.arange(nlon + 1) - 0.5) * dl
    return lat_e, lon_e


def _cell_index(elev: Elevation, lat_e, nlon):
    """Model cell (row, column) of every pixel centre."""
    lat = elev.lat_centres
    row = np.clip(np.searchsorted(-lat_e[1:-1], -lat, side="right"), 0, lat_e.size - 2)
    lon = np.mod(elev.lon_centres + 180.0 / nlon, 360.0)          # shift: cell 0 from -dl/2
    col = np.minimum((lon / (360.0 / nlon)).astype(int), nlon - 1)
    return row, col


def lander_hoskins(n, truncation: int, f_at_n: float = 0.1) -> np.ndarray:
    """Lander-Hoskins (1997) factors exp(-(n(n+1)/(n0(n0+1)))^2), n0 such that
    f(truncation) = f_at_n."""
    n = np.asarray(n, float)
    N = float(truncation)
    k = np.sqrt(-np.log(f_at_n))                       # (N(N+1) / n0(n0+1))^2 = -ln f
    n0n0 = N * (N + 1.0) / k
    return np.exp(-(n * (n + 1.0) / n0n0) ** 2)


def regrid(elev: Elevation, sea_level: float, mu, weights, nlon: int,
           smooth=None) -> SurfaceMap:
    """Area-weighted averages of an elevation field on the model grid (see the module
    docstring). ``smooth`` is an optional callable applied to the orography (grid ->
    grid), e.g. a spectral filter (:func:`spectral_smoother`)."""
    nlat = np.asarray(mu).size
    lat_e, _ = model_cells(mu, weights, nlon)
    row, col = _cell_index(elev, lat_e, nlon)
    a = elev.area_weights()
    R = np.repeat(row[:, None], elev.z.shape[1], axis=1)
    C = np.repeat(col[None, :], elev.z.shape[0], axis=0)
    idx = (R * nlon + C).ravel()
    z = elev.z.ravel()
    w = a.ravel()
    size = nlat * nlon
    land_px = z >= sea_level
    area = np.bincount(idx, w, size)
    land_area = np.bincount(idx, w * land_px, size)
    height = np.bincount(idx, w * np.maximum(z - sea_level, 0.0), size)
    depth = np.bincount(idx, w * np.maximum(sea_level - z, 0.0), size)
    if np.any(area <= 0):
        raise ValueError("the elevation map is too coarse for this model grid "
                         "(some model cells contain no pixel centre)")
    land = (land_area / area).reshape(nlat, nlon)
    oro = (height / area).reshape(nlat, nlon)
    ocean_area = area - land_area
    ocean_depth = np.where(ocean_area > 0, depth / np.where(ocean_area > 0, ocean_area, 1.0), 0.0)
    if smooth is not None:
        oro = np.asarray(smooth(oro))
    return SurfaceMap(orography=oro, land=land, ocean_depth=ocean_depth.reshape(nlat, nlon),
                      sea_level=float(sea_level), source=elev.name)


def spectral_smoother(tr, truncation: int, f_at_n: float | None = 0.1):
    """Grid -> spectral (truncation) -> Lander-Hoskins filter -> grid. f_at_n None: only
    the truncation."""
    import jax.numpy as jnp
    fac = None if f_at_n is None else jnp.asarray(lander_hoskins(np.asarray(tr.n), truncation,
                                                                 f_at_n))

    def smooth(grid):
        sp = tr.grid_to_spec(jnp.asarray(grid))
        if fac is not None:
            sp = sp * fac
        return np.asarray(tr.spec_to_grid(sp))
    return smooth


# ------------------------------------------------------------- map storage

def save_elevation(elev: Elevation, path, meta: dict | None = None):
    """Store an imported elevation field (coarsened to MAX_STORED) as .npz."""
    e = elev.coarsened()
    np.savez_compressed(path, elevation=e.z.astype(np.float32), lon_start=e.lon_start,
                        meta=json.dumps(meta or {}))
    return e
