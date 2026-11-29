"""Coupling of the shallow-water ocean (sw_ocean.py, on its own latitude-longitude grid) to
the atmosphere and the sea ice (on the model's Gaussian grid).

Per model step (dt):

1. the sea ice / mixed-layer step of the atmosphere grid runs as before, with the mixed
   layer's heat capacity of the ocean's top layer (rho c h_1, regridded); the heat the mixed
   layer gained, Q = C (T_new - T_old) / dt [W m-2] (what did not go into ice), is the ocean's
   surface heat flux;
2. Q and the wind stress that reaches the water are interpolated to the ocean grid (bilinear;
   values over land are first extended from the sea, and Q is corrected by a uniform offset
   so that the ocean gets exactly the heat the atmosphere grid gave). Sea ice shields the
   water from the wind (planet_physics: the stress falls off with the ice thickness, SeaIce.
   stress_depth), and under thick ice the top layer rubs against the ice base (``lid``);
3. the ocean steps (its own substeps), returning its new top-layer temperature and the
   frazil heat where it froze;
4. back on the atmosphere grid: the sea temperature is the area-weighted mean of the ocean
   cells inside each model cell; the frazil heat becomes sea ice there.

Where the model grid is finer than the ocean's, a model cell with no ocean cell centre
inside takes the ocean cell under its own centre. Model cells outside the ocean (beyond its
+-max_lat walls, seas not connected to the main ocean) keep the still slab.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from exogcm.physics import sw_ocean as sw


@dataclass(frozen=True, eq=False)
class SWCoupler:
    grid: sw.SWGrid
    params: sw.SWParams
    n_sub: int                       # ocean substeps per model step
    atm_lat: np.ndarray              # (nlat,) deg, model rows (north to south)
    atm_lon: np.ndarray              # (nlon,) deg, 0..360
    atm_ocean: np.ndarray            # (nlat, nlon) bool, sea cells of the model
    cell_index: np.ndarray           # (nlat_o, nlon_o) int, flat model cell of each ocean cell
    weight: np.ndarray               # (nlat_o, nlon_o) area of each ocean sea cell [m2]
    coverage: np.ndarray             # (nlat, nlon) ocean area in each model cell [m2]
    covered: np.ndarray              # (nlat, nlon) bool, model sea cells the ocean covers
    atm_area: np.ndarray             # (nlat, nlon) model cell areas [m2]
    interp: dict                     # bilinear weights model grid -> ocean cell centres
    extension: np.ndarray            # flat index of the nearest sea cell of each model cell
    sample: np.ndarray               # (nlat, nlon) flat ocean cell under each model cell centre
    sampled: np.ndarray              # (nlat, nlon) bool: model cells taking the ocean by sampling
    min_depth: float = 10.0          # m, the mixed layer seen by the sea ice: at least
    max_depth: float = 300.0         # m, ... at most
    lid_drag: float = 2.5e-3         # quadratic drag of the water against the base of thick ice

    @staticmethod
    def build(params: sw.SWParams, res_deg: float, max_lat: float, sea_o: np.ndarray,
              atm_lat, atm_lon, atm_lat_edges, atm_ocean, dt: float, atm_area,
              min_basin_cells: int | None = None):
        g = sw.SWGrid.build(res_deg, max_lat, sea_o, params, min_basin_cells=min_basin_cells)
        n_sub = max(1, int(np.ceil(dt / sw.max_dt(g, params) - 1e-9)))
        lat_o = np.degrees(g.latc)
        lon_o = np.mod(np.degrees(g.lonc), 360.0)
        # model cell containing each ocean cell centre (rows north to south)
        e = np.asarray(atm_lat_edges, float)                      # (nlat+1,) north to south
        j = np.clip(np.searchsorted(-e[1:-1], -lat_o, side="right"), 0, e.size - 2)
        nlon = len(atm_lon)
        dl = 360.0 / nlon
        i = np.floor(np.mod(lon_o + 0.5 * dl, 360.0) / dl).astype(int) % nlon
        idx = j[:, None] * nlon + i[None, :]
        w = np.where(g.sea, g.area, 0.0)
        cov = np.bincount(idx.ravel(), weights=w.ravel(), minlength=len(atm_lat) * nlon)
        cov = cov.reshape(len(atm_lat), nlon)
        atm_lat = np.asarray(atm_lat, float)
        atm_lon = np.asarray(atm_lon, float)
        # a model grid finer than the ocean's: cells with no ocean cell centre inside take
        # the ocean cell their own centre lies in (if that is sea)
        dlat_o = lat_o[1] - lat_o[0]
        jo = np.clip(np.round((atm_lat - lat_o[0]) / dlat_o).astype(int), 0, lat_o.size - 1)
        io = np.round(np.mod(atm_lon - lon_o[0], 360.0) / (360.0 / lon_o.size)).astype(int) % lon_o.size
        inside = np.abs(atm_lat) <= max_lat
        sample = jo[:, None] * lon_o.size + io[None, :]
        sampled = (cov <= 0) & inside[:, None] & g.sea[jo][:, io] & np.asarray(atm_ocean, bool)
        covered = ((cov > 0) | sampled) & np.asarray(atm_ocean, bool)
        return SWCoupler(g, params, n_sub, atm_lat, atm_lon, np.asarray(atm_ocean, bool), idx, w,
                         cov, covered, np.asarray(atm_area, float),
                         _bilinear(atm_lat, atm_lon, lat_o, lon_o),
                         _extension(np.asarray(atm_ocean, bool)), sample, sampled)

    # ------------------------------------------------------------ regridding

    def to_ocean(self, field_atm, sea_only=True):
        """A model-grid field (nlat, nlon) to the ocean cell centres (nlat_o, nlon_o)
        (bilinear; with ``sea_only`` the land cells are first filled from the sea)."""
        W = self.interp
        x = jnp.asarray(field_atm)
        if sea_only and len(self.extension):
            # land cells take the value of their nearest sea cell (one gather)
            x = x.ravel()[jnp.asarray(self.extension)].reshape(x.shape)
        rows = x[W["j0"], :] * W["t0"] + x[W["j1"], :] * W["t1"]
        return rows[:, W["i0"]] * W["s0"] + rows[:, W["i1"]] * W["s1"]

    def to_atmosphere(self, field_o):
        """Area-weighted mean of ocean sea cells in each model cell (nlat, nlon); zero where
        the ocean does not cover the cell."""
        w = jnp.asarray(self.weight, field_o.dtype)
        idx = jnp.asarray(self.cell_index.ravel())
        n = self.coverage.size
        s = jnp.zeros(n, field_o.dtype).at[idx].add((field_o * w).ravel())
        cov = jnp.asarray(self.coverage.ravel(), field_o.dtype)
        mean = (s / jnp.maximum(cov, 1e-30)).reshape(self.coverage.shape)
        if not self.sampled.any():
            return mean
        point = field_o.ravel()[jnp.asarray(self.sample)]            # the cell under the centre
        return jnp.where(jnp.asarray(self.sampled), point, mean)

    # ------------------------------------------------------------ the coupled step

    def mixed_layer_capacity(self, s: sw.SWState, fallback):
        """rho c h_1 of the ocean on the model grid (clipped), the slab's elsewhere."""
        p = self.params
        h1 = jnp.clip(self.to_atmosphere(s.h[0]), self.min_depth, self.max_depth)
        return jnp.where(jnp.asarray(self.covered), p.rho0 * p.cp * h1, fallback)

    def step(self, s: sw.SWState, taux_atm, tauy_atm, Q_atm, dt: float, budget: bool = False,
             lid=None):
        """Ocean step forced from the model grid. Q_atm [W m-2] on the model's sea cells (the
        mixed layer's heat gain); taux_atm, tauy_atm [N m-2]: the stress that reaches the
        water. ``lid`` (model grid, 0..1): the share of thick, resting ice above, whose base
        brakes the top layer (quadratic drag, coefficient ``lid_drag``; ice-shelf cavities:
        Holland and Jenkins 1999, 1.5e-3 to 2.5e-3). Returns (state, top-layer temperature
        and frazil heat [J m-2] on the model grid); with ``budget`` also the ocean's own
        budget of the step: (volume [m3] and heat [J] exchanged with the abyss, surface heat
        [J])."""
        taux = self.to_ocean(taux_atm)
        tauy = self.to_ocean(tauy_atm)
        if lid is not None:
            p = self.params
            uc = 0.5 * (s.u[0] + jnp.roll(s.u[0], 1, -1))                 # at the cell centres
            vc = 0.5 * (s.v[0][1:] + s.v[0][:-1])
            h1 = jnp.maximum(s.h[0], 1.0)
            rate = self.lid_drag * jnp.sqrt(uc**2 + vc**2) / h1           # 1/s
            # in a form that cannot reverse the flow within the step
            k = p.rho0 * h1 * rate / (1.0 + dt * rate) * jnp.clip(self.to_ocean(lid), 0.0, 1.0)
            taux, tauy = taux - k * uc, tauy - k * vc
        Qo = self.to_ocean(Q_atm)
        # the ocean gets exactly the heat of the covered model cells
        cov = jnp.asarray(self.covered)
        A = jnp.asarray(self.atm_area, Q_atm.dtype)
        want = (jnp.where(cov, Q_atm, 0.0) * A).sum()
        wo = jnp.asarray(self.weight, Q_atm.dtype)
        got = (Qo * wo).sum()
        Qo = Qo + (want - got) / jnp.maximum(wo.sum(), 1.0)
        s, frazil, bud = sw.step(s, taux, tauy, Qo, dt, self.grid, self.params, self.n_sub)
        out = (s, self.to_atmosphere(s.T[0]), self.to_atmosphere(frazil))
        return out + (bud,) if budget else out


def _bilinear(atm_lat, atm_lon, lat_o, lon_o):
    """Static bilinear weights from the model grid (rows in any order, periodic longitudes
    starting at atm_lon[0]) to points (lat_o, lon_o) [deg]."""
    order = np.argsort(atm_lat)
    las = atm_lat[order]
    jn = np.clip(np.searchsorted(las, lat_o) - 1, 0, las.size - 2)
    t = np.clip((lat_o - las[jn]) / (las[jn + 1] - las[jn]), 0.0, 1.0)
    dl = 360.0 / atm_lon.size
    x = np.mod(lon_o - atm_lon[0], 360.0) / dl
    i0 = np.floor(x).astype(int) % atm_lon.size
    sfrac = x - np.floor(x)
    return {"j0": order[jn], "j1": order[jn + 1], "t0": (1 - t)[:, None], "t1": t[:, None],
            "i0": i0, "i1": (i0 + 1) % atm_lon.size, "s0": (1 - sfrac)[None, :],
            "s1": sfrac[None, :]}


def _extension(sea):
    """For every model cell the flat index of the nearest sea cell (itself if sea; grid
    distance, longitudes periodic), or an empty array if there is no sea."""
    from scipy import ndimage
    if not sea.any():
        return np.zeros(0, int)
    nlat, nlon = sea.shape
    wide = np.concatenate([sea, sea, sea], axis=1)                 # periodic in longitude
    _, (jj, ii) = ndimage.distance_transform_edt(~wide, return_indices=True)
    jj, ii = jj[:, nlon:2 * nlon], np.mod(ii[:, nlon:2 * nlon], nlon)
    return (jj * nlon + ii).ravel()


def ocean_sea_mask(res_deg: float, max_lat: float, smap, atm_lat, atm_lon, data_dir=None,
                   m: dict | None = None):
    """The sea mask on the ocean grid (rows south to north, lon from -180): from the full
    elevation map where there is one (an imported map: sea where the cell is mostly below sea
    level), else the model's land mask (nearest cell)."""
    nlat, nlon = int(round(2 * max_lat / res_deg)), int(round(360 / res_deg))
    latc = -max_lat + res_deg * (np.arange(nlat) + 0.5)
    lonc = -180 + res_deg * (np.arange(nlon) + 0.5)
    src = None if m is None else m.get("source")
    if src and not str(src).startswith("plasim:"):
        from pathlib import Path
        from exogcm.planets.builder import maps_dir
        from exogcm.planets.surface_map import read_elevation
        path = Path(src)
        if not path.is_absolute():
            path = maps_dir(data_dir) / (src if src.endswith(".npz") else src + ".npz")
        elev = read_elevation(path)
        z = np.asarray(elev.z, float)
        ny, nx = z.shape
        lat_p = 90.0 - (np.arange(ny) + 0.5) * 180.0 / ny
        lon_p = elev.lon_start + (np.arange(nx) + 0.5) * 360.0 / nx
        sea_p = (z < smap.sea_level).astype(float)
        # area mean over the pixels of each ocean cell (box average)
        out = np.zeros((nlat, nlon))
        for a, la in enumerate(latc):
            r0 = int(np.clip((90.0 - (la + 0.5 * res_deg)) / 180.0 * ny, 0, ny - 1))
            r1 = int(np.clip((90.0 - (la - 0.5 * res_deg)) / 180.0 * ny, r0 + 1, ny))
            band = sea_p[r0:r1].mean(axis=0)                           # (nx,)
            x = np.mod(lon_p - lonc[0] + 0.5 * res_deg, 360.0)
            col = np.floor(x / res_deg).astype(int) % nlon
            out[a] = np.bincount(col, weights=band, minlength=nlon) / \
                np.maximum(np.bincount(col, minlength=nlon), 1)
        return out >= 0.5
    # nearest model cell
    land = smap.land_mask if smap is not None else np.zeros((len(atm_lat), len(atm_lon)), bool)
    la = np.asarray(atm_lat)
    j = np.abs(la[None, :] - latc[:, None]).argmin(axis=1)
    lo = np.asarray(atm_lon)
    d = np.abs(((lo[None, :] - np.mod(lonc, 360.0)[:, None]) + 180.0) % 360.0 - 180.0)
    i = d.argmin(axis=1)
    return ~land[j][:, i]
