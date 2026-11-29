"""Numbers of a tidally locked ocean-planet run (e.g. the THAI Hab 1 preset), by distance
from the substellar point: surface temperature, sea ice and its trend, sea-glacier speed,
snow, the ocean's speeds and the heat its currents carry out of the open sea.

    python tools/eyeball_numbers.py runs/<id> [--last 12]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ZONES = ((0, 30), (30, 50), (50, 70), (70, 90), (90, 130), (130, 180))
YEAR = 3.15576e7


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--last", type=int, default=12, help="outputs averaged at the end")
    a = ap.parse_args(argv)
    run = Path(a.run)
    meta = json.loads((run / "meta.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    cfg = cfg.get("config", cfg)
    sub = float(cfg["orbit"].get("substellar_lon", 0.0))
    R = float(cfg["planet"]["radius_km"]) * 1e3
    lat, lon = np.asarray(meta["lat_deg"]), np.asarray(meta["lon_deg"])
    w = np.cos(np.radians(lat))[:, None] * np.ones((1, lon.size))
    ang = np.degrees(np.arccos(np.clip(np.cos(np.radians(lat))[:, None]
                                       * np.cos(np.radians(lon - sub))[None, :], -1, 1)))
    snaps = sorted((run / "snapshots").glob("snap_*.npz"))
    n = min(a.last, len(snaps))

    def mean(files, keys):
        out = {}
        for k in keys:
            arrs = []
            for f in files:
                with np.load(f) as z:
                    if k in z:
                        arrs.append(np.asarray(z[k], float))
            if arrs:
                out[k] = np.mean(arrs, axis=0)
        return out

    keys = ["surface_Ts", "surface_sea_ice", "surface_snow", "map_sea_glacier_speed",
            "ocean_u", "ocean_v", "ocean_h", "ocean_T", "map_cloud_total"]
    end = mean(snaps[-n:], keys)
    first = mean(snaps[:1], ["surface_sea_ice"])
    with np.load(snaps[-n]) as z0, np.load(snaps[-1]) as z1:
        years = (float(z1["time_s"]) - float(z0["time_s"])) / YEAR
        dice = (np.asarray(z1["surface_sea_ice"], float) - np.asarray(z0["surface_sea_ice"], float)) / max(years, 1e-9)
        t_end = float(z1["time_s"]) / YEAR
    zone = lambda x, m: float((x * w)[m].sum() / w[m].sum())  # noqa: E731
    print(f"{run.name}: mean of the last {n} outputs, run length {t_end:.1f} Earth years")
    print(" deg from the star   Ts [K]   sea ice [m]  (at start)  trend [m/yr]  snow [mm]  glacier [m/yr]  cloud")
    for a0, a1 in ZONES:
        m = (ang >= a0) & (ang < a1)
        print(f"   {a0:3d} - {a1:3d}       {zone(end['surface_Ts'], m):7.1f}   {zone(end['surface_sea_ice'], m):9.1f}"
              f"   {zone(first['surface_sea_ice'], m):9.1f}   {zone(dice, m):+10.2f}   {zone(end.get('surface_snow', 0 * w), m):8.1f}"
              f"   {zone(end.get('map_sea_glacier_speed', 0 * w), m):11.0f}   {zone(end.get('map_cloud_total', 0 * w), m):6.2f}")
    ice = end["surface_sea_ice"]
    open_ = ice < 0.1
    frac = float((w * open_).sum() / w.sum())
    print(f"open sea: {100 * frac:.1f}% of the sphere, equivalent radius {np.degrees(np.arccos(1 - 2 * frac)):.1f} deg; "
          f"warmest sea {end['surface_Ts'][open_].max() - 273.15:.1f} C" if open_.any() else "no open sea")
    if "ocean_u" not in end:
        return
    sz = np.load(run / "surface.npz")
    olat, olon, sea = np.asarray(sz["ocean_lat"]), np.asarray(sz["ocean_lon"]), np.asarray(sz["ocean_sea"]) > 0.5
    u, v, h, T = end["ocean_u"], end["ocean_v"], end["ocean_h"], end["ocean_T"]
    uc, vc = 0.5 * (u + np.roll(u, 1, -1)), 0.5 * (v[:, 1:] + v[:, :-1])
    for k in range(T.shape[0]):
        sp = np.hypot(uc[k], vc[k])[sea]
        print(f"ocean layer {k + 1}: speed median {100 * np.median(sp):.1f} cm/s, 90% {100 * np.percentile(sp, 90):.1f}, "
              f"max {100 * sp.max():.0f} cm/s; thickness {h[k][sea].min():.0f}-{h[k][sea].max():.0f} m; "
              f"T {T[k][sea].min() - 273.15:.1f}..{T[k][sea].max() - 273.15:.1f} C")
    # heat carried out of the region within an angle of the substellar point by the currents
    # (relative to the abyss temperature; faces of the ocean's C grid: u east, v south)
    sw = cfg.get("ocean", {}).get("sw", {})
    T_ab, rho_cp = float(sw.get("T_abyss", 275.0)), 1025.0 * 3990.0
    res = np.radians(abs(olat[1] - olat[0]))
    dy = R * res
    lat_v = np.radians(np.concatenate([[olat[0] - np.degrees(res) / 2], olat + np.degrees(res) / 2]))
    dxv = (R * np.cos(lat_v) * res)[:, None]
    hx, Tx = 0.5 * (h + np.roll(h, -1, -1)), 0.5 * (T + np.roll(T, -1, -1))        # east faces
    Fx = (rho_cp * u * hx * (Tx - T_ab) * dy).sum(0)
    hy = np.zeros_like(v); Ty = np.zeros_like(v)
    hy[:, 1:-1], Ty[:, 1:-1] = 0.5 * (h[:, 1:] + h[:, :-1]), 0.5 * (T[:, 1:] + T[:, :-1])
    Fy = (rho_cp * v * hy * (Ty - T_ab) * dxv).sum(0)                               # south faces
    out = Fx - np.roll(Fx, 1, -1) + Fy[1:] - Fy[:-1]                                 # W leaving each cell
    oang = np.degrees(np.arccos(np.clip(np.cos(np.radians(olat))[:, None]
                                        * np.cos(np.radians(olon - sub))[None, :], -1, 1)))
    area = (R**2 * res * res * np.cos(np.radians(olat)))[:, None] * np.ones((1, olon.size))
    for a1 in (30, 50, 70, 90):
        m = (oang < a1) & sea
        print(f"ocean heat leaving the cap within {a1} deg: {out[m].sum() / 1e15:+.3f} PW "
              f"= {out[m].sum() / area[m].sum():+.1f} W/m2 of the cap")


if __name__ == "__main__":
    main()
