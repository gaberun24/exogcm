"""Figure of a tidally locked ocean planet run (e.g. the THAI Hab 1 preset): surface
temperature, sea ice and the open "pupil", clouds, the shallow-water ocean's currents in both
layers, the sea-glacier flow, and the pupil's size through the run (Hungarian labels).
Needs matplotlib (Mac venv).

    python tools/eyeball_figure.py runs/<id> out.png [--last 3]

Maps are centred on the substellar point (from the run's config); the last ``--last``
outputs are averaged (default: the last 10% of the run).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--last", type=int, default=None)
    ap.add_argument("--title", default=None)
    a = ap.parse_args(argv)
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(a.run)
    meta = json.loads((run / "meta.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    cfg = cfg.get("config", cfg)
    sub = float(cfg["orbit"].get("substellar_lon", 0.0))
    lat = np.asarray(meta["lat_deg"])
    lon = np.asarray(meta["lon_deg"])
    sz = np.load(run / "surface.npz")
    land = sz["land"] > 0.5
    snaps = sorted((run / "snapshots").glob("snap_*.npz"))
    last = a.last or max(1, len(snaps) // 10)
    pick = snaps[-last:]
    keys = ["surface_Ts", "surface_sea_ice", "map_cloud_total", "map_sea_glacier_speed",
            "ocean_u", "ocean_v", "ocean_T", "ocean_h"]
    m = {}
    for k in keys:
        arrs = []
        for f in pick:
            with np.load(f) as z:
                if k in z:
                    arrs.append(np.asarray(z[k], float))
        if arrs:
            m[k] = np.mean(arrs, axis=0)
    # pupil through time: equivalent angular radius of the open sea (ice < 0.1 m)
    w = np.cos(np.radians(lat))[:, None] * np.ones((1, lon.size))
    sea = ~land
    days, radius = [], []
    for f in snaps:
        with np.load(f) as z:
            if "surface_sea_ice" not in z:
                continue
            open_ = sea & (z["surface_sea_ice"] < 0.1)
            frac = (w * open_).sum() / w.sum()                   # share of the sphere
            radius.append(np.degrees(np.arccos(1.0 - 2.0 * frac)))
            days.append(float(z["time_s"]) / 86400.0)
    # centre the maps on the substellar point
    shift = int(np.argmin(np.abs(((lon - sub + 180) % 360) - 180)))
    roll = lambda x: np.roll(x, lon.size // 2 - shift, axis=-1)  # noqa: E731
    lonc = (np.arange(lon.size) - lon.size // 2) * (360.0 / lon.size)
    LON, LAT = np.meshgrid(lonc, lat)

    fig = plt.figure(figsize=(15, 13))
    gs = fig.add_gridspec(3, 2, hspace=0.32, wspace=0.18)

    def mapax(pos, title):
        ax = fig.add_subplot(pos)
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_yticks([-60, -30, 0, 30, 60])
        ax.set_title(title, fontsize=12, loc="left")
        ax.set_xlabel("szög a csillag alatti ponttól, keletre (°)", fontsize=9)
        return ax

    ax = mapax(gs[0, 0], "a) Felszíni hőmérséklet")
    pc = ax.pcolormesh(LON, LAT, roll(m["surface_Ts"]) - 273.15, cmap="RdYlBu_r",
                       vmin=-70, vmax=30, shading="nearest")
    if "surface_sea_ice" in m:
        ax.contour(LON, LAT, roll(m["surface_sea_ice"]), levels=[0.1], colors="k", linewidths=1.2)
    fig.colorbar(pc, ax=ax, fraction=0.03, label="°C")

    ax = mapax(gs[0, 1], "b) Tengeri jég vastagsága (és a gleccser folyása, m/év)")
    ice = np.where(land, np.nan, m.get("surface_sea_ice", np.zeros_like(m["surface_Ts"])))
    pc = ax.pcolormesh(LON, LAT, roll(ice), cmap="Blues", vmin=0, vmax=max(10.0, np.nanmax(ice)),
                       shading="nearest")
    if "map_sea_glacier_speed" in m:
        sp = roll(m["map_sea_glacier_speed"])
        lv = [x for x in (10, 100, 1000, 10000, 20000, 40000, 80000) if x < np.nanmax(sp)][-3:]
        if lv:
            cs = ax.contour(LON, LAT, sp, levels=lv, colors="#c0392b", linewidths=0.8)
            ax.clabel(cs, fontsize=7, fmt="%g")
    fig.colorbar(pc, ax=ax, fraction=0.03, label="m")

    ax = mapax(gs[1, 0], "c) Teljes felhőtakaró")
    pc = ax.pcolormesh(LON, LAT, roll(m.get("map_cloud_total", np.zeros_like(lat[:, None]))),
                       cmap="gray", vmin=0, vmax=1, shading="nearest")
    fig.colorbar(pc, ax=ax, fraction=0.03)

    if "ocean_u" in m:
        olat = np.asarray(sz["ocean_lat"])
        olon = np.asarray(sz["ocean_lon"])
        osea = np.asarray(sz["ocean_sea"]) > 0.5
        oshift = int(np.argmin(np.abs(((olon - sub + 180) % 360) - 180)))
        oroll = lambda x: np.roll(x, olon.size // 2 - oshift, axis=-1)  # noqa: E731
        olonc = (np.arange(olon.size) - olon.size // 2) * (360.0 / olon.size)
        OL, OA = np.meshgrid(olonc, olat)
        u = m["ocean_u"]
        v = m["ocean_v"]
        uc = 0.5 * (u + np.roll(u, 1, -1))                       # to the cell centres
        vc = 0.5 * (v[:, 1:] + v[:, :-1])
        T = m["ocean_T"]
        # arrow scale: a round speed near the 90th percentile of the top layer (m/s)
        sp = np.hypot(uc[0], vc[0])[osea]
        ref = float(np.percentile(sp, 90)) if sp.size else 0.2
        ref = min([0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0], key=lambda x: abs(np.log(x / max(ref, 1e-6))))
        lab = f"{100 * ref:g} cm/s" if ref < 1 else f"{ref:g} m/s"
        for k, pos in ((0, gs[1, 1]), (1, gs[2, 0])):
            if k >= T.shape[0]:
                continue
            ax = mapax(pos, f"{'d' if k == 0 else 'e'}) Óceán, {k + 1}. réteg: hőmérséklet és áramlás")
            Tk = np.where(osea, T[k], np.nan) - 273.15
            lo = float(np.floor(np.nanmin(Tk)))
            pc = ax.pcolormesh(OL, OA, oroll(Tk), cmap="RdYlBu_r", vmin=lo,
                               vmax=max(lo + 2.0, float(np.ceil(np.nanmax(Tk)))), shading="nearest")
            st = 3
            q = ax.quiver(OL[::st, ::st], OA[::st, ::st], oroll(np.where(osea, uc[k], 0))[::st, ::st],
                          oroll(np.where(osea, vc[k], 0))[::st, ::st], scale=15.0 * ref, width=0.0018)
            ax.quiverkey(q, 0.86, 0.06, ref, lab, labelpos="E", coordinates="axes",
                         fontproperties={"size": 9})
            fig.colorbar(pc, ax=ax, fraction=0.03, label="°C")

    ax = fig.add_subplot(gs[2, 1])
    ax.plot(np.asarray(days) / 365.25, radius, color="#2471a3")
    ax.set_title("f) A pupilla (nyílt tenger) sugara a csillag alatti ponttól", fontsize=12, loc="left")
    ax.set_xlabel("földi év")
    ax.set_ylabel("°")
    ax.grid(alpha=0.3)
    # numbers of the picture (the mean of the picked outputs)
    Ts = m["surface_Ts"]
    dlon = np.radians(((lon - sub + 180) % 360) - 180)[None, :]
    cosz = np.cos(np.radians(lat))[:, None] * np.cos(dlon)            # cosine of the stellar zenith angle
    wd, wn = w * (cosz > 0), w * (cosz <= 0)
    print(f"pupil radius {radius[-1]:.1f} deg (start {radius[0]:.1f}); Ts day {np.sum(Ts * wd) / wd.sum():.1f} K, "
          f"night {np.sum(Ts * wn) / wn.sum():.1f} K, min {Ts.min():.1f}, max {Ts.max():.1f}")
    if "surface_sea_ice" in m:
        ice_m = m["surface_sea_ice"]
        print(f"sea ice: mean {np.sum(ice_m * w * sea) / np.sum(w * sea):.0f} m, max {ice_m.max():.0f} m, "
              f"open sea {100 * np.sum(w * sea * (ice_m < 0.1)) / np.sum(w * sea):.1f}% of the sea")
    if "ocean_u" in m:
        for k in range(m["ocean_T"].shape[0]):
            spk = np.hypot(uc[k], vc[k])[osea]
            print(f"ocean layer {k + 1}: speed median {np.median(spk):.3f}, 90% {np.percentile(spk, 90):.3f}, "
                  f"max {spk.max():.2f} m/s; h {m['ocean_h'][k][osea].min():.0f}-{m['ocean_h'][k][osea].max():.0f} m; "
                  f"T {m['ocean_T'][k][osea].min() - 273.15:.1f}..{m['ocean_T'][k][osea].max() - 273.15:.1f} C")
    title = a.title or f"{run.name}: az utolsó {last} kimenet átlaga"
    fig.suptitle(title, fontsize=14, x=0.01, ha="left")
    fig.savefig(a.out, dpi=105, bbox_inches="tight")
    print(a.out)


if __name__ == "__main__":
    main()
