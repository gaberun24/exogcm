"""Figure of a run with seasons and a condensing atmosphere (the Mars presets):
the yearly march of the surface pressure and of the frost caps, zonal-mean surface
temperature against time, and maps of the mean and of the daily range of the surface
temperature, the largest frost cover and the mean near-surface wind (Hungarian labels).
Needs matplotlib (Mac venv).

    python tools/seasons_figure.py runs/<id> out.png [--years 1] [--title ...]

The maps use the last ``--years`` years of the run (default 1; the planet's own year).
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
    ap.add_argument("--years", type=float, default=1.0)
    ap.add_argument("--title", default=None)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(a.run)
    meta = json.loads((run / "meta.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    cfg = cfg.get("config", cfg)
    year = float(cfg["orbit"]["year_days"]) * 86400.0
    g = float(cfg["planet"]["gravity"])
    lat, lon = np.asarray(meta["lat_deg"]), np.asarray(meta["lon_deg"])
    w = np.cos(np.radians(lat))
    w2 = (w / w.sum())[:, None] * np.ones((1, lon.size)) / lon.size
    t, ps, north, south, zTs, zice = [], [], [], [], [], []
    snaps = sorted((run / "snapshots").glob("snap_*.npz"))
    fields = {"Ts": [], "ice": [], "u": [], "v": []}
    for f in snaps:
        with np.load(f) as z:
            tt = float(z["time_s"])
            Ts, ice, p = z["surface_Ts"], z["surface_ice"], z["ps"]
            t.append(tt)
            ps.append(float((p * w2).sum()))
            north.append(float((ice * w2)[lat > 0].sum()))            # kg per m2 of the planet
            south.append(float((ice * w2)[lat < 0].sum()))
            zTs.append(Ts.mean(1))
            zice.append(ice.mean(1))
            if tt > float(np.load(snaps[-1])["time_s"]) - a.years * year - 1.0:
                fields["Ts"].append(Ts); fields["ice"].append(ice)
                fields["u"].append(z["u"][-1]); fields["v"].append(z["v"][-1])
    t = np.asarray(t) / year
    zTs, zice = np.asarray(zTs).T, np.asarray(zice).T
    Ts = np.asarray(fields["Ts"]); ice = np.asarray(fields["ice"])
    u, v = np.mean(fields["u"], 0), np.mean(fields["v"], 0)
    sel = t > t[-1] - a.years - 1e-9
    print(f"{run.name}: {len(snaps)} outputs, {t[-1]:.2f} years; the last {a.years:g} year(s): "
          f"pressure {min(np.asarray(ps)[sel]):.1f}-{max(np.asarray(ps)[sel]):.1f} Pa "
          f"(mean {np.mean(np.asarray(ps)[sel]):.1f}); frost at most {1e-3 * g * 0 + max(np.asarray(north)[sel]) * g:.1f} Pa "
          f"(north) and {max(np.asarray(south)[sel]) * g:.1f} Pa (south) of the atmosphere; "
          f"Ts {Ts.min():.0f}-{Ts.max():.0f} K, mean {float((Ts.mean(0) * w2).sum()):.1f} K")

    fig = plt.figure(figsize=(15, 13))
    gs = fig.add_gridspec(3, 2, hspace=0.32, wspace=0.2)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(t, ps, color="#2c3e50")
    ax.set_title("a) Globális átlagos felszíni nyomás", loc="left", fontsize=12)
    ax.set_xlabel("idő (a bolygó éve)"); ax.set_ylabel("Pa"); ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(t, np.asarray(north) * g, color="#2471a3", label="északi félteke")
    ax.plot(t, np.asarray(south) * g, color="#c0392b", label="déli félteke")
    ax.set_title("b) A dér tömege nyomásban kifejezve (a légkörből hiányzó rész)", loc="left", fontsize=12)
    ax.set_xlabel("idő (a bolygó éve)"); ax.set_ylabel("Pa"); ax.grid(alpha=0.3); ax.legend(fontsize=9)
    ax = fig.add_subplot(gs[1, 0])
    pc = ax.pcolormesh(t, lat, zTs, cmap="RdYlBu_r", shading="nearest")
    if zice.max() > 0:
        ax.contour(t, lat, zice, levels=[1.0], colors="k", linewidths=0.9)
    ax.set_title("c) Zonális átlagos felszíni hőmérséklet (fekete: 1 kg/m² dér)", loc="left", fontsize=12)
    ax.set_xlabel("idő (a bolygó éve)"); ax.set_ylabel("szélesség (°)")
    fig.colorbar(pc, ax=ax, fraction=0.03, label="K")
    LON, LAT = np.meshgrid(np.where(lon > 180, lon - 360, lon), lat)
    order = np.argsort(LON[0])
    LON, LAT = LON[:, order], LAT[:, order]
    r = lambda x: x[:, order]  # noqa: E731

    def mapax(pos, title):
        ax = fig.add_subplot(pos)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-60, -30, 0, 30, 60])
        ax.set_xlabel("hosszúság (°)")
        return ax

    surf = run / "surface.npz"
    oro = np.asarray(np.load(surf)["orography"], float) if surf.exists() else None
    ax = mapax(gs[1, 1], "d) Átlagos felszíni hőmérséklet és a felszín közeli szél")
    pc = ax.pcolormesh(LON, LAT, r(Ts.mean(0)), cmap="RdYlBu_r", shading="nearest")
    st = max(1, lon.size // 32)
    q = ax.quiver(LON[::st, ::st], LAT[::st, ::st], r(u)[::st, ::st], r(v)[::st, ::st], width=0.0018,
                  scale=25 * max(1.0, float(np.percentile(np.hypot(u, v), 90))))
    ref = float(np.round(np.percentile(np.hypot(u, v), 90)))
    ax.quiverkey(q, 0.88, 1.03, max(ref, 1.0), f"{max(ref, 1.0):g} m/s", labelpos="E", coordinates="axes",
                 fontproperties={"size": 9})
    if oro is not None:
        ax.contour(LON, LAT, r(oro), levels=6, colors="k", linewidths=0.4, alpha=0.5)
    fig.colorbar(pc, ax=ax, fraction=0.03, label="K")
    ax = mapax(gs[2, 0], "e) A felszíni hőmérséklet tartománya a kimenetek között")
    pc = ax.pcolormesh(LON, LAT, r(Ts.max(0) - Ts.min(0)), cmap="magma", shading="nearest")
    fig.colorbar(pc, ax=ax, fraction=0.03, label="K")
    ax = mapax(gs[2, 1], "f) A legvastagabb dértakaró az évben")
    m = r(ice.max(0))
    pc = ax.pcolormesh(LON, LAT, np.where(m > 0.01, m, np.nan), cmap="Blues", shading="nearest")
    ax.set_facecolor("#c8a27a")
    if oro is not None:
        ax.contour(LON, LAT, r(oro), levels=6, colors="k", linewidths=0.4, alpha=0.5)
    fig.colorbar(pc, ax=ax, fraction=0.03, label="kg/m²")
    fig.suptitle(a.title or f"{run.name}", fontsize=14, x=0.01, ha="left")
    fig.savefig(a.out, dpi=105, bbox_inches="tight")
    print(a.out)


if __name__ == "__main__":
    main()
