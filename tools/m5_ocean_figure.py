"""Figure of the two-layer ocean of a run: currents, upwelling, deep layer, heat transport,
sea ice (Hungarian labels). Needs matplotlib (Mac venv; not in the Docker image).

    python tools/m5_ocean_figure.py runs/<id> out.png [--years 1]

Averages the snapshots of the last ``--years`` model years (360-day years from the run's
start at the northern spring equinox): the Ekman currents respond to the day's wind, so
single snapshots are noisy. Arrows: mixed-layer (surface) current; in the deep panel the
return flow (the same mass flux backwards, slower by the layer thickness ratio).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(run: Path, years: float):
    snaps = sorted((run / "snapshots").glob("snap_*.npz"))
    t = np.array([float(np.load(f)["time_s"]) for f in snaps]) / 86400.0
    keep = t >= t.max() - 360.0 * years + 1e-6
    keys = ["surface_sst", "surface_Ts", "map_ocean_u", "map_ocean_v", "map_upwelling",
            "map_deep_T", "oht_pw", "surface_sea_ice"]
    acc = {k: [] for k in keys}
    series = {"day": [], "nh": [], "sh": []}
    for f, k in zip(snaps, keep):
        with np.load(f) as z:
            if k:
                for key in keys:
                    if key in z:
                        acc[key].append(np.asarray(z[key], float))
            series["day"].append(float(z["time_s"]) / 86400.0)
            series["nh"].append(float(z["sea_ice_area_nh"]) if "sea_ice_area_nh" in z else np.nan)
            series["sh"].append(float(z["sea_ice_area_sh"]) if "sea_ice_area_sh" in z else np.nan)
    mean = {k: np.nanmean(np.array(v), axis=0) for k, v in acc.items() if v}
    if np.all(np.isnan(series["nh"])) and (run / "progress.log").exists():
        # the scalar diagnostics are in the progress log, not in the snapshots
        import re
        series = {"day": [], "nh": [], "sh": []}
        for line in (run / "progress.log").read_text().splitlines():
            t = re.search(r"t=\s*([\d.]+) h", line)
            nh = re.search(r"sea_ice_area_nh=\s*([-\d.e+]+)", line)
            sh_ = re.search(r"sea_ice_area_sh=\s*([-\d.e+]+)", line)
            if t and nh and sh_:
                series["day"].append(float(t.group(1)) / 24.0)
                series["nh"].append(float(nh.group(1)))
                series["sh"].append(float(sh_.group(1)))
    ice_any = {}
    if acc["surface_sea_ice"]:
        ice = np.array(acc["surface_sea_ice"])
        ice_any = {"max": (ice >= 0.1).mean(0)}                # share of the year with ice
    return mean, {k: np.array(v) for k, v in series.items()}, ice_any, int(keep.sum())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--years", type=float, default=1.0)
    ap.add_argument("--title", default=None)
    a = ap.parse_args(argv)
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(a.run)
    meta = json.loads((run / "meta.json").read_text())
    lat = np.asarray(meta["lat_deg"])
    lon = np.asarray(meta["lon_deg"])
    with np.load(run / "surface.npz") as z:
        land = z["land"] > 0.5
    m, ser, ice, n = load(run, a.years)
    # longitudes -180..180 for the maps
    sh = lon.size // 2
    lon_p = np.concatenate([lon[sh:] - 360.0, lon[:sh]])
    roll = lambda x: np.roll(x, sh, axis=-1)  # noqa: E731
    LON, LAT = np.meshgrid(lon_p, lat)
    landr = roll(land)

    fig = plt.figure(figsize=(15, 11.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.85], hspace=0.32, wspace=0.2)
    ax_kw = dict(xlim=(-180, 180), ylim=(-90, 90))

    def base(ax, title):
        ax.set(**ax_kw)
        ax.set_title(title, fontsize=12, loc="left")
        ax.contourf(LON, LAT, landr.astype(float), levels=[0.5, 1.5], colors=["#bfb7a4"])
        ax.set_xticks([-180, -120, -60, 0, 60, 120, 180])
        ax.set_yticks([-60, -30, 0, 30, 60])
        ax.tick_params(labelsize=9)

    def arrows(ax, u, v, scale, color="k", step=2):
        u, v = roll(u), roll(v)
        sel = (slice(None, None, 1), slice(None, None, step))
        q = ax.quiver(LON[sel], LAT[sel], np.nan_to_num(u[sel]), np.nan_to_num(v[sel]),
                      color=color, scale=scale, width=0.0018, headwidth=4)
        return q

    # (a) surface currents over the mixed-layer temperature
    ax = fig.add_subplot(gs[0, 0])
    sst = np.where(land, np.nan, m.get("surface_sst", m["surface_Ts"])) - 273.15
    base(ax, "a) Felszíni (Ekman-) áramlatok a keveredő réteg hőmérséklete fölött")
    pc = ax.pcolormesh(LON, LAT, roll(sst), cmap="RdYlBu_r", vmin=-2, vmax=30, shading="nearest")
    if ice:
        ax.contour(LON, LAT, roll(ice["max"]), levels=[0.05, 0.95], colors=["#7fb3d5", "#ffffff"],
                   linewidths=[1.0, 1.6])
    q = arrows(ax, m["map_ocean_u"], m["map_ocean_v"], scale=2.0)
    ax.quiverkey(q, 0.86, 0.06, 0.1, "10 cm/s", labelpos="E", coordinates="axes",
                 fontproperties={"size": 9}, color="k")
    fig.colorbar(pc, ax=ax, fraction=0.025, pad=0.01, label="°C", shrink=0.9)

    # (b) upwelling / downwelling
    ax = fig.add_subplot(gs[0, 1])
    base(ax, "b) Feláramlás (+) és leáramlás (−) a két réteg között")
    w = m["map_upwelling"]
    lim = np.nanpercentile(np.abs(w), 97)
    pc = ax.pcolormesh(LON, LAT, roll(w), cmap="BrBG_r", vmin=-lim, vmax=lim, shading="nearest")
    fig.colorbar(pc, ax=ax, fraction=0.025, pad=0.01, label="m/nap")

    # (c) deep layer with the return flow
    ax = fig.add_subplot(gs[1, 0])
    base(ax, "c) A mély réteg hőmérséklete és a visszaáramlás")
    dT = m["map_deep_T"] - 273.15
    pc = ax.pcolormesh(LON, LAT, roll(dT), cmap="RdYlBu_r", vmin=-2, vmax=30, shading="nearest")
    ratio = 50.0 / 150.0
    arrows(ax, -ratio * m["map_ocean_u"], -ratio * m["map_ocean_v"], scale=2.0 * ratio,
           color="#222222")
    fig.colorbar(pc, ax=ax, fraction=0.025, pad=0.01, label="°C", shrink=0.9)

    # (d) zonal-mean currents: the meridional overturning cells in a sketch
    ax = fig.add_subplot(gs[1, 1])
    v_zm = np.nanmean(np.where(land, np.nan, m["map_ocean_v"]), axis=1) * 100.0
    w_zm = np.nanmean(np.where(land, np.nan, m["map_upwelling"]), axis=1)
    ax.plot(lat, v_zm, color="#c0392b", label="felszíni áramlás észak felé (cm/s)")
    ax.plot(lat, w_zm, color="#2471a3", label="feláramlás (m/nap)")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlim(-90, 90)
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_title("d) Zonális átlag: a szél hajtotta cellák", fontsize=12, loc="left")
    ax.set_xlabel("földrajzi szélesség (°)")
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3)

    # (e) ocean heat transport
    ax = fig.add_subplot(gs[2, 0])
    lat_e = (lat[:-1] + lat[1:]) / 2.0          # cell edges, close enough for the plot
    ax.plot(lat_e, m["oht_pw"], color="k", lw=2)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlim(-90, 90)
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_title("e) Az óceán hőszállítása észak felé (PW = 10¹⁵ W)", fontsize=12, loc="left")
    ax.set_xlabel("földrajzi szélesség (°)")
    ax.set_ylabel("PW")
    ax.grid(alpha=0.3)

    # (f) sea ice area through the run
    ax = fig.add_subplot(gs[2, 1])
    d = ser["day"] / 360.0
    ax.plot(d, ser["nh"], color="#2471a3", label="északi félteke")
    ax.plot(d, ser["sh"], color="#c0392b", label="déli félteke")
    ax.axhspan(4, 16, color="#2471a3", alpha=0.08)
    ax.axhspan(2, 19, color="#c0392b", alpha=0.05)
    ax.set_title("f) Tengeri jég területe (millió km²; sávok: a Föld évi ingása, kb.)",
                 fontsize=12, loc="left")
    ax.set_xlabel("év")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    title = a.title or f"{run.name}: kétrétegű óceán, az utolsó {a.years:g} év átlaga ({n} kimenet)"
    fig.suptitle(title, fontsize=14, x=0.01, ha="left")
    fig.savefig(a.out, dpi=110, bbox_inches="tight")
    print(a.out)


if __name__ == "__main__":
    main()
