"""Generated terrain for a rocky planet: plates, mountain belts, trenches, shield volcanoes,
craters and river erosion, with the sizes of the features tied to the planet's gravity.

The building blocks are in ``bolygogen.py`` (a planet terrain library by Gábor Hájas; its
names and comments are Hungarian). Plates are a snapshot (Cortial et al. 2019,
"Procedural Tectonic Planets"): every plate turns about its own axis, and what happens at a
boundary follows from the relative speed there (collision: a mountain belt or an arc with a
trench; spreading: a rift or a mid-ocean ridge; sliding: a fault). Craters follow the size
distribution and the profiles of Mars, rivers the stream-power law (Braun and Willett 2013).

**What the physics fixes.** A crust carries about the same load on every rocky planet, so
the heights of mountains, trenches and volcanoes go as 1 / gravity (:func:`limits`):
Earth's great ranges stand 4.5 km above their surroundings and its trenches lie 3 km below
the abyssal plain; the highest shield volcano that is known, Olympus Mons, is 21.9 km at
0.379 g, which would be 8.3 km at 1 g (Mauna Kea, from the sea floor: 10 km). There is no
isostasy and no bending of the lithosphere in this, only the scaling.

**What is free** (the sliders of the GUI): how many plates, how much of the crust is
oceanic, how fast the plates move (5 cm/yr of convergence gives the full height), how worn
the mountains are, how many shield volcanoes, how old the surface is (crater density: 1 is
that of Mars' old highlands), how much the rivers have cut, and the random seed.

    python -m exogcm.planets.terrain params.json out.npz      (prints the info as JSON)
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

G_EARTH = 9.80665
G_MARS_REL = 0.379
# measured sizes [km]: Earth's ranges above their surroundings, its trenches below the abyssal
# plain, the step from continents to ocean floor; Mars' lowlands below its highlands, Olympus
# Mons, the Tharsis bulge, the deepest basin (Hellas), craters above 5 km per km2 (Barlow 1988)
EARTH = {"range_km": 4.5, "trench_km": 3.0, "ocean_floor_km": 4.5}
MARS = {"lowland_km": 5.5, "shield_km": 21.9, "bulge_km": 7.0, "basin_km": 9.0,
        "craters_5km": 2.9e-4}

DEFAULTS = {
    "radius_km": 6371.0, "gravity": G_EARTH,
    "tectonics": "plates",       # "plates" | "one_plate" (a rigid lid, as on Mars and Venus)
    "plates": 14,                # number of plates
    "ocean_share": 0.6,          # share of oceanic crust (one plate: of lowlands)
    "plate_speed": 8.0,          # the fastest plate [cm/yr] (Earth: 2 to 8)
    "wear": 0.0,                 # how worn the mountain belts are (0 fresh ... 0.9)
    "volcanoes": 2,              # shield volcanoes over a hot spot
    "volcano_height": 0.6,       # their height as a share of the limit of the gravity
    "craters": 0.0,              # crater density (1 = Mars' old highlands)
    "erosion": 0.5,              # river erosion (0 none, 1 = a long wet era)
    "roughness": 1.0,            # small-scale relief (1 = usual)
    "seed": 710,
    "width": 1024,               # columns of the map (rows: half as many)
}
RANGES = {"radius_km": (300.0, 30000.0), "gravity": (0.5, 60.0), "plates": (2, 60),
          "ocean_share": (0.0, 0.95), "plate_speed": (0.5, 20.0), "wear": (0.0, 0.9),
          "volcanoes": (0, 8), "volcano_height": (0.0, 1.0), "craters": (0.0, 3.0),
          "erosion": (0.0, 2.0), "roughness": (0.0, 3.0), "width": (256, 4096)}


def limits(gravity: float) -> dict:
    """The sizes the gravity allows [km] (see the module text)."""
    g = float(gravity) / G_EARTH
    return {"gravity_rel": g,
            "range_km": EARTH["range_km"] / g, "trench_km": EARTH["trench_km"] / g,
            "ocean_floor_km": EARTH["ocean_floor_km"] / g,
            "lowland_km": MARS["lowland_km"] * G_MARS_REL / g,
            "shield_km": MARS["shield_km"] * G_MARS_REL / g,
            "basin_km": MARS["basin_km"] * G_MARS_REL / g}


def check(params: dict) -> dict:
    """The parameters with the defaults filled in; raises ValueError on nonsense."""
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown terrain parameter(s): {sorted(unknown)}")
    p = {**DEFAULTS, **{k: v for k, v in params.items() if v is not None}}
    if p["tectonics"] not in ("plates", "one_plate"):
        raise ValueError("tectonics must be 'plates' or 'one_plate'")
    for k, (lo, hi) in RANGES.items():
        if not lo <= float(p[k]) <= hi:
            raise ValueError(f"{k} must be between {lo:g} and {hi:g}")
    for k in ("plates", "volcanoes", "seed", "width"):
        p[k] = int(p[k])
    p["width"] -= p["width"] % 4
    return p


def generate(params: dict, say=None) -> tuple[np.ndarray, dict]:
    """The elevation [m] about its mean, (width/2, width), rows north to south, columns
    eastward from 180 W, and what came out (heights, plates, the sea level that would flood
    the oceanic crust). ``say(text)`` is told the stage that begins."""
    from exogcm.planets import bolygogen as bg

    p = check(params)
    say = say or (lambda text: None)
    t0 = time.time()
    lim = limits(p["gravity"])
    R, seed = float(p["radius_km"]), p["seed"]
    g = bg.Gomb(R, p["width"], p["width"] // 2)
    rng = np.random.default_rng(seed)
    plates = p["tectonics"] == "plates"
    fresh = 1.0 - float(p["wear"])

    say("plates")
    if plates:
        vmax = float(p["plate_speed"])
        L = bg.lemezek(g, p["plates"], float(p["ocean_share"]), seed + 1, torzitas=0.16,
                       sebesseg_cm=(0.25 * vmax, vmax), meretszoras=0.18)
        tp = dict(Hb=EARTH["range_km"] * fresh, arok=EARTH["trench_km"] * fresh,
                  oceani_mely=EARTH["ocean_floor_km"], c_ref=5.0, keresztben=45.0, hosszant=180.0)
    else:
        # one rigid plate: no boundaries that move; the "plates" only shape the lowlands
        L = bg.lemezek(g, 6, float(p["ocean_share"]), seed + 1, torzitas=0.3,
                       sebesseg_cm=(0.0, 0.0), meretszoras=0.3)
        tp = dict(Hb=0.0, arok=0.0, oceani_mely=MARS["lowland_km"] * G_MARS_REL, c_ref=5.0,
                  keresztben=45.0, hosszant=180.0)
    # (made with the sizes at 1 g, then scaled as a whole: the library's rifts, ridges and
    # faults have fixed sizes of their own, and they go as 1 / gravity like the rest)
    T, belt = bg.tektonika(g, L, tp, seed + 2)
    T, belt = T / lim["gravity_rel"], belt / lim["gravity_rel"]
    C = L["C"]
    low_share = float(g.atlag(1 - C))

    say("relief")
    rough = 0.365 / lim["gravity_rel"] * float(p["roughness"])       # (0.45 km at 0.81 g)
    if rough > 0:
        noise = bg.fbm(g.X, g.Y, g.Z, 9, seed + 3)
        noise *= rough / g.szoras(noise)
        T += noise * (0.4 + 0.6 * C)                # sediment has smoothed the ocean floor
        hills = bg.gerinces(g.X, g.Y, g.Z, 6, seed + 6, alap=10.0)
        T += rough * C * (hills - g.atlag(hills))
    cracks = np.clip(0.5 + 0.8 * bg.fbm(g.X, g.Y, g.Z, 5, seed + 7, alap=25.0), 0, 1)

    # the hot spot: on the largest continental plate (highland), else anywhere
    land = [k for k, a in enumerate(L["adat"]) if a["tipus"] == "kontinentális"]
    if land:
        s = L["adat"][max(land, key=lambda k: L["adat"][k]["terulet"])]["mag"]
        vla, vlo = math.degrees(math.asin(s[2])), math.degrees(math.atan2(s[1], s[0]))
    else:
        vla, vlo = math.degrees(math.asin(rng.uniform(-0.8, 0.8))), rng.uniform(-180, 180)
    n_volc, shield = p["volcanoes"], lim["shield_km"] * float(p["volcano_height"])
    bulge = 0.0
    if n_volc and shield > 0 and not plates:
        # under a rigid lid the hot spot stays put and lifts a broad bulge (Tharsis); the
        # volcanoes stand on it, and bulge and volcano together keep to the limit
        bulge = MARS["bulge_km"] * G_MARS_REL / lim["gravity_rel"] * float(p["volcano_height"])
        c = bg.irany(vla, vlo)
        ang = np.arccos(np.clip(g.X * c[0] + g.Y * c[1] + g.Z * c[2], -1, 1)) * R
        T += bulge * np.exp(-(ang / (0.3 * R)) ** 2)

    dens = MARS["craters_5km"] * float(p["craters"])
    smallest = max(15.0, 2.5 * g.kepont_km)         # below two pixels a crater is only noise
    craters = bg.kratermeretek(g, rng, dens, smallest, 0.75,
                               legnagyobb_km=min(2500.0, 0.6 * R)) if dens > 0 else []
    drawn = []
    erosion = float(p["erosion"])

    def crater_pass(old):
        for k in sorted([k for k in craters if k["regi"] == old], key=lambda k: -k["D"]):
            i = min(g.H - 1, int((0.5 - k["lat"] / math.pi) * g.H))
            j = min(g.W - 1, int((k["lon"] / (2 * math.pi) + 0.5) * g.W))
            if old and erosion > 0 and rng.random() < 0.7 * (1 - C[i, j]):
                continue                             # buried by the sediment of the lowlands
            Rk = k["D"] / 2
            bg.benyom(g, T, k["lat"], k["lon"], 2.5 * Rk,
                      lambda a, z, k=k, Rk=Rk: bg.krater_profil(a / Rk, k["D"], k["regi"],
                                                                lim["basin_km"], z), zaj=cracks)
            drawn.append(k)

    if craters:
        say("old craters")
        crater_pass(True)

    sea = bg.terulet_kvantilis(g, T, low_share) if low_share > 0.002 else float(T.min()) - 1.0
    cut = None
    if erosion > 0:
        say("rivers")
        before = T
        # (the library prints its progress; keep stdout for the caller's JSON)
        out, sys.stdout = sys.stdout, sys.stderr
        try:
            T, dz, _, _ = bg.erozio(T, R, sea, lepes=40, korszak=4, K=0.012 * erosion, m=0.5,
                                    kuszas=0.03, lefele=2)
        finally:
            sys.stdout = out
        cut = {"deepest_valley_km": float(-dz.min()),
               "mean_removed_m": float(np.clip(before - T, 0, None).mean() * 1000)}

    if craters:
        say("young craters")
        crater_pass(False)
    volcanoes = []
    if n_volc and shield > 0:
        say("volcanoes")
        for _ in range(n_volc):
            dla, dlo = rng.uniform(-9, 9), rng.uniform(-9, 9)
            away = math.radians(math.hypot(dla, dlo)) * R            # from the middle of the bulge
            h = (shield - bulge * math.exp(-(away / (0.3 * R)) ** 2)) * rng.uniform(0.55, 1.0)
            rk = rng.uniform(180.0, 300.0)

            def shield_profile(a, H0=h, rk=rk):
                rn = a / rk
                return H0 * np.clip(1 - rn, 0, 1) ** 1.6 \
                    - np.where(rn < 0.08, 0.15 * H0 * (1 - (rn / 0.08) ** 2), 0.0)
            la, lo = max(-85.0, min(85.0, vla + dla)), vlo + dlo
            bg.benyom(g, T, math.radians(la), math.radians((lo + 180) % 360 - 180), rk, shield_profile)
            volcanoes.append({"lat": la, "lon": (lo + 180) % 360 - 180, "height_km": h, "radius_km": rk})

    T = T - g.atlag(T)
    sea = bg.terulet_kvantilis(g, T, low_share) if low_share > 0.002 else None
    q = lambda x: float(bg.terulet_kvantilis(g, T, x))
    info = {
        "parameters": p, "limits": lim, "shape": [g.H, g.W], "pixel_km": g.kepont_km,
        "seconds": time.time() - t0,
        "height_km": {"min": float(T.min()), "max": float(T.max()), "rms": float(g.szoras(T)),
                      "p05": q(0.05), "median": q(0.5), "p95": q(0.95)},
        "highest_belt_km": float(belt.max()) if plates else 0.0,
        "low_share": low_share,
        "suggested_sea_level_m": None if sea is None else 1000.0 * sea,
        "plates": [{"type": "oceanic" if a["tipus"] == "óceáni" else "continental",
                    "area": a["terulet"], "speed_cm_yr": a["seb_cm_ev"],
                    "lat": math.degrees(math.asin(a["mag"][2])),
                    "lon": math.degrees(math.atan2(a["mag"][1], a["mag"][0]))}
                   for a in L["adat"]] if plates else [],
        "craters": {"count": len(drawn), "smallest_km": smallest,
                    "largest_km": max((k["D"] for k in drawn), default=0.0)},
        "volcanoes": volcanoes, "erosion": cut,
    }
    extra = {"plate": L["sajat"].astype(np.int8) if plates else None,
             "boundary_km": L["tav"].astype(np.float32) if plates else None}
    return (1000.0 * T).astype(np.float32), {**info, "_fields": extra}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    params = json.loads(open(argv[0]).read())
    z, info = generate(params, say=lambda text: print(text, file=sys.stderr, flush=True))
    fields = info.pop("_fields")
    extra = {k: v for k, v in fields.items() if v is not None}
    np.savez_compressed(argv[1], elevation=z, lon_start=-180.0, meta=json.dumps(info), **extra)
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
