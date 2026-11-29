"""Import an elevation map into <data>/maps/<name>.npz (the GUI's map list reads it).

    python tools/import_map.py <file.png> --min -9854 --max 11511 --name my_planet
    python tools/import_map.py <file.npy|file.npz> [--key S] [--scale 1000] --name x

A map covers the whole planet: rows from the north pole to the south pole, columns eastward
from 180 deg W (``--lon-start`` otherwise), heights in metres including the sea floor. On a
tidally locked planet put the point under the star where ``orbit.substellar_lon`` says.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exogcm.planets.surface_map import Elevation, read_elevation, save_elevation  # noqa: E402

from exogcm import paths  # noqa: E402

DATA_MAPS = paths.data_dir() / "maps"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("file")
    p.add_argument("--name", help="map name (default: from the file)")
    p.add_argument("--min", type=float, help="PNG: height of black [m]")
    p.add_argument("--max", type=float, help="PNG: height of white [m]")
    p.add_argument("--key", help="NPZ: array to use (default 'elevation' or the first)")
    p.add_argument("--scale", type=float, default=1.0, help="multiply the heights (e.g. km -> m)")
    p.add_argument("--lon-start", type=float, default=-180.0)
    p.add_argument("--out", default=str(DATA_MAPS))
    a = p.parse_args(argv)
    src = Path(a.file)
    meta = {"from": src.name}
    if src.suffix.lower() == ".npz" and a.key:
        with np.load(src) as z:
            elev = Elevation(z=np.asarray(z[a.key], float), lon_start=a.lon_start, name=src.stem)
        name = a.name or src.stem
    else:
        elev = read_elevation(src, a.min, a.max, a.lon_start)
        name = a.name or src.stem
    if a.scale != 1.0:
        elev = Elevation(z=elev.z * a.scale, lon_start=elev.lon_start, name=elev.name)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta["original_shape"] = list(elev.z.shape)
    stored = save_elevation(elev, out / f"{name}.npz", meta)
    h = stored.hypsometry(5)
    print(f"{out / (name + '.npz')}: {stored.z.shape[1]}x{stored.z.shape[0]}, "
          f"{h['min_m']:.0f} .. {h['max_m']:.0f} m, median {h['elevation_m'][2]:.0f} m"
          + (f", suggested sea level {meta['suggested_sea_level_m']:.0f} m"
             if "suggested_sea_level_m" in meta else ""))


if __name__ == "__main__":
    main()
