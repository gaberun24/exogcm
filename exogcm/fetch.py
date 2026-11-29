"""Download the data the model does not ship: absorption tables of the gases, collision-
induced absorption, the water vapour continuum, and Earth's surface maps.

    python -m exogcm.fetch              what is installed, what is missing, what it is for
    python -m exogcm.fetch basic        enough for every built-in preset (about 0.8 GB)
    python -m exogcm.fetch all          everything (about 2.2 GB)
    python -m exogcm.fetch maps cia     single sets, by the names of the first command

The files go to <home>/data (exogcm.paths; EXOGCM_DATA moves it). The same sets can
be downloaded from the Data card of the GUI. Without any of them the model still runs with
gray radiation and without a map.

Sources and conditions:
* ExoMolOP k-tables (Chubb et al. 2021, A&A 646, A21), www.exomol.com, CC BY-SA 4.0.
* HITRAN collision-induced absorption, hitran.org/cia: cite the HITRAN CIA papers when you
  publish results (Karman et al. 2019, Icarus 328, 160, and its updates).
* MT_CKD water vapour continuum, AER (github.com/AER-RC/MT_CKD_H2O): free to use and copy
  for scientific and research purposes; Mlawer et al. (2012), doi:10.1098/rsta.2011.0295.
* Earth's surface maps of PlaSim, from the ExoPlaSim repository (GPL-2.0).
"""
from __future__ import annotations

import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from exogcm import paths

EXOMOL = "https://www.exomol.com/db/"
HITRAN = "https://hitran.org/data/CIA/main/"
PLASIM = "https://raw.githubusercontent.com/alphaparrot/ExoPlaSim/master/exoplasim/plasim/dat/"
MTCKD = "https://raw.githubusercontent.com/AER-RC/MT_CKD_H2O/master/data/"
_K = ".R1000_0.3-50mu.ktable.petitRADTRANS.h5"


def _ktable(gas, iso, linelist, alt=False):
    urls = [f"{EXOMOL}{gas}/{iso}/{linelist}/{iso}__{linelist}{_K}"]
    if alt:                                   # the same table under an older file name
        urls.insert(0, f"{EXOMOL}{gas}/{iso}/{linelist}/{iso}__{linelist}__{_K[1:]}")
    return {"title": f"absorption of {gas} (ExoMolOP k-table)", "size_mb": 389,
            "needed_for": f"band radiation with {gas} in the air" + (" or with the water cycle" if gas == "H2O" else ""),
            "files": [(f"ktables/{iso}__{linelist}{_K}" if not alt else
                       f"ktables/{iso}__{linelist}__{_K[1:]}", urls)]}


_CIA = ["CO2-CO2_2024", "N2-N2_2021", "N2-CH4_2024", "CO2-CH4_2024", "CO2-H2_2024", "N2-H2_2024",
        "CO2-Ar_2021", "N2-Ar_2024", "O2-O2_2024", "O2-N2_2024"]

DATASETS: dict[str, dict] = {
    "maps": {"title": "Earth's continents and mountains (PlaSim, T21, T31, T42)", "size_mb": 4,
             "needed_for": "the preset 'Earth with continents'",
             "files": [(f"maps/plasim/{t}/{n}_surf_{code}.sra", [f"{PLASIM}{t}/{n}_surf_{code}.sra"])
                       for t, n in (("T21", "N032"), ("T31", "N048"), ("T42", "N064"))
                       for code in ("0129", "0172", "0173", "0174", "0229", "0232")]},
    "mtckd": {"title": "water vapour continuum (MT_CKD)", "size_mb": 0.1,
              "needed_for": "band radiation with the water cycle",
              "files": [("mtckd/absco-ref_wv-mt-ckd.nc", [MTCKD + "absco-ref_wv-mt-ckd.nc"])]},
    "cia": {"title": "collision-induced absorption of N2, CO2, O2, CH4, Ar pairs (HITRAN)",
            "size_mb": 29, "needed_for": "band radiation",
            "files": [(f"cia/{f}.cia", [f"{HITRAN}{f}.cia"]) for f in _CIA]},
    "cia-h2": {"title": "collision-induced absorption of H2-H2 and H2-He (HITRAN)", "size_mb": 172,
               "needed_for": "band radiation in hydrogen and helium atmospheres",
               "files": [(f"cia/{f}.cia", [f"{HITRAN}{f}.cia"]) for f in ("H2-H2_2011", "H2-He_2011")]},
    "ktable-CO2": _ktable("CO2", "12C-16O2", "Dozen"),
    "ktable-H2O": _ktable("H2O", "1H2-16O", "POKAZATEL", alt=True),
    "ktable-CH4": _ktable("CH4", "12C-1H4", "MM"),
    "ktable-NH3": _ktable("NH3", "14N-1H3", "CoYuTe"),
    "ktable-CO": _ktable("CO", "12C-16O", "Li2015"),
}
GROUPS = {"basic": ["maps", "mtckd", "cia", "ktable-CO2", "ktable-H2O"], "all": list(DATASETS)}
KTABLE_GASES = {"CO2": "ktable-CO2", "H2O": "ktable-H2O", "CH4": "ktable-CH4", "NH3": "ktable-NH3",
                "CO": "ktable-CO"}
PROGRESS: dict[str, dict] = {}        # by dataset, while fetch() runs: {"file", "done", "total"}


def _present(d: Path, rel: str) -> bool:
    f = d / rel
    if f.is_file() and f.stat().st_size > 0:
        return True
    if rel.startswith("ktables/"):            # any table of this isotopologue will do
        return any((d / "ktables").glob(rel.split("/")[1].split("__")[0] + "__*.h5"))
    return False


def status(data_dir=None) -> dict:
    """What is installed: {"data_dir", "sets": {name: {title, size_mb, needed_for, files,
    present, installed, fetching}}}."""
    d = Path(data_dir) if data_dir is not None else paths.data_dir()
    sets = {}
    for name, s in DATASETS.items():
        have = sum(_present(d, rel) for rel, _ in s["files"])
        sets[name] = {"title": s["title"], "size_mb": s["size_mb"], "needed_for": s["needed_for"],
                      "files": len(s["files"]), "present": have, "installed": have == len(s["files"]),
                      "fetching": PROGRESS.get(name)}
    return {"data_dir": str(d), "sets": sets, "groups": GROUPS}


def _download(urls, dest: Path, tell=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last = None
    for url in urls:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "exogcm-fetch"})
                with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as out:
                    total = int(r.headers.get("Content-Length") or 0)
                    done = 0
                    while True:
                        block = r.read(1 << 20)
                        if not block:
                            break
                        out.write(block)
                        done += len(block)
                        if tell:
                            tell(done, total)
                if total and done != total:
                    raise OSError(f"got {done} of {total} bytes")
                part.replace(dest)
                return
            except urllib.error.HTTPError as e:
                last = e
                if e.code in (403, 404):
                    break                      # not under this name: the next address
            except (OSError, urllib.error.URLError) as e:
                last = e
            time.sleep(2 + 3 * attempt)
    part.unlink(missing_ok=True)
    raise OSError(f"could not download {dest.name}: {last}")


def fetch(name: str, data_dir=None, say=None, force: bool = False) -> int:
    """Download what is missing of one set; returns the number of files downloaded."""
    if name not in DATASETS:
        raise ValueError(f"unknown data set '{name}': one of {', '.join(DATASETS)}")
    d = Path(data_dir) if data_dir is not None else paths.data_dir()
    say = say or (lambda text: None)
    n = 0
    try:
        for rel, urls in DATASETS[name]["files"]:
            if _present(d, rel) and not force:
                continue
            PROGRESS[name] = {"file": rel.split("/")[-1], "done": 0, "total": 0}
            say(f"{name}: {rel}")

            def tell(done, total, rel=rel):
                PROGRESS[name] = {"file": rel.split("/")[-1], "done": done, "total": total}
            _download(urls, d / rel, tell)
            n += 1
    finally:
        PROGRESS.pop(name, None)
    return n


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    st = status()
    if not argv:
        print(f"data folder: {st['data_dir']}\n")
        for name, s in st["sets"].items():
            mark = "installed" if s["installed"] else f"missing ({s['present']}/{s['files']} files)"
            print(f"  {name:11s} {mark:22s} {s['size_mb']:>6g} MB  {s['title']}\n{'':14s}needed for {s['needed_for']}")
        print("\n  python -m exogcm.fetch basic     everything the built-in presets need (0.8 GB)"
              "\n  python -m exogcm.fetch all       every set (2.2 GB)"
              "\n  python -m exogcm.fetch <name> …  single sets")
        return 0
    names = []
    for a in argv:
        names += GROUPS.get(a, [a])
    for name in dict.fromkeys(names):
        if name not in DATASETS:
            print(f"unknown data set '{name}'", file=sys.stderr)
            return 2
    for name in dict.fromkeys(names):
        if st["sets"][name]["installed"]:
            print(f"{name}: already installed")
            continue
        print(f"{name}: {DATASETS[name]['title']} ({DATASETS[name]['size_mb']:g} MB)")
        t = time.time()
        last = [0.0]

        def say(text):
            print("  " + text, flush=True)
        try:
            n = fetch(name, say=say)
        except OSError as e:
            print(f"  FAILED: {e}", file=sys.stderr)
            return 1
        print(f"  done: {n} file(s) in {time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
