"""Assemble a BandRadiation scheme for a gas mixture from the data on disk.

    rad, notes = band_radiation_for(mixture, cia_dir="data/cia", ktable_dir="data/ktables")

* CIA: every ``<A>-<B>_*.cia`` file in ``cia_dir`` whose two gases are both in the mixture
  (the newest file per pair if there are several).
* Line absorption: for every gas in the mixture, a k-table file in ``ktable_dir`` whose
  name starts with the ExoMol isotopologue name (``1H2-16O__``, ``12C-16O2__`` ...) or
  with ``<gas>__``. The gas tables are regridded to the model bands on a common (p, T)
  grid and mixed by random overlap, weighted by mass fraction, once at setup.
* Rayleigh scattering for the whole mixture.
* With ``water_vapour=True`` (a water cycle): the H2O table is not mixed in at a fixed
  amount; instead the mixture is precomputed on a grid of vapour mass fractions
  (ktable.KTableQ), so that the model's own humidity sets the water vapour absorption.
  H2O in the fixed composition is then ignored for the lines. The water vapour
  continuum (MT_CKD) is not included yet.

``notes`` lists what was found and what is missing, so the GUI / log can tell the user
which absorbers the run actually has.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from exogcm.radiation import exomol
from exogcm.radiation.bands import DEFAULT_EDGES, BandSet
from exogcm.radiation.continuum import rayleigh_cross_section
from exogcm.radiation.hitran_cia import band_average, read_cia
from exogcm.radiation.ktable import mix_random_overlap, mix_with_vapour
from exogcm.radiation.scheme import BandRadiation
from exogcm.species import SPECIES, Mixture

EXOMOL_NAMES = {"H2O": "1H2-16O", "CO2": "12C-16O2", "CH4": "12C-1H4", "NH3": "14N-1H3",
                "CO": "12C-16O", "SO2": "32S-16O2", "H2S": "1H2-32S", "N2O": "14N2-16O",
                "O3": "16O3", "HCN": "1H-12C-14N"}

P_GRID = np.geomspace(1.0, 1.0e7, 15)               # Pa: 1e-5 .. 100 bar
T_GRID = np.arange(50.0, 1001.0, 50.0)              # K


def find_cia_files(cia_dir, gases) -> dict[tuple[str, str], Path]:
    out: dict[tuple[str, str], Path] = {}
    for f in sorted(Path(cia_dir).glob("*.cia")):
        pair = f.name.split("_")[0].split("-")
        if len(pair) == 2 and pair[0] in gases and pair[1] in gases:
            out[(pair[0], pair[1])] = f                # sorted: the newest year wins
    return out


def find_ktable_file(ktable_dir, gas) -> Path | None:
    d = Path(ktable_dir)
    if not d.is_dir():
        return None
    prefixes = [f"{EXOMOL_NAMES[gas]}__"] if gas in EXOMOL_NAMES else []
    prefixes.append(f"{gas}__")
    for pre in prefixes:
        hits = sorted(d.glob(pre + "*.h5"))
        if hits:
            return hits[0]
    return None


def _read(reader, path, molar_mass_g):
    try:
        return reader(path, molar_mass_g=molar_mass_g)
    except TypeError:                                  # readers without the keyword (tests)
        return reader(path)


def band_radiation_for(mixture: Mixture, cia_dir=None, ktable_dir=None, edges=None,
                       ng: int = 8, t_star: float = 5772.0, t_max: float = 1000.0,
                       min_mole_fraction: float = 1e-8, reader=exomol.read,
                       water_vapour: bool = False, continuum_dir=None):
    """Return (BandRadiation, notes)."""
    edges = DEFAULT_EDGES if edges is None else np.asarray(edges, float)
    bands = BandSet.build(edges, ng=ng, t_max=max(t_max, 400.0))
    x = {g: float(v) for g, v in mixture.mole_fractions.items() if v >= min_mole_fraction}
    q = mixture.mass_fractions
    notes: list[str] = []

    cia = []
    if cia_dir is not None and Path(cia_dir).is_dir():
        for (a, b), f in find_cia_files(cia_dir, x).items():
            cia.append(band_average(read_cia(f), edges, T_GRID))
            notes.append(f"CIA {a}-{b}: {f.name}")
    else:
        notes.append("no CIA data directory")

    tables, weights = [], []
    for gas in x:
        if water_vapour and gas == "H2O":
            continue                                   # comes from the model's humidity
        f = find_ktable_file(ktable_dir, gas) if ktable_dir is not None else None
        if f is None:
            continue
        tables.append(exomol.regrid(_read(reader, f, SPECIES[gas].molar_mass * 1e3), bands,
                                     P_GRID, T_GRID))
        weights.append(q[gas])
        notes.append(f"lines {gas}: {f.name}")
    line_gases = {n.split()[1].rstrip(":") for n in notes if n.startswith("lines")}
    missing = [g for g in x if g in EXOMOL_NAMES and g not in line_gases
               and not (water_vapour and g == "H2O")]
    if missing:
        notes.append("no line data for " + ", ".join(missing) + " (their bands are transparent)")
    ktable = mix_random_overlap(tables, weights) if tables else None

    ktable_vapour = None
    if water_vapour:
        f = find_ktable_file(ktable_dir, "H2O") if ktable_dir is not None else None
        if f is None:
            notes.append("no line data for H2O: water vapour is transparent")
        else:
            h2o = exomol.regrid(_read(reader, f, SPECIES["H2O"].molar_mass * 1e3), bands,
                                P_GRID, T_GRID)
            ktable_vapour = mix_with_vapour(tables, weights, h2o)
            q = ktable_vapour.q
            notes.append(f"lines H2O (water vapour from the model, q {q[0]:.0e}-{q[-1]:.2g}): "
                         f"{f.name}")
    water_continuum = None
    if water_vapour:
        from exogcm.radiation.continuum import MTCKD_FILE, WaterContinuum
        f = Path(continuum_dir) / MTCKD_FILE if continuum_dir is not None else None
        if f is not None and f.exists():
            water_continuum = WaterContinuum.from_file(f, edges)
            notes.append(f"H2O continuum: {water_continuum.version or 'MT_CKD'} "
                         "(AER; Mlawer et al. 2012)")
        else:
            notes.append("no H2O continuum (tools/fetch_mtckd.sh): the 8-12 um window is "
                         "too transparent in moist air")

    rad = BandRadiation(bands=bands, ktable=ktable, mole_fractions=x,
                        molar_mass=mixture.molar_mass,
                        stellar_fractions=bands.stellar_fractions(t_star),
                        rayleigh_sigma=rayleigh_cross_section(edges, x), cia=tuple(cia),
                        ktable_vapour=ktable_vapour, water_continuum=water_continuum)
    return rad, notes
