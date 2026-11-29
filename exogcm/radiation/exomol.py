"""Read high-resolution correlated-k tables (ExoMolOP / petitRADTRANS HDF5) and regrid
them onto the model bands.

ExoMolOP (Chubb et al. 2021, A&A 646, A21; data licence CC BY-SA 4.0) distributes
k-tables at R = 1000 between 0.3 and 50 um as ``*.ktable.petitRADTRANS.h5``. The exact
dataset layout is not documented in one place, so the reader is tolerant:

* dataset names are looked up from a list of known aliases (``kcoeff``, ``bin_edges``,
  ``p``, ``t``, ``samples``/``weights`` ...);
* the axis order of the k array is found by matching its shape against the lengths of
  the pressure, temperature, wavenumber-bin and g axes;
* units (checked on the 2025 ExoMolOP files, see docs/developer-notes.md): k ``kcoeff`` in cm2 per
  molecule with axes (p, T, wavenumber bin, g), p in bar, T in K, ``bin_edges`` in cm-1
  ascending, ``samples``/``weights`` the g quadrature. ``mol_mass`` is stored as an
  integer, so the species table's molar mass is used when given.

Run ``python -m exogcm.radiation.exomol <file.h5>`` to print a file's layout and check
these assumptions before using a new file.

Regridding to model bands: for every (p, T) and model band, all fine (bin, g) values that
fall into the band are pooled with weights (overlap width x fine g-weight), sorted, and
rebinned onto the model g quadrature (exogcm.radiation.ktable.rebin). Bands without
coverage get k = 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from exogcm.radiation.bands import BandSet
from exogcm.radiation.ktable import K_MIN, KTable, rebin

AVOGADRO = 6.02214076e23

ALIASES = {
    "k": ("kcoeff", "kcoeffs", "k", "ktable", "xsecarr"),
    "edges": ("bin_edges", "wnedges", "wavenumber_edges"),
    "centres": ("bin_centers", "bin_centres", "wns", "wavenumbers"),
    "p": ("p", "pressures", "P"),
    "T": ("t", "temperatures", "T"),
    "g": ("samples", "g_gauss", "ggrid", "g"),
    "gw": ("weights", "weights_gauss", "gweights"),
    "mol_mass": ("mol_mass", "molecular_mass", "molar_mass"),
}


@dataclass(frozen=True)
class FineKTable:
    """A k-table as read from file, in SI pressure and m2/kg."""
    p: np.ndarray          # (np,) Pa, ascending
    T: np.ndarray          # (nT,) K, ascending
    edges: np.ndarray      # (nw+1,) cm-1, ascending
    k: np.ndarray          # (np, nT, nw, ng) m2 per kg of the absorber
    gw: np.ndarray         # (ng,)
    name: str = ""


def _get(m, what):
    for key in ALIASES[what]:
        if key in m:
            return np.asarray(m[key])
    return None


def parse(m, name: str = "", molar_mass_g: float | None = None) -> FineKTable:
    """Build a FineKTable from a mapping of arrays (an open h5py.File or a dict)."""
    k, p, T = _get(m, "k"), _get(m, "p"), _get(m, "T")
    if k is None or p is None or T is None:
        raise KeyError(f"{name}: k, p or T dataset not found (have {sorted(m.keys())})")
    edges = _get(m, "edges")
    if edges is None:
        c = _get(m, "centres")
        if c is None:
            raise KeyError(f"{name}: no bin edges or centres")
        mid = 0.5 * (c[1:] + c[:-1])
        edges = np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])
    gw = _get(m, "gw")
    if gw is None:
        raise KeyError(f"{name}: no g weights")
    mm = molar_mass_g                            # preferred: files store an integer mass
    if mm is None:
        mm = _get(m, "mol_mass")
        mm = float(np.ravel(mm)[0]) if mm is not None else None
    if mm is None:
        raise KeyError(f"{name}: molar mass not in file, pass molar_mass_g")

    p, T, edges, gw = (np.ravel(a).astype(np.float64) for a in (p, T, edges, gw))
    lengths = {"p": p.size, "T": T.size, "w": edges.size - 1, "g": gw.size}
    # axis order: match the shape, preferring (p, T, w, g) when lengths coincide
    axes, free = [], ["p", "T", "w", "g"]
    for n in k.shape:
        hit = next((a for a in free if lengths[a] == n), None)
        if hit is None:
            raise ValueError(f"{name}: k shape {k.shape} does not match {lengths}")
        axes.append(hit)
        free.remove(hit)
    k = np.transpose(np.asarray(k, dtype=np.float64), [axes.index(a) for a in "pTwg"])

    if edges[0] > edges[-1]:                     # descending wavenumbers
        edges = edges[::-1]
        k = k[:, :, ::-1]
    if p[0] > p[-1]:
        p, k = p[::-1], k[::-1]
    if T[0] > T[-1]:
        T, k = T[::-1], k[:, ::-1]
    gw = gw / gw.sum()
    to_si = 1e-4 * AVOGADRO / (mm * 1e-3)        # cm2/molecule -> m2/kg
    return FineKTable(p=p * 1e5, T=T, edges=edges, k=np.maximum(k, 0.0) * to_si, gw=gw, name=name)


def read(path: str | Path, molar_mass_g: float | None = None) -> FineKTable:
    import h5py                                  # optional dependency
    path = Path(path)
    with h5py.File(path, "r") as f:
        return parse(f, name=path.name.split("__")[0], molar_mass_g=molar_mass_g)


def _interp_pT(fine: FineKTable, p_grid, T_grid) -> np.ndarray:
    """Bilinear in (log p, T) on log k, clamped at the table edges: (np', nT', nw, ng)."""
    lk = np.log(np.maximum(fine.k, K_MIN))
    lp = np.log(fine.p)

    def weights(x, grid):
        x = np.clip(x, grid[0], grid[-1])
        i = np.clip(np.searchsorted(grid, x) - 1, 0, grid.size - 2)
        return i, (x - grid[i]) / (grid[i + 1] - grid[i])

    if fine.p.size > 1:
        i, fp = weights(np.log(p_grid), lp)
        lk = lk[i] * (1 - fp)[:, None, None, None] + lk[i + 1] * fp[:, None, None, None]
    else:
        lk = np.repeat(lk, len(p_grid), axis=0)
    if fine.T.size > 1:
        j, ft = weights(np.asarray(T_grid, float), fine.T)
        lk = lk[:, j] * (1 - ft)[None, :, None, None] + lk[:, j + 1] * ft[None, :, None, None]
    else:
        lk = np.repeat(lk, len(T_grid), axis=1)
    k = np.exp(lk)
    return np.where(k <= K_MIN * 1.0001, 0.0, k)


def regrid(fine: FineKTable, bands: BandSet, p_grid=None, T_grid=None) -> KTable:
    """Fine table -> KTable on the model bands and g quadrature (and a common p, T grid)."""
    p_grid = fine.p if p_grid is None else np.asarray(p_grid, float)
    T_grid = fine.T if T_grid is None else np.asarray(T_grid, float)
    k = _interp_pT(fine, p_grid, T_grid)                      # (np, nT, nw, ngf)
    lo, hi = fine.edges[:-1], fine.edges[1:]
    out = np.zeros((p_grid.size, T_grid.size, bands.nb, bands.ng))
    for b in range(bands.nb):
        overlap = np.clip(np.minimum(hi, bands.edges[b + 1]) - np.maximum(lo, bands.edges[b]), 0, None)
        sel = overlap > 0
        if not sel.any():
            continue
        width = bands.edges[b + 1] - bands.edges[b]
        coverage = overlap[sel].sum() / width               # uncovered part counts as k = 0
        w = (overlap[sel][:, None] * fine.gw[None, :]).ravel()
        if coverage < 1.0:
            w = np.concatenate([w, [width - overlap[sel].sum()]])
        for a in range(p_grid.size):
            for c in range(T_grid.size):
                vals = k[a, c, sel].ravel()
                if coverage < 1.0:
                    vals = np.concatenate([vals, [0.0]])
                out[a, c, b] = rebin(vals, w, bands.gw)
    return KTable(p=p_grid, T=T_grid, k=out, gw=bands.gw, name=fine.name)


def describe(path: str | Path) -> str:
    """Human-readable layout of an HDF5 file (datasets, shapes, attributes)."""
    import h5py
    lines = []
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                info = f"{name}: shape {obj.shape} {obj.dtype}"
                if obj.size <= 4:
                    info += f" = {obj[()]!r}"
                lines.append(info)
            for k, v in obj.attrs.items():
                lines.append(f"  @{name}.{k} = {v!r}")
        f.visititems(visit)
        for k, v in f.attrs.items():
            lines.append(f"@{k} = {v!r}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    for arg in sys.argv[1:]:
        print(f"== {arg}\n{describe(arg)}")
        t = read(arg)
        print(f"parsed: p {t.p[0]:.3g}-{t.p[-1]:.3g} Pa ({t.p.size}), T {t.T[0]:.0f}-{t.T[-1]:.0f} K "
              f"({t.T.size}), {t.edges.size - 1} bins {t.edges[0]:.1f}-{t.edges[-1]:.1f} cm-1, "
              f"ng {t.gw.size}, median k {np.median(t.k):.3g} m2/kg")
