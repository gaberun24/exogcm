"""Read HITRAN collision-induced absorption (.cia) files and average them onto model bands.

File format (HITRAN CIA readme): a sequence of sets, each with a header line
    <pair> <numin> <numax> <npoints> <T> <max alpha> <resolution> <comments> <ref>
followed by npoints lines "wavenumber [cm-1]  alpha [cm5 molecule-2]".

A file may contain several spectral regions, each measured or computed at its own set of
temperatures, and sometimes one region is split over several sources with different
temperature ranges. Band averaging therefore works per region:

1. each set is integrated over every band: A_set[b] = integral alpha dnu over the overlap;
2. sets are grouped into regions (union of sets whose wavenumber ranges overlap by more
   than half of the shorter range);
3. within a region A is interpolated linearly in T on the target grid, held constant
   outside the region's temperature range (an approximation: CIA usually grows towards
   low T, so clamping underestimates it there);
4. regions are summed and divided by the band width: alpha_band(T).

Data source: https://hitran.org/cia/ ; please cite Terragni et al. (2025), JQSRT 347,
109631, and follow the HITRAN citation policy (https://hitran.org/citepolicy/).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from exogcm.radiation.continuum import CIATable


@dataclass(frozen=True)
class CIASet:
    pair: str
    T: float
    nu: np.ndarray          # cm-1
    alpha: np.ndarray       # cm5 molecule-2

    @property
    def range(self) -> tuple[float, float]:
        return float(self.nu[0]), float(self.nu[-1])


def read_cia(path: str | Path) -> list[CIASet]:
    lines = Path(path).read_text().splitlines()
    sets, i = [], 0
    while i < len(lines):
        head = lines[i].split()
        if not head:
            i += 1
            continue
        pair, n, T = head[0], int(head[3]), float(head[4])
        data = np.loadtxt(lines[i + 1:i + 1 + n])
        sets.append(CIASet(pair=pair, T=T, nu=data[:, 0], alpha=np.maximum(data[:, 1], 0.0)))
        i += 1 + n
    return sets


def _band_integrals(s: CIASet, edges: np.ndarray) -> np.ndarray:
    """integral of alpha over each band (trapezoid on the set's own grid, clipped)."""
    out = np.zeros(edges.size - 1)
    for b in range(edges.size - 1):
        lo, hi = max(edges[b], s.nu[0]), min(edges[b + 1], s.nu[-1])
        if hi <= lo:
            continue
        inner = (s.nu > lo) & (s.nu < hi)
        nu = np.concatenate([[lo], s.nu[inner], [hi]])
        a = np.interp(nu, s.nu, s.alpha)
        out[b] = np.trapezoid(a, nu)
    return out


def _regions(sets: list[CIASet]) -> list[list[int]]:
    parent = list(range(len(sets)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a0, a1 = sets[i].range
            b0, b1 = sets[j].range
            overlap = min(a1, b1) - max(a0, b0)
            if overlap > 0.5 * min(a1 - a0, b1 - b0):
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(sets)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def band_average(sets: list[CIASet], edges_cm, T_grid) -> CIATable:
    edges = np.asarray(edges_cm, dtype=np.float64)
    T_grid = np.asarray(T_grid, dtype=np.float64)
    widths = np.diff(edges)
    total = np.zeros((T_grid.size, edges.size - 1))
    for region in _regions(sets):
        Ts = np.array([sets[i].T for i in region])
        A = np.array([_band_integrals(sets[i], edges) for i in region])   # (nset, nb)
        order = np.argsort(Ts)
        Ts, A = Ts[order], A[order]
        # several sets at the same T: average them
        uT = np.unique(Ts)
        uA = np.array([A[Ts == t].mean(axis=0) for t in uT])
        for b in range(edges.size - 1):
            total[:, b] += np.interp(T_grid, uT, uA[:, b])
    a, b = sets[0].pair.split("-")
    return CIATable(pair=(a, b), T=T_grid, alpha=total / widths[None, :])


def load_cia_directory(directory: str | Path, edges_cm, T_grid=None) -> tuple[CIATable, ...]:
    """Band-average every .cia file in a directory."""
    T_grid = np.arange(50.0, 1001.0, 10.0) if T_grid is None else T_grid
    out = []
    for f in sorted(Path(directory).glob("*.cia")):
        out.append(band_average(read_cia(f), edges_cm, T_grid))
    return tuple(out)
