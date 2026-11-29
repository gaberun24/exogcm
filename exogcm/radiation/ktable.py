"""Correlated-k tables: storage, interpolation and random-overlap mixing.

A table holds k [m2 per kg of the absorber] on a (pressure, temperature) grid for each band
and g-point: shape (np, nT, nb, ng). Interpolation is bilinear in (log10 p, T) on log k.

Mixing several gases into one table for a given composition uses the random-overlap
method with resorting and rebinning (Lacis & Oinas 1991; Amundsen et al. 2017): for each
(p, T, band) the k-distributions of two gases are combined pairwise (ng x ng values with
weights w_i w_j), sorted, and rebinned onto the g quadrature. Because ExoGCM's
background composition is fixed during a run, this is done once at setup (in NumPy).

Water vapour varies in space and time (M5 step 4b). For it the mixture is precomputed on a
grid of vapour mass fractions q (:class:`KTableQ`, :func:`mix_with_vapour`): at every grid
value the background gases (mass fractions scaled by 1 - q) and water vapour (q) are mixed
by random overlap as above, and at run time log k is interpolated trilinearly in
(log10 p, T, log10 q).
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

K_MIN = 1e-30


@dataclass(frozen=True)
class KTable:
    p: np.ndarray          # (np,) pressures [Pa], ascending
    T: np.ndarray          # (nT,) temperatures [K], ascending
    k: np.ndarray          # (np, nT, nb, ng) [m2/kg]
    gw: np.ndarray         # (ng,) g weights
    name: str = ""

    @classmethod
    def gray(cls, k_value: float, nb: int, gw, name="gray") -> "KTable":
        """A pressure- and temperature-independent gray table (for tests)."""
        gw = np.asarray(gw)
        k = np.full((2, 2, nb, gw.size), float(k_value))
        return cls(p=np.array([1e-2, 1e8]), T=np.array([10.0, 3000.0]), k=k, gw=gw, name=name)

    def interp(self, p, T):
        """k at arbitrary p [Pa], T [K]: returns p.shape + (nb, ng) (JAX)."""
        lp = jnp.log10(jnp.asarray(self.p))
        tt = jnp.asarray(self.T)
        lk = jnp.log(jnp.maximum(jnp.asarray(self.k), K_MIN))
        x = jnp.clip(jnp.log10(jnp.maximum(p, 1e-10)), lp[0], lp[-1])
        y = jnp.clip(T, tt[0], tt[-1])
        i = jnp.clip(jnp.searchsorted(lp, x) - 1, 0, lp.size - 2)
        j = jnp.clip(jnp.searchsorted(tt, y) - 1, 0, tt.size - 2)
        fx = ((x - lp[i]) / (lp[i + 1] - lp[i]))[..., None, None]
        fy = ((y - tt[j]) / (tt[j + 1] - tt[j]))[..., None, None]
        v = (lk[i, j] * (1 - fx) * (1 - fy) + lk[i + 1, j] * fx * (1 - fy)
             + lk[i, j + 1] * (1 - fx) * fy + lk[i + 1, j + 1] * fx * fy)
        return jnp.exp(v)


def rebin(k_values: np.ndarray, weights: np.ndarray, gw: np.ndarray) -> np.ndarray:
    """Sort k with weights and rebin onto a g quadrature with weights gw (all 1-D)."""
    order = np.argsort(k_values)
    ks, ws = k_values[order], weights[order]
    G = np.concatenate([[0.0], np.cumsum(ws)])
    F = np.concatenate([[0.0], np.cumsum(ks * ws)])
    G /= G[-1]
    F /= np.sum(ws)
    E = np.concatenate([[0.0], np.cumsum(gw)])
    E /= E[-1]
    Fi = np.interp(E, G, F)
    return np.diff(Fi) / gw


def mix_random_overlap(tables: list[KTable], mass_fractions: list[float]) -> KTable:
    """Combine gas tables (on the same p, T, band and g grids) into one table per kg of air."""
    if not tables:
        raise ValueError("no tables")
    t0 = tables[0]
    for t in tables[1:]:
        if t.k.shape != t0.k.shape or not (np.allclose(t.p, t0.p) and np.allclose(t.T, t0.T)):
            raise ValueError("tables must share the same grids (regrid first)")
    gw = t0.gw
    mix = mass_fractions[0] * t0.k
    for t, q in zip(tables[1:], mass_fractions[1:]):
        other = q * t.k
        out = np.empty_like(mix)
        wpair = np.outer(gw, gw).ravel()
        for a in range(mix.shape[0]):
            for b in range(mix.shape[1]):
                for c in range(mix.shape[2]):
                    pair = (mix[a, b, c][:, None] + other[a, b, c][None, :]).ravel()
                    out[a, b, c] = rebin(pair, wpair, gw)
        mix = out
    return KTable(p=t0.p, T=t0.T, k=mix, gw=gw, name="+".join(t.name for t in tables))


# water vapour mass fractions of the KTableQ grid: 1e-7 ... 0.32, half a decade apart
Q_GRID = 10.0 ** np.arange(-7.0, -0.25, 0.5)


@dataclass(frozen=True)
class KTableQ:
    """Mixture table per kg of moist air with the water vapour mass fraction as a third
    axis: k (np, nT, nq, nb, ng) [m2/kg]."""
    p: np.ndarray
    T: np.ndarray
    q: np.ndarray          # (nq,) vapour mass fractions, ascending
    k: np.ndarray
    gw: np.ndarray
    name: str = ""

    def interp(self, p, T, q):
        """k at p [Pa], T [K], q [kg/kg] (q clipped to the grid): p.shape + (nb, ng)."""
        lp = jnp.log10(jnp.asarray(self.p))
        tt = jnp.asarray(self.T)
        lq = jnp.log10(jnp.asarray(self.q))
        lk = jnp.log(jnp.maximum(jnp.asarray(self.k), K_MIN))
        x = jnp.clip(jnp.log10(jnp.maximum(p, 1e-10)), lp[0], lp[-1])
        y = jnp.clip(T, tt[0], tt[-1])
        z = jnp.clip(jnp.log10(jnp.maximum(q, 1e-30)), lq[0], lq[-1])
        i = jnp.clip(jnp.searchsorted(lp, x) - 1, 0, lp.size - 2)
        j = jnp.clip(jnp.searchsorted(tt, y) - 1, 0, tt.size - 2)
        m = jnp.clip(jnp.searchsorted(lq, z) - 1, 0, lq.size - 2)
        fx = ((x - lp[i]) / (lp[i + 1] - lp[i]))[..., None, None]
        fy = ((y - tt[j]) / (tt[j + 1] - tt[j]))[..., None, None]
        fz = ((z - lq[m]) / (lq[m + 1] - lq[m]))[..., None, None]
        v = 0.0
        for di, wx in ((0, 1 - fx), (1, fx)):
            for dj, wy in ((0, 1 - fy), (1, fy)):
                for dm, wz in ((0, 1 - fz), (1, fz)):
                    v = v + lk[i + di, j + dj, m + dm] * (wx * wy * wz)
        return jnp.exp(v)


def mix_with_vapour(tables: list[KTable], mass_fractions: list[float], vapour: KTable,
                    q_grid=Q_GRID) -> KTableQ:
    """Mixture of the background gas tables (mass fractions of the dry air) and water
    vapour on the vapour grid q_grid. All tables on the same grids (regrid first)."""
    ks = []
    for qv in q_grid:
        mix = mix_random_overlap(list(tables) + [vapour],
                                 [w * (1.0 - qv) for w in mass_fractions] + [float(qv)])
        ks.append(mix.k)
    return KTableQ(p=vapour.p, T=vapour.T, q=np.asarray(q_grid, float),
                   k=np.stack(ks, axis=2), gw=vapour.gw,
                   name="+".join([t.name for t in tables] + [vapour.name]))
