"""Grid-point transport of water vapour: conservative, positive, constant-preserving.

The spectral transport of humidity (the PlaSim default with nqspec = 1) rings where q has
sharp gradients; in cold air, where saturation is tiny, the ringing gives relative humidity
jumping between 0 and 200 % from one grid point to the next (docs/developer-notes.md). PlaSim's
alternative (nqspec = 0) is S.-J. Lin's flux-form semi-Lagrangian scheme (tracermod.f90).
This module is a compact scheme in the same spirit, written for the GPU:

* q stays on the Gaussian grid and keeps the leapfrog structure of the model: q(t+dt) is
  q(t-dt) carried by the winds at t over 2 dt, so the physics and the Robert filter work
  exactly as for the other fields (the filter is a convex combination: it keeps q >= 0).
* Air mass dp = dsigma ps and water mass Q = q dp are carried together, by the same fluxes,
  in three one-dimensional steps (operator splitting: north-south, east-west, vertical);
  at the end q = Q / dp. A uniform q therefore stays exactly uniform.
* Each 1-D step is a conservative remap: the amount that crosses a cell face is the
  integral, over the region the wind sweeps through in 2 dt, of a piecewise-linear profile
  with monotonized-central (MC) limited slopes. The profile is never negative, so neither
  is the result, and the integral form allows any Courant number - which the east-west
  step needs, because the meridians converge at the poles.
* North-south cells are bounded by latitudes whose sines differ by the Gaussian weights, so
  the cell areas are exactly the quadrature weights of the model (dc.global_mean).
* At the poles a flow across the pole is a large east-west divergence cancelled by a
  large north-south convergence (each a few per cent of a cell's air per step). What the
  splitting leaves over there becomes vertical motion in the remap below, and it was as
  large as the true vertical motion: it mixed vapour down into the cold lowest layer, and
  the polar rows got two to three times the snowfall of their neighbours
  (docs/developer-notes.md). Three things keep the air mass of every row right:
  - the north-south step comes first, so the amount that crosses a latitude is taken from
    the fields before the east-west step has squeezed them (the east-west step cannot
    change the total of a row);
  - the amount crossing an edge is the flux v cos(lat) dt, not the area between the edge
    and the latitude the air left: that area assumes the air moved along the meridian,
    and for a flow across the pole it puts more air into the polar row than leaves it;
  - the cells of the row at each pole meet in a point and are far narrower than long (at
    T63 6 km by 290 km), so the flow fills them on one side and empties them on the other
    within a step (1 % of the column per step, differently on every level). After the
    horizontal steps the air mass along the row is therefore evened out by a small
    east-west shift (a third of a cell at most), which the water follows.
* Vertically the column is remapped from the layers left by the horizontal steps to sigma
  layers of the same column mass (a Lagrangian-remap step, any vertical Courant number).
* Last, a global fixer scales q so that the water mass with the model's own (spectral)
  surface pressure equals the transported water mass: water is conserved to round-off.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True, eq=False)
class TracerGeometry:
    radius: float
    dlon: float                # [rad]
    cos_lat: np.ndarray        # (nlat,) at the Gaussian latitudes, north to south
    weights: np.ndarray        # (nlat,) Gaussian weights, sum 2 (= cell area fractions x 2)
    sin_edge: np.ndarray       # (nlat + 1,) sin(latitude) of the cell edges, 1 ... -1
    lat_edge: np.ndarray       # (nlat + 1,) [rad]
    dsigma: np.ndarray         # (nlev,)

    @classmethod
    def build(cls, mu, weights, nlon: int, radius: float, dsigma) -> "TracerGeometry":
        mu = np.asarray(mu, float)
        w = np.asarray(weights, float)
        w = 2.0 * w / w.sum()
        s = np.concatenate([[1.0], 1.0 - np.cumsum(w)])
        s[-1] = -1.0
        return cls(radius=float(radius), dlon=2.0 * np.pi / nlon,
                   cos_lat=np.sqrt(1.0 - mu * mu), weights=w, sin_edge=s,
                   lat_edge=np.arcsin(np.clip(s, -1.0, 1.0)), dsigma=np.asarray(dsigma, float))


def _mc_slope(r, left, right):
    """Monotonized-central limited slope from the neighbours (left, right) of r."""
    a, b = r - left, right - r
    c = 0.5 * (a + b)
    m = jnp.minimum(jnp.minimum(2.0 * jnp.abs(a), 2.0 * jnp.abs(b)), jnp.abs(c))
    return jnp.where(a * b > 0, jnp.sign(c) * m, 0.0)


def _cumulative(m, s, X, periodic: bool):
    """Cumulative amount up to position X (in cell units along the last axis) of the
    piecewise-linear profile m_k + s_k (x - 1/2) in cell k, x in [0, 1]."""
    n = m.shape[-1]
    C = jnp.concatenate([jnp.zeros_like(m[..., :1]), jnp.cumsum(m, axis=-1)], axis=-1)
    kf = jnp.floor(X)
    if periodic:
        k = jnp.mod(kf, n).astype(jnp.int32)
        rings = (kf - k) / n
        base = rings * C[..., -1:]
    else:
        k = jnp.clip(kf, 0, n - 1).astype(jnp.int32)
        base = 0.0
    x = jnp.clip(X - k if not periodic else X - kf, 0.0, 1.0)
    Ck = jnp.take_along_axis(C, k, axis=-1)
    mk = jnp.take_along_axis(m, k, axis=-1)
    sk = jnp.take_along_axis(s, k, axis=-1)
    return base + Ck + mk * x + 0.5 * sk * (x * x - x)


def _remap_x(amounts, disp):
    """East-west step on a periodic row (last axis). amounts: list of (..., nlon) cell
    amounts; disp: (..., nlon) displacement [cells] of the west face of each cell."""
    n = disp.shape[-1]
    X = jnp.arange(n, dtype=disp.dtype) - disp                 # departure of each face
    out = []
    for m in amounts:
        s = _mc_slope(m, jnp.roll(m, 1, -1), jnp.roll(m, -1, -1))
        C_face = jnp.concatenate([jnp.zeros_like(m[..., :1]), jnp.cumsum(m, axis=-1)[..., :-1]],
                                 axis=-1)
        F = C_face - _cumulative(m, s, X, periodic=True)       # amount crossing eastward
        out.append(m + F - jnp.roll(F, -1, -1))
    return out


def _remap_y(geo: TracerGeometry, densities, v_edge, dt):
    """North-south step. densities: list of (..., nlat, nlon) amounts per unit area;
    v_edge: (..., nlat - 1, nlon) northward wind at the interior cell edges."""
    w = jnp.asarray(geo.weights)[:, None]
    sin_e = jnp.asarray(geo.sin_edge)
    # departure of each edge as sin(lat): the air that crosses the edge is v cos(lat) dt / a
    # of the sphere's area per unit longitude (see the module text on the poles)
    sd = jnp.clip(sin_e[1:-1][:, None]
                  - jnp.asarray(np.cos(geo.lat_edge[1:-1]))[:, None] * v_edge * dt / geo.radius,
                  -1.0, 1.0)
    # cell index (north to south) and area fraction of the departure points
    k = _cell_index(sd, sin_e)                                  # (..., nlat-1, nlon)
    wk = jnp.asarray(geo.weights)[k]
    Y = k + (sin_e[k] - sd) / wk                                # position in cell units
    Y = jnp.swapaxes(Y, -1, -2)                                 # (..., nlon, nlat-1)
    out = []
    for rho in densities:
        m = rho * w                                             # amounts
        r_n = jnp.concatenate([rho[..., :1, :], rho[..., :-1, :]], axis=-2)
        r_s = jnp.concatenate([rho[..., 1:, :], rho[..., -1:, :]], axis=-2)
        s = _mc_slope(rho, r_n, r_s) * w
        mT, sT = jnp.swapaxes(m, -1, -2), jnp.swapaxes(s, -1, -2)  # (..., nlon, nlat)
        C_edge = jnp.cumsum(mT, axis=-1)[..., :-1]              # amounts north of each edge
        F = C_edge - _cumulative(mT, sT, Y, periodic=False)     # southward amount
        z = jnp.zeros_like(F[..., :1])
        F = jnp.concatenate([z, F, z], axis=-1)
        mT = mT + F[..., :-1] - F[..., 1:]
        out.append(jnp.swapaxes(mT, -1, -2) / w)
    return out


def _level_polar_rows(dp, Q, passes: int = 2):
    """Even out the air mass along the row at each pole: a small east-west shift of the cell
    faces (the same conservative remap as the east-west step) that leaves every cell of the
    row with the row's mean air mass. The water moves with the air, so q keeps its pattern
    along the row and its bounds. (The second pass removes what the sloped profile of the
    first one leaves, about 1 % of the unevenness.)"""
    d = jnp.stack([dp[..., 0, :], dp[..., -1, :]], axis=-2)        # (..., 2, nlon)
    w = jnp.stack([Q[..., 0, :], Q[..., -1, :]], axis=-2)
    for _ in range(passes):
        excess = d - d.mean(-1, keepdims=True)
        west = jnp.cumsum(excess, axis=-1) - excess                # excess west of each face
        move = west.mean(-1, keepdims=True) - west                 # air to let past the face
        donor = jnp.where(move > 0, d, jnp.roll(d, 1, -1))         # the cell it comes from
        d, w = _remap_x([d, w], -move / donor)
    put = lambda full, rows: jnp.concatenate(                       # noqa: E731
        [rows[..., :1, :], full[..., 1:-1, :], rows[..., 1:, :]], axis=-2)
    return put(dp, d), put(Q, w)


def _cell_index(sd, sin_e):
    """Index of the north-to-south cell that contains sin(lat) = sd."""
    inner = sin_e[1:-1]
    return jnp.sum(sd[..., None] < inner, axis=-1).astype(jnp.int32)


def _remap_z(dp, Q, dsigma):
    """Vertical remap of the column (level axis 0) from layers dp to sigma layers of the
    same column mass. Returns (dp_new, Q_new)."""
    nlev = dp.shape[0]
    total = dp.sum(0)
    dp_new = jnp.asarray(dsigma)[:, None, None] * total[None]
    E_src = jnp.cumsum(dp, axis=0)[:-1]                         # inner source edges
    E_tgt = jnp.cumsum(dp_new, axis=0)[:-1]                     # inner target edges
    q = Q / dp
    q_up = jnp.concatenate([q[:1], q[:-1]], axis=0)
    q_dn = jnp.concatenate([q[1:], q[-1:]], axis=0)
    s = _mc_slope(q, q_up, q_dn) * dp                           # amount slopes
    # source layer containing each target edge, and the fraction of it above the edge
    k = jnp.sum(E_tgt[:, None] >= E_src[None, :], axis=1).astype(jnp.int32)   # (nlev-1, ...)
    E_top = jnp.concatenate([jnp.zeros_like(E_src[:1]), E_src], axis=0)       # layer tops
    dpk = jnp.take_along_axis(dp, k, axis=0)
    x = jnp.clip((E_tgt - jnp.take_along_axis(E_top, k, axis=0)) / dpk, 0.0, 1.0)
    CQ = jnp.concatenate([jnp.zeros_like(Q[:1]), jnp.cumsum(Q, axis=0)], axis=0)
    C = (jnp.take_along_axis(CQ, k, axis=0) + jnp.take_along_axis(Q, k, axis=0) * x
         + 0.5 * jnp.take_along_axis(s, k, axis=0) * (x * x - x))
    C = jnp.concatenate([jnp.zeros_like(C[:1]), C, CQ[-1:]], axis=0)
    return dp_new, C[1:] - C[:-1]


def transport(geo: TracerGeometry, q, ps0, u, v, dt, ps_target=None):
    """Carry q (nlev, nlat, nlon) [kg/kg] over dt [s] by the winds u, v [m/s] (cell
    centres), starting from surface pressure ps0 [Pa]. If ps_target (the model's surface
    pressure at the end) is given, q is scaled globally so that its water mass with
    ps_target equals the transported water mass."""
    ds = jnp.asarray(geo.dsigma)[:, None, None]
    dp = ds * ps0[None]
    Q = q * dp
    # north-south
    v_edge = 0.5 * (v[..., :-1, :] + v[..., 1:, :])
    dp, Q = _remap_y(geo, [dp, Q], v_edge, dt)
    # east-west (any Courant number)
    u_face = 0.5 * (u + jnp.roll(u, 1, -1))                     # west face of each cell
    dx = geo.radius * jnp.asarray(geo.cos_lat)[:, None] * geo.dlon
    dp, Q = _remap_x([dp, Q], u_face * dt / dx)
    # the air mass along the row at each pole is evened out
    dp, Q = _level_polar_rows(dp, Q)
    # vertical remap to sigma layers
    dp, Q = _remap_z(dp, Q, geo.dsigma)
    q_new = jnp.maximum(Q / dp, 0.0)
    if ps_target is not None:
        w = jnp.asarray(geo.weights)[:, None]
        water = jnp.sum(Q * w)
        water_new = jnp.sum(q_new * ds * ps_target[None] * w)
        q_new = q_new * jnp.where(water_new > 0, water / jnp.where(water_new > 0, water_new, 1.0),
                                  1.0)
    return q_new
