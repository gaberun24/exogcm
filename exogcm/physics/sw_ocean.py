"""Multi-layer, thermodynamically active shallow-water ocean (JAX port of Gábor Hájas's
``otletek/foldi_ocean/ocean_core.py``, final version of 2026-11-28 (md5 1d354adc...); the equations, numerics and defaults are
his, see that module and its TOBBRETEG.md).

N active layers (k = 1 at the top ... N) float on a resting, infinitely deep abyss at
T_abyss. Per layer: u_k, v_k [m/s] on an Arakawa C grid (u on the east face, v on the south
face of a cell), thickness h_k [m] and temperature T_k [K] at cell centres. Buoyancy
b_k = g alpha (T_k - T_abyss) (floored at g alpha b_min in the pressure); pressure gradient
of inhomogeneous layers (Ripa 1995): D_k = h_1 + ... + h_k, M_k = b_k D_k + sum_{j>k} b_j h_j,
PGF_k = -grad M_k + (D_k - h_k/2) grad b_k. Vector-invariant momentum with Sadourny's (1975)
energy-conserving Coriolis term, Munk viscosity, wind stress on layer 1, friction between
layers and towards the abyss; mass and heat in flux form with upwind thickness and
temperature on the faces. Water between the layers: entrainment from below where a layer is
thinner than hmin; the area-mean thickness is slowly restored to the rest thickness (down
if thicker, and from below if thinner: ``restore_both_ways``); local sinking where a layer
is not lighter than the one below (deep-water formation, ``tau_sink_days``); the exchanged
water carries its source layer's momentum. Shear mixing: where the bulk Richardson number
of an interface falls below ``ri_crit`` the friction between the two layers grows (Price,
Weller and Pinkel 1986), which bounds the wind-driven flow on slowly rotating planets. After each step convection between layers and
the freezing limit T_1 >= T_freeze (the deficit is returned as frazil heat [J m-2]).

Grid: latitude-longitude, walls at +-max_lat, rows SOUTH TO NORTH, columns eastward from
-180 deg; coasts no-slip. SI units; radius, rotation and gravity are parameters.

Only the "energy" Coriolis and "upwind" flux options of the numpy core are ported (the
"legacy"/"centred" ones exist there for its regression tests).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

DAY = 86400.0
YEAR = 365.25 * DAY


@dataclass(frozen=True)
class SWParams:
    n_layers: int = 2
    H: tuple = (150.0, 600.0)
    hmin: tuple = (50.0, 100.0)
    T_init: tuple = (293.0, 283.0)
    T_abyss: float = 275.0
    T_freeze: float = 271.25
    alpha: float = 2.0e-4
    rho0: float = 1025.0
    cp: float = 3990.0
    gravity: float = 9.81
    radius: float = 6.371e6
    omega: float = 7.292e-5
    A: float | None = None
    kappa_h: float = 500.0
    kappa_T: float = 1000.0
    r_bottom_days: float = 300.0
    r_interface_days: float = 100.0
    tau_entrain_days: float = 5.0
    tau_detrain_years: float = 10.0
    b_min_kelvin: float = 0.5
    tau_sink_days: float = 30.0        # local sinking (deep-water formation); math.inf: off
    restore_both_ways: bool = True     # the mean thickness is restored from below too
    ri_crit: float = 0.65              # shear mixing: critical bulk Richardson number; 0: off
    tau_shear_hours: float = 6.0       # time scale of the shear mixing


def largest_basin(sea):
    """Only the largest connected sea (basins across 180 deg joined)."""
    from scipy import ndimage
    lab, n = ndimage.label(sea)
    if n == 0:
        return sea.copy()
    parent = list(range(n + 1))

    def root(a):
        while parent[a] != a:
            a = parent[a]
        return a
    for j in range(sea.shape[0]):
        if lab[j, 0] and lab[j, -1]:
            parent[root(lab[j, 0])] = root(lab[j, -1])
    lab = np.vectorize(root)(lab)
    main = np.bincount(lab.ravel())[1:].argmax() + 1
    return lab == main


def basins(sea, min_cells: int = 1):
    """The connected seas with at least ``min_cells`` cells (joined across 180 deg), largest
    first. Returns (label, n): label is 0 ... n-1 on their cells and -1 elsewhere (land and
    the seas that are too small)."""
    from scipy import ndimage
    lab, n = ndimage.label(sea)
    parent = list(range(n + 1))

    def root(a):
        while parent[a] != a:
            a = parent[a]
        return a
    for j in range(sea.shape[0]):
        if lab[j, 0] and lab[j, -1]:
            parent[root(lab[j, 0])] = root(lab[j, -1])
    lab = np.vectorize(root)(lab) if n else lab
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    keep = [i for i, c in sorted(zip(ids, counts), key=lambda x: -x[1]) if c >= max(1, int(min_cells))]
    out = np.full(sea.shape, -1, int)
    for k, i in enumerate(keep):
        out[lab == i] = k
    return out, len(keep)


@dataclass(frozen=True, eq=False)
class SWGrid:
    res_deg: float
    max_lat: float
    nlat: int
    nlon: int
    latc: np.ndarray
    latv: np.ndarray
    lonc: np.ndarray
    cosc: np.ndarray
    cosv: np.ndarray
    dy: float
    dxc: np.ndarray
    dxv: np.ndarray
    fc: np.ndarray
    fv: np.ndarray
    sea: np.ndarray
    tm: np.ndarray
    mu: np.ndarray
    mv: np.ndarray
    corner: np.ndarray
    area: np.ndarray
    Au: np.ndarray
    Av: np.ndarray
    A0: float
    # several separate seas (min_basin_cells): the sea of each cell (0 ... n-1, -1 on land)
    # and the areas of the seas; each sea keeps its own mean layer thickness
    basin: np.ndarray | None = None
    n_basins: int = 1
    basin_area: np.ndarray | None = None

    @staticmethod
    def build(res_deg, max_lat, sea_mask, params: SWParams, keep_largest_basin=True,
              min_basin_cells: int | None = None):
        """``min_basin_cells``: keep every connected sea of at least this many cells (each
        flows by itself); None: only the largest one (``keep_largest_basin``) or, with that
        off, the mask as it is, treated as one sea."""
        R, Om = params.radius, params.omega
        dl = math.radians(res_deg)
        nlat = int(round(2 * max_lat / res_deg))
        nlon = int(round(360 / res_deg))
        sea = np.asarray(sea_mask, bool)
        assert sea.shape == (nlat, nlon), (sea.shape, (nlat, nlon))
        label, n_basins = None, 1
        if min_basin_cells is not None:
            label, n_basins = basins(sea, min_basin_cells)
            sea = label >= 0
        elif keep_largest_basin:
            sea = largest_basin(sea)
        latc = np.radians(-max_lat + res_deg * (np.arange(nlat) + 0.5))
        latv = np.radians(-max_lat + res_deg * np.arange(nlat + 1))
        lonc = np.radians(-180 + res_deg * (np.arange(nlon) + 0.5))
        cosc, cosv = np.cos(latc)[:, None], np.cos(latv)[:, None]
        tm = sea.astype(np.float64)
        mu = tm * np.roll(tm, -1, axis=1)
        mv = np.zeros((nlat + 1, nlon))
        mv[1:-1] = tm[1:] * tm[:-1]
        pad = np.zeros((nlat + 2, nlon))
        pad[1:-1] = tm
        corner = ((pad[1:] + pad[:-1] + np.roll(pad[1:], 1, 1) + np.roll(pad[:-1], 1, 1)) > 0
                  ).astype(np.float64)
        A0 = params.A if params.A is not None else 2.0e5 * (res_deg / 1.0) ** 2
        Au = A0 * (cosc / math.cos(math.radians(35))) ** 2
        Av = A0 * (cosv / math.cos(math.radians(35))) ** 2
        area = (R * R * dl * dl * cosc) * tm
        basin_area = None
        if n_basins > 1:
            basin_area = np.bincount(label[sea], weights=area[sea], minlength=n_basins)
        else:
            label, n_basins = None, 1
        return SWGrid(res_deg, max_lat, nlat, nlon, latc, latv, lonc, cosc, cosv, R * dl,
                      R * cosc * dl, R * cosv * dl, 2 * Om * np.sin(latc)[:, None],
                      2 * Om * np.sin(latv)[:, None], sea, tm, mu, mv, corner, area, Au, Av,
                      float(A0), label, n_basins, basin_area)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SWState:
    u: jax.Array        # (N, nlat, nlon)
    v: jax.Array        # (N, nlat+1, nlon)
    h: jax.Array        # (N, nlat, nlon)
    T: jax.Array        # (N, nlat, nlon) [K]


def initial_state(grid: SWGrid, p: SWParams, T_top=None, dtype=jnp.float64) -> SWState:
    """Rest state with the rest thicknesses; T_top: optional (nlat, nlon) start temperature of
    the top layer (the lower layers keep their T_init offsets below it, but not below the
    freezing point)."""
    N, nlat, nlon = p.n_layers, grid.nlat, grid.nlon
    H = np.asarray(p.H, float)[:N]
    T = np.asarray(p.T_init, float)[:N][:, None, None] * np.ones((N, nlat, nlon))
    if T_top is not None:
        T = T - T[0:1] + np.asarray(T_top, float)[None]
        T[1:] = np.minimum(np.maximum(T[1:], p.T_freeze), T[0:1])
    return SWState(u=jnp.zeros((N, nlat, nlon), dtype), v=jnp.zeros((N, nlat + 1, nlon), dtype),
                   h=jnp.asarray(H[:, None, None] * np.ones((N, nlat, nlon)), dtype),
                   T=jnp.asarray(T, dtype))


# ------------------------------------------------------------------ operators

def _a(x, ref):
    return jnp.asarray(x, ref.dtype)


def _ddx_c2u(a, g):
    return (jnp.roll(a, -1, -1) - a) / _a(g.dxc, a)


def _vpad(inner, edge=0.0):
    """Inner v-rows (..., nlat-1, nlon) -> (..., nlat+1, nlon) with ``edge`` on the walls."""
    pad = [(0, 0)] * (inner.ndim - 2) + [(1, 1), (0, 0)]
    return jnp.pad(inner, pad, constant_values=edge)


def _ddy_c2v(a, g):
    return _vpad((a[..., 1:, :] - a[..., :-1, :]) / g.dy)


def _avg_u(a):
    return 0.5 * (a + jnp.roll(a, -1, -1))


def _avg_v(a, edge=0.0):
    return _vpad(0.5 * (a[..., 1:, :] + a[..., :-1, :]), edge)


def _div(Fx, Fy, g):
    cosv, cosc = _a(g.cosv, Fx), _a(g.cosc, Fx)
    return (Fx - jnp.roll(Fx, 1, -1)) / _a(g.dxc, Fx) + \
        (Fy[..., 1:, :] * cosv[1:] - Fy[..., :-1, :] * cosv[:-1]) / (g.dy * cosc)


def _sum4(a):
    pad = [(0, 0)] * (a.ndim - 2) + [(1, 1), (0, 0)]
    P = jnp.pad(a, pad)
    s = P[..., 1:, :] + P[..., :-1, :]
    return s + jnp.roll(s, 1, -1)


def _zeta(u, v, g):
    cosc = _a(g.cosc, u)
    pad = [(0, 0)] * (u.ndim - 2) + [(1, 1), (0, 0)]
    upad = jnp.pad(jnp.roll(u, 1, -1) * cosc, pad)
    return ((v - jnp.roll(v, 1, -1)) / _a(g.dxv, u)
            - (upad[..., 1:, :] - upad[..., :-1, :]) / g.dy / jnp.maximum(_a(g.cosv, u), 1e-6)) \
        * _a(g.corner, u)


def _buoyancy(T, p):
    b = p.gravity * p.alpha * (T - p.T_abyss)
    return b, jnp.maximum(b, p.gravity * p.alpha * p.b_min_kelvin)


def _montgomery(h, bp):
    D = jnp.cumsum(h, axis=0)
    bh = bp * h
    above = jnp.cumsum(bh[::-1], axis=0)[::-1] - bh
    return D, bp * D + above


def _face_h(h, u, v):
    hu = jnp.where(u > 0, h, jnp.roll(h, -1, -1))
    hv = _vpad(jnp.where(v[..., 1:-1, :] > 0, h[..., :-1, :], h[..., 1:, :]))
    return hu, hv


def _upwind_T(T, Fx, Fy):
    Tx = jnp.where(Fx > 0, T, jnp.roll(T, -1, -1))
    Ty = _vpad(jnp.where(Fy[..., 1:-1, :] > 0, T[..., :-1, :], T[..., 1:, :]))
    return Tx, Ty


# ------------------------------------------------------------------ tendencies

def _tend(s: SWState, taux, tauy, Q, g: SWGrid, p: SWParams):
    """(du, dv, dh, d(hT)) and, for the budget, the volume and heat exchanged with the abyss
    and the surface heat [m3/s, W, W]."""
    u, v, h, T = s.u, s.v, s.h, s.T
    N = p.n_layers
    tm = _a(g.tm, h)
    mu, mv = _a(g.mu, h), _a(g.mv, h)
    hfu, hfv = _face_h(h, u, v)
    Fx_adv, Fy_adv = hfu * u, hfv * v
    Fx = Fx_adv - p.kappa_h * mu * _ddx_c2u(h, g)
    Fy = Fy_adv - p.kappa_h * mv * _ddy_c2v(h, g)
    dh = -_div(Fx, Fy, g)
    Tx, Ty = _upwind_T(T, Fx, Fy)
    Gx = Fx * Tx - p.kappa_T * mu * _avg_u(h) * _ddx_c2u(T, g)
    Gy = Fy * Ty - p.kappa_T * mv * _avg_v(h) * _ddy_c2v(T, g)
    dth = -_div(Gx, Gy, g)
    b, bp = _buoyancy(T, p)
    D, M = _montgomery(h, bp)
    zeta = _zeta(u, v, g)
    # Sadourny (1975), energy conserving: q = (f + zeta)/h at the corners, U = h u dy, V = h v dx_v
    corner = _a(g.corner, h)
    hc = _sum4(h * tm) / jnp.maximum(_sum4(jnp.broadcast_to(tm, h.shape)), 1.0)
    hc = jnp.where(corner > 0, hc, 1.0)
    q = (_a(g.fv, h) + zeta) / jnp.maximum(hc, 1e-3) * corner
    dxc, dxv = _a(g.dxc, h), _a(g.dxv, h)
    U, V = Fx_adv * g.dy, Fy_adv * dxv
    K = 0.25 * (u**2 + jnp.roll(u, 1, -1) ** 2
                + (dxv[1:] / dxc) * v[..., 1:, :] ** 2 + (dxv[:-1] / dxc) * v[..., :-1, :] ** 2)
    VA = 0.5 * (V + jnp.roll(V, -1, -1))
    tc = jnp.roll(q, -1, -1) * VA
    cor_u = 0.5 * (tc[..., :-1, :] + tc[..., 1:, :]) / dxc
    UA = _vpad(0.5 * (U[..., :-1, :] + U[..., 1:, :]))
    t2 = jnp.roll(q, -1, -1) * UA
    cor_v = -0.5 * (t2 + jnp.roll(t2, 1, -1)) / g.dy
    B = M + K
    depth = D - 0.5 * h
    pgf_u = -_ddx_c2u(B, g) + _avg_u(depth) * _ddx_c2u(bp, g)
    pgf_v = -_ddy_c2v(B, g) + _avg_v(depth) * _ddy_c2v(bp, g)
    cosv, cosc = _a(g.cosv, h), _a(g.cosc, h)
    dlt = (u - jnp.roll(u, 1, -1)) / dxc + (v[..., 1:, :] * cosv[1:] - v[..., :-1, :] * cosv[:-1]) \
        / (g.dy * cosc)
    lap_u = _ddx_c2u(dlt, g) - (jnp.roll(zeta[..., 1:, :], -1, -1)
                                - jnp.roll(zeta[..., :-1, :], -1, -1)) / g.dy
    lap_v = _ddy_c2v(dlt, g) + (jnp.roll(zeta, -1, -1) - zeta) / dxv
    du = cor_u + pgf_u + _a(g.Au, h) * lap_u
    dv = cor_v + pgf_v + _a(g.Av, h) * lap_v
    # wind on layer 1
    hw_u = jnp.maximum(_avg_u(h[0]), 0.5 * p.hmin[0])
    hw_v = jnp.maximum(_avg_v(h[0], edge=1.0), 0.5 * p.hmin[0])
    du = du.at[0].add(_avg_u(taux) / (p.rho0 * hw_u))
    dv = dv.at[0].add(_avg_v(tauy) / (p.rho0 * hw_v))
    # friction between the layers and towards the abyss, with shear mixing: bulk Richardson
    # number at the interface k/k+1 (on the faces), Ri = db ht / |du|^2 with
    # db = max(b_k - b_{k+1}, g alpha b_min_kelvin) (raw b), ht = h_k h_{k+1} / (h_k + h_{k+1}),
    # |du|^2 on the face (the other component by a four-point mean). Where Ri < Ri_c the
    # friction is r + max(1 - Ri/Ri_c, 0) / tau_shear (Price, Weller and Pinkel 1986: the
    # Kelvin-Helmholtz instability mixes the momentum until Ri is restored). The same between
    # the lowest layer and the resting abyss (db = max(b_N, threshold), ht = h_N, du = u_N).
    hu_ = jnp.maximum(_avg_u(h), 1.0)
    hv_ = jnp.maximum(_avg_v(h, edge=1.0), 1.0)
    shear = bool(p.ri_crit) and p.ri_crit > 0
    thr = p.gravity * p.alpha * p.b_min_kelvin

    def v_to_u(x):                             # v faces -> u faces (four points)
        return 0.25 * (x[..., 1:, :] + x[..., :-1, :] + jnp.roll(x[..., 1:, :], -1, -1)
                       + jnp.roll(x[..., :-1, :], -1, -1))

    def u_to_v(x):                             # u faces -> v faces (four points); edge rows 0
        return _vpad(0.25 * (x[..., 1:, :] + x[..., :-1, :] + jnp.roll(x[..., 1:, :], 1, -1)
                             + jnp.roll(x[..., :-1, :], 1, -1)))

    def excess(db_u, db_v, ht_u, ht_v, du_u, dv_u, du_v, dv_v):
        """max(1 - Ri/Ri_c, 0) / tau_shear on the u and the v faces [1/s]."""
        tau_sh = p.tau_shear_hours * 3600.0
        ri_u = jnp.maximum(db_u, thr) * ht_u / jnp.maximum(du_u**2 + dv_u**2, 1e-8)
        ri_v = jnp.maximum(db_v, thr) * ht_v / jnp.maximum(du_v**2 + dv_v**2, 1e-8)
        return (jnp.maximum(1.0 - ri_u / p.ri_crit, 0.0) / tau_sh,
                jnp.maximum(1.0 - ri_v / p.ri_crit, 0.0) / tau_sh)

    if N > 1:
        ri = 1.0 / (p.r_interface_days * DAY)
        ht_u = hu_[:-1] * hu_[1:] / (hu_[:-1] + hu_[1:])
        ht_v = hv_[:-1] * hv_[1:] / (hv_[:-1] + hv_[1:])
        if shear:
            db = b[:-1] - b[1:]
            Du, Dv = u[:-1] - u[1:], v[:-1] - v[1:]
            fu, fv = excess(_avg_u(db), _avg_v(db, edge=1.0), ht_u, ht_v, Du, v_to_u(Dv),
                            u_to_v(Du), Dv)
            ri_u, ri_v = ri + fu, ri + fv
        else:
            ri_u = ri_v = ri
        su = ht_u * ri_u * (u[:-1] - u[1:])
        sv = ht_v * ri_v * (v[:-1] - v[1:])
        du = du.at[:-1].add(-su / hu_[:-1]).at[1:].add(su / hu_[1:])
        dv = dv.at[:-1].add(-sv / hv_[:-1]).at[1:].add(sv / hv_[1:])
    rb = 1.0 / (p.r_bottom_days * DAY)
    if shear:
        fu, fv = excess(_avg_u(b[-1]), _avg_v(b[-1], edge=1.0), hu_[-1], hv_[-1],
                        u[-1], v_to_u(v[-1]), u_to_v(u[-1]), v[-1])
        du = du.at[-1].add(-(rb + fu) * u[-1])
        dv = dv.at[-1].add(-(rb + fv) * v[-1])
    else:
        du = du.at[-1].add(-rb * u[-1])
        dv = dv.at[-1].add(-rb * v[-1])
    # water between layers.
    # up (from layer k+1, for the lowest from the abyss, with the source's T):
    #   w = max(hmin_k - h_k, 0)/tau_e                       entrainment
    #   f = max(H_k - <h_k>, 0)/tau_d, uniform               upwelling (restore_both_ways)
    # down (with the layer's own T):
    #   d = max(<h_k> - H_k, 0)/tau_d, uniform               detrainment
    #   s = max(h_k - H_k, 0)/tau_s where the layer is not lighter than the one below
    #       (b_k <= b_{k+1} + g alpha b_min_kelvin; the lowest against the abyss, b = 0)
    #                                                        local sinking: deep-water formation
    tau_e = p.tau_entrain_days * DAY
    tau_d = p.tau_detrain_years * YEAR
    tau_s = p.tau_sink_days * DAY
    threshold = p.gravity * p.alpha * p.b_min_kelvin
    area = _a(g.area, h)
    total = float(g.area.sum())
    abyss_vol = jnp.zeros((), h.dtype)
    abyss_heat = jnp.zeros((), h.dtype)
    zero = jnp.zeros_like(h[0])
    from_below = [None] * N               # water entering from below [m/s] (for the momentum)
    from_above = [zero] * N               # ... from the layer above (its sinking/detrained water)
    for k in range(N):
        src_T = T[k + 1] if k < N - 1 else p.T_abyss
        w = jnp.maximum(p.hmin[k] - h[k], 0.0) / tau_e * tm
        if math.isfinite(tau_d):
            if g.n_basins > 1:            # the mean thickness of each separate sea, per cell
                seg = jnp.asarray(np.where(g.basin >= 0, g.basin, g.n_basins).ravel())
                sums = jax.ops.segment_sum((area * h[k]).ravel(), seg, g.n_basins + 1)
                mean = sums[:-1] / jnp.asarray(g.basin_area, h.dtype)
                hk = jnp.concatenate([mean, jnp.zeros(1, h.dtype)])[seg].reshape(h[k].shape)
            else:
                hk = (area * h[k]).sum() / total
            d = jnp.maximum(hk - p.H[k], 0.0) / tau_d * tm
            up = jnp.maximum(p.H[k] - hk, 0.0) / tau_d * tm if p.restore_both_ways else zero
        else:
            d = up = zero
        if math.isfinite(tau_s):
            below = b[k + 1] if k < N - 1 else 0.0
            heavy = (b[k] <= below + threshold).astype(h.dtype)
            sink = jnp.maximum(h[k] - p.H[k], 0.0) / tau_s * heavy * tm
        else:
            sink = zero
        gain = w + up                     # in from below, with the source's T
        loss = d + sink                   # out downwards, with the layer's own T
        from_below[k] = gain
        if k < N - 1:
            from_above[k + 1] = from_above[k + 1] + loss
        dh = dh.at[k].add(gain - loss)
        dth = dth.at[k].add(gain * src_T - loss * T[k])
        if k < N - 1:
            dh = dh.at[k + 1].add(loss - gain)
            dth = dth.at[k + 1].add(loss * T[k] - gain * src_T)
        else:
            abyss_vol = abyss_vol + (area * (gain - loss)).sum()
            abyss_heat = abyss_heat + (area * (gain * p.T_abyss - loss * T[k])).sum() \
                * p.rho0 * p.cp
    # momentum of that water: what comes in brings the source layer's velocity (the abyss is
    # at rest), what leaves takes its own:
    # du_k/dt += [e_below (u_{k+1} - u_k) + e_above (u_{k-1} - u_k)] / h_k   (on the faces)
    for k in range(N):
        hu_k = jnp.maximum(_avg_u(h[k]), 1.0)
        hv_k = jnp.maximum(_avg_v(h[k], edge=1.0), 1.0)
        ub = u[k + 1] if k < N - 1 else 0.0
        vb = v[k + 1] if k < N - 1 else 0.0
        du = du.at[k].add(_avg_u(from_below[k]) * (ub - u[k]) / hu_k)
        dv = dv.at[k].add(_avg_v(from_below[k]) * (vb - v[k]) / hv_k)
        if k > 0:
            du = du.at[k].add(_avg_u(from_above[k]) * (u[k - 1] - u[k]) / hu_k)
            dv = dv.at[k].add(_avg_v(from_above[k]) * (v[k - 1] - v[k]) / hv_k)
    Qm = Q * tm
    dth = dth.at[0].add(Qm / (p.rho0 * p.cp))
    q_heat = (area * Qm).sum()
    return (du * mu, dv * mv, dh * tm, dth * tm), abyss_vol, abyss_heat, q_heat


def wave_speeds(p: SWParams):
    N = p.n_layers
    H = np.asarray(p.H, float)[:N]
    T = np.asarray(p.T_init, float)[:N]
    b = np.maximum(p.gravity * p.alpha * (T - p.T_abyss), p.gravity * p.alpha * p.b_min_kelvin)
    G = np.array([[b[max(k, j)] for j in range(N)] for k in range(N)])
    ev = np.linalg.eigvals(np.diag(H) @ G)
    return np.sort(np.sqrt(np.abs(ev.real)))[::-1]


def max_dt(g: SWGrid, p: SWParams) -> float:
    c = float(wave_speeds(p)[0])
    lim = [0.5 * float(g.dxc.min()) / (c + 1.5), 3600.0]
    if g.A0 > 0:
        lim.append(0.15 * float((g.dxc**2 / g.Au).min()))
    if p.ri_crit and p.ri_crit > 0:
        lim.append(0.5 * p.tau_shear_hours * 3600.0)             # explicit shear friction
    if p.omega > 0:
        lim.append(0.6 / (2 * p.omega))
    return min(lim)


def _rk3(s: SWState, taux, tauy, Q, dt, g, p):
    tm = _a(g.tm, s.h)
    th = s.h * s.T

    def state(u, v, h, t):
        return SWState(u, v, h, jnp.where(tm > 0, t, th) / jnp.maximum(h, 1e-6))

    L1, a1, b1, c1 = _tend(s, taux, tauy, Q, g, p)
    u1, v1, h1, t1 = s.u + dt * L1[0], s.v + dt * L1[1], s.h + dt * L1[2], th + dt * L1[3]
    L2, a2, b2, c2 = _tend(state(u1, v1, h1, t1), taux, tauy, Q, g, p)
    u2 = 0.75 * s.u + 0.25 * (u1 + dt * L2[0])
    v2 = 0.75 * s.v + 0.25 * (v1 + dt * L2[1])
    h2 = 0.75 * s.h + 0.25 * (h1 + dt * L2[2])
    t2 = 0.75 * th + 0.25 * (t1 + dt * L2[3])
    L3, a3, b3, c3 = _tend(state(u2, v2, h2, t2), taux, tauy, Q, g, p)
    u = s.u / 3 + 2 / 3 * (u2 + dt * L3[0])
    v = s.v / 3 + 2 / 3 * (v2 + dt * L3[1])
    h = s.h / 3 + 2 / 3 * (h2 + dt * L3[2])
    t = th / 3 + 2 / 3 * (t2 + dt * L3[3])
    w = (dt / 6, dt / 6, 2 * dt / 3)
    return state(u, v, h, t), (w[0] * a1 + w[1] * a2 + w[2] * a3,
                               w[0] * b1 + w[1] * b2 + w[2] * b3,
                               w[0] * c1 + w[1] * c2 + w[2] * c3)


def _convect(T, h, p):
    N = p.n_layers
    for _ in range(N - 1):
        for k in range(N - 1):
            unstable = T[k] < T[k + 1]
            Tm = (h[k] * T[k] + h[k + 1] * T[k + 1]) / jnp.maximum(h[k] + h[k + 1], 1e-6)
            T = T.at[k].set(jnp.where(unstable, Tm, T[k]))
            T = T.at[k + 1].set(jnp.where(unstable, Tm, T[k + 1]))
    return T


def step(s: SWState, taux, tauy, Q, dt: float, g: SWGrid, p: SWParams, n_sub: int):
    """Advance by dt [s] in ``n_sub`` equal SSP-RK3 substeps (static), then convection and
    the freezing limit. taux, tauy [N m-2], Q [W m-2] (into the ocean) at cell centres.
    Returns (state, frazil [J m-2], (abyss volume [m3], abyss heat [J], surface heat [J]))."""
    ddt = dt / n_sub
    tm = _a(g.tm, s.h)
    zero = jnp.zeros((), s.h.dtype)

    def sub(_, c):                   # one substep (a fori_loop: compiled once, not n_sub times)
        s, frazil, av, ah, qh = c
        s, (a1, a2, a3) = _rk3(s, taux, tauy, Q, ddt, g, p)
        T = _convect(s.T, s.h, p)
        deficit = jnp.maximum(p.T_freeze - T[0], 0.0) * tm
        frazil = frazil + p.rho0 * p.cp * s.h[0] * deficit
        T = T.at[0].add(deficit)
        return SWState(s.u, s.v, s.h, T), frazil, av + a1, ah + a2, qh + a3

    s, frazil, av, ah, qh = jax.lax.fori_loop(
        0, n_sub, sub, (s, jnp.zeros_like(s.h[0]), zero, zero, zero))
    return s, frazil, (av, ah, qh)


def diagnostics(s: SWState, g: SWGrid, p: SWParams) -> dict:
    """Kinetic and potential energy [J], heat content [J], layer volumes [m3], northward heat
    transport per layer [W] (N, nlat+1), with the absolute temperature (``heat_transport``,
    as in the numpy core) and with T - T_abyss (``heat_transport_anomaly``), and the
    northward volume transport per layer [m3/s]."""
    u, v, h, T = s.u, s.v, s.h, s.T
    dxc, dxv = _a(g.dxc, h), _a(g.dxv, h)
    area = _a(g.area, h)
    K = 0.25 * (u**2 + jnp.roll(u, 1, -1) ** 2
                + (dxv[1:] / dxc) * v[..., 1:, :] ** 2 + (dxv[:-1] / dxc) * v[..., :-1, :] ** 2)
    ke = p.rho0 * (area * h * K).sum()
    _, bp = _buoyancy(T, p)
    D = jnp.cumsum(h, axis=0)
    pe = p.rho0 * (area * bp * h * (D - 0.5 * h)).sum()
    heat = p.rho0 * p.cp * (area * h * T).sum()
    vol = (area * h).sum(axis=(-2, -1))
    flow = v * _avg_v(h) * dxv * _a(g.mv, h)                   # northward volume flux per face
    transport = p.rho0 * p.cp * (flow * _avg_v(T)).sum(axis=-1)
    # relative to the abyss: independent of the net volume a layer carries across a latitude
    # (which returns through the other layers and the abyss)
    anomaly = p.rho0 * p.cp * (flow * (_avg_v(T) - p.T_abyss)).sum(axis=-1)
    return {"kinetic": ke, "potential": pe, "energy": ke + pe, "heat": heat, "volume": vol,
            "heat_transport": transport, "heat_transport_anomaly": anomaly,
            "volume_transport": flow.sum(axis=-1)}
