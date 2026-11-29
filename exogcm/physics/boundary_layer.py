"""Planetary boundary layer (M5): stability-dependent surface exchange and vertical diffusion,
after PlaSim fluxmod.f90 (surflx, mkstress, vdiff; the ECHAM scheme, Louis 1979).

**Surface exchange.** The transfer coefficients of momentum and heat (and moisture) between
the surface and the lowest model level depend on the roughness length z0 and the bulk
Richardson number Ri of the lowest layer (PlaSim surflx):

    C_n = (k / ln(z/z0 + 1))^2,  z = height of the lowest level, k = 0.4
    Ri  = g z (T_sa - T_s) / (|v|^2 T_sa)       (T_sa: the lowest level brought dry-
                                                 adiabatically to the surface)
    unstable (Ri <= 0): D = 1 + 3 c b C_n sqrt(-Ri (z/z0 + 1)),
        f_m = 1 - 2 b Ri / D,  f_h = 1 - 3 b Ri / D    (over the sea: Miller et al. 1992)
    stable: f_h = 1 / (1 + 3 b Ri sqrt(1 + d Ri)),  f_m = 1 / (1 + 2 b Ri / sqrt(1 + d Ri))
    rho C |v| with C_m = C_n f_m, C_h = C_n f_h, b = c = d = 5, |v| >= 1 m/s

Roughness: sea after Charnock, z0 = max(1.5e-5 m, 0.018 u*^2 / g); sea ice 1e-3 m; land a
map (PlaSim code 173) or a constant (PlaSim dz0land 2 m, which includes the drag of
unresolved mountains).

**Vertical diffusion** of momentum, heat (potential temperature) and moisture between the
model levels (PlaSim vdiff): K = l^2 |dv/dz| f(Ri) with the mixing length
l = k z / (1 + k z / lambda), lambda = 160 m for momentum and 160 sqrt(7.5) m for heat, the
same stability functions, solved implicitly (tridiagonal) over the leapfrog interval. This
carries the surface drag, heat and moisture up through the boundary layer: without it the
lowest model level alone feels the surface and is stopped by its drag within hours.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

KARMAN = 0.4
T_SCALE = 250.0          # K: temperature for the level heights in vdiff (PlaSim ztscal)


@dataclass(frozen=True, eq=False)
class BoundaryLayer:
    land: np.ndarray | None = None          # (nlat, nlon) True on land (else all sea)
    land_roughness: np.ndarray | float = 2.0   # m (PlaSim dz0land, or the code 173 map)
    sea_roughness_min: float = 1.5e-5       # m
    ice_roughness: float = 1.0e-3           # m
    charnock: float = 0.018
    min_wind: float = 1.0                   # m/s
    b: float = 5.0
    c: float = 5.0
    d: float = 5.0
    mixing_length: float = 160.0            # m, momentum (PlaSim vdiff_lamm)
    diffusion: bool = True                  # vertical diffusion between levels

    # ------------------------------------------------------------ surface exchange

    def _stability(self, Ri, Cn, zz0, sea, dth, wind):
        b, c, d = self.b, self.c, self.d
        neg = jnp.minimum(Ri, 0.0)
        D = 1.0 + 3.0 * c * b * Cn * jnp.sqrt(-neg * zz0)
        fm_u = 1.0 - 2.0 * b * neg / D
        fh_u = 1.0 - 3.0 * b * neg / D
        # over the sea, unstable: Miller et al. (1992)
        fh_sea = (1.0 + (0.0016 * jnp.cbrt(jnp.maximum(dth, 0.0)) / wind / Cn) ** 1.25) ** 0.8
        fh_u = jnp.where(sea, fh_sea, fh_u)
        pos = jnp.maximum(Ri, 0.0)
        Ds = jnp.sqrt(1.0 + d * pos)
        fh_s = 1.0 / (1.0 + 3.0 * b * pos * Ds)
        fm_s = 1.0 / (1.0 + 2.0 * b * pos / Ds)
        unstable = Ri <= 0.0
        return jnp.where(unstable, fm_u, fm_s), jnp.where(unstable, fh_u, fh_s)

    def surface(self, u, v, T_low, sigma_low, kappa, gas_constant, gravity, Ts, ps,
                ice=None):
        """Exchange coefficients rho C |v| [kg m-2 s-1] for momentum and for heat/moisture,
        and the surface air temperature T_sa. ice: True where sea ice covers the sea."""
        wind2 = jnp.maximum(self.min_wind**2, u**2 + v**2)
        wind = jnp.sqrt(wind2)
        T_sa = T_low * sigma_low ** (-kappa)
        z = -gas_constant * 0.5 * (T_low + T_sa) * np.log(sigma_low) / gravity
        rho = ps / (gas_constant * Ts)
        land = jnp.zeros_like(u, dtype=bool) if self.land is None else jnp.asarray(self.land)
        sea = ~land
        Ri = gravity * z * (T_sa - Ts) / (wind2 * T_sa)
        dth = Ts - T_sa

        def coefficients(z0):
            zz0 = z / z0 + 1.0
            Cn = (KARMAN / jnp.log(zz0)) ** 2
            fm, fh = self._stability(Ri, Cn, zz0, sea, dth, wind)
            return wind * Cn * fm, wind * Cn * fh

        # sea: Charnock, from the neutral-ish stress of a first guess
        z0_land = jnp.asarray(self.land_roughness, u.dtype) * jnp.ones_like(u)
        z0 = jnp.where(land, z0_land, 1.0e-4)
        cm, _ = coefficients(z0)
        ustar2 = cm * wind
        z0_sea = jnp.maximum(self.sea_roughness_min, self.charnock * ustar2 / gravity)
        if ice is not None:
            z0_sea = jnp.where(ice, self.ice_roughness, z0_sea)
        z0 = jnp.where(land, z0_land, z0_sea)
        cm, ch = coefficients(z0)
        return rho * cm, rho * ch, T_sa

    # ------------------------------------------------------------ vertical diffusion

    def diffuse(self, u, v, T, q, sigma, sigmah, dsigma, kappa, gas_constant, gravity, tau,
                vapour_ratio=0.608):
        """Implicit vertical diffusion over the interval tau (PlaSim vdiff). Inputs are the
        state including the tendencies so far, (nlev, nlat, nlon), levels top to bottom;
        q may be None; vapour_ratio = R_v/R_d - 1 (virtual temperature). Returns the new
        u, v, T, q. Heat (sum of dsigma T), momentum and water are conserved."""
        nlev = T.shape[0]
        sig = np.asarray(sigma, float)
        sh = np.asarray(sigmah, float)            # half levels: sh[k] between k and k+1
        ds = jnp.asarray(dsigma, T.dtype)[:, None, None]
        skap = sig**kappa
        k1 = gravity * tau / gas_constant
        k3 = k1 * (gravity / gas_constant) ** 2
        lam_m = self.mixing_length
        lam_h = lam_m * np.sqrt(3.0 * self.d * 0.5)
        speed = jnp.sqrt(u**2 + v**2)
        # all interfaces at once (k between level k and k+1), vectorised over the levels:
        # a Python loop here makes the GPU compiler's graph (and time) much larger
        shk, sk, sk1 = sh[:-1], sig[:-1], sig[1:]
        zlev = -gas_constant * T_SCALE * np.log(shk) / gravity
        dz = gas_constant * T_SCALE * np.log(sk1 / sk) / gravity
        mixh = lam_h * KARMAN * zlev / (lam_h + KARMAN * zlev)
        mixm = lam_m * KARMAN * zlev / (lam_m + KARMAN * zlev)
        rdsig = 1.0 / (sk1 - sk)
        fac = k3 * shk**3 * rdsig
        kfac = np.sqrt(((((zlev + dz) / zlev) ** (1.0 / 3.0) - 1.0) / dz) ** 3 / zlev)
        col = lambda a: jnp.asarray(a, T.dtype)[:, None, None]  # noqa: E731
        dsg = np.asarray(dsigma, float)
        rthl = col(dsg[1:] + dsg[:-1]) / (T[:-1] * col(dsg[1:]) + T[1:] * col(dsg[:-1]))
        dvds = jnp.maximum(self.min_wind, jnp.abs(speed[:-1] - speed[1:])) * col(rdsig)
        qf = 1.0 if q is None else 1.0 + vapour_ratio * q
        thv = T * qf / col(skap)
        dthds = (thv[:-1] - thv[1:]) * col(rdsig)
        Ri = col(shk**kappa * gas_constant / shk) * dthds / (dvds * dvds)
        neg = jnp.minimum(Ri, 0.0)
        b, c, d = self.b, self.c, self.d
        root = jnp.sqrt(-neg) * col(kfac)
        fh_u = 1.0 - 3.0 * b * neg / (1.0 + 3.0 * c * b * root * col(mixh**2))
        fm_u = 1.0 - 2.0 * b * neg / (1.0 + 3.0 * c * b * root * col(mixm**2))
        pos = jnp.maximum(Ri, 0.0)
        Ds = jnp.sqrt(1.0 + d * pos)
        fh = jnp.where(Ri <= 0, fh_u, 1.0 / (1.0 + 3.0 * b * pos * Ds))
        fm = jnp.where(Ri <= 0, fm_u, 1.0 / (1.0 + 2.0 * b * pos / Ds))
        common = col(fac) * dvds * rthl**3
        Kh = common * col(mixh**2) * fh
        Km = common * col(mixm**2) * fm
        u_n = _solve(u, Km, ds)
        v_n = _solve(v, Km, ds)
        q_n = None if q is None else _solve(q, Kh, ds)
        # potential temperature: theta = T / sigma^kappa
        skap_j = jnp.asarray(skap, T.dtype)[:, None, None]
        th_n = _solve(T / skap_j, Kh * jnp.asarray(sh[:-1] ** kappa, T.dtype)[:, None, None],
                      ds, weight=skap_j)
        return u_n, v_n, th_n * skap_j, q_n


def _solve(x, K, ds, weight=None):
    """Implicit diffusion ds_j w_j (x'_j - x_j) = K_{j-1} (x'_{j-1} - x'_j) + K_j (x'_{j+1} - x'_j)
    (Thomas algorithm over the levels with lax.scan; zero flux at the top and the bottom).
    With ``weight`` (sigma^kappa per level) the conserved quantity is weight * x (heat for
    x = theta)."""
    import jax
    w = jnp.ones_like(ds) if weight is None else weight
    zero = jnp.zeros_like(K[:1])
    lo = jnp.concatenate([zero, K], axis=0)                       # K_{j-1}, 0 at the top
    hi = jnp.concatenate([K, zero], axis=0)                       # K_j, 0 at the bottom
    m = jnp.broadcast_to(ds * w, x.shape)
    a, b, c = -lo, m + lo + hi, -hi
    d = m * x

    def fwd(carry, row):
        cp_prev, dp_prev = carry
        aj, bj, cj, dj = row
        den = bj - aj * cp_prev
        cp, dp = cj / den, (dj - aj * dp_prev) / den
        return (cp, dp), (cp, dp)

    init = (jnp.zeros_like(x[0]), jnp.zeros_like(x[0]))
    _, (cps, dps) = jax.lax.scan(fwd, init, (a, b, c, d))

    def bwd(nxt, row):
        cp, dp = row
        val = dp - cp * nxt
        return val, val

    _, out = jax.lax.scan(bwd, jnp.zeros_like(x[0]), (cps, dps), reverse=True)
    return out
