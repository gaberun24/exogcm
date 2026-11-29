"""Moist (deep) convection: the Kuo scheme of PlaSim (rainmod.f90, subroutine kuo).

The scheme does not compute an updraft mass flux. It asks how much water vapour flows into
a column during the step (the *moisture accession*: dynamical convergence plus surface
evaporation) and, where a lifted parcel is buoyant, spends that water on the cloud:

1. **Cloud base.** Starting at the surface (air at the surface temperature, if that is
   warmer than the dry adiabat allows, i.e. dry unstable) or else at the lowest level with
   positive accession, a parcel is lifted dry-adiabatically one level and saturated by two
   Newton steps. If it condenses and is warmer than its surroundings, convection starts.
2. **Cloud top.** The saturated parcel keeps rising level by level while it stays buoyant.
3. **Closure.** With dT_k = T_parcel - T_env and dq_k = max(q_s(T_env) - q_env, 0) in the
   cloud, the available energy is P_T = sum cp dT_k dsigma_k and P_q = sum L dq_k dsigma_k;
   the accession I = sum L acc_k dsigma_k over the cloud levels. A fraction beta of I
   moistens the cloud, the rest heats it and rains out:
       beta = (1 - <RH>)^3          (PlaSim kbeta=1, rhbeta=0, nbeta=3)
       T_k += (1 - beta) I / P_T * dT_k
       q_k += beta I / P_q * dq_k - acc_k
       rain = (1 - beta) I / L
   The accession of the cloud levels is removed (it went into the cloud), so water and
   energy are conserved exactly: cp * column heating = L * rain.

Differences from PlaSim, deliberately: the latent heat of vaporisation everywhere (PlaSim
uses that of sublimation for the parcel below 0 °C but rains with vaporisation, which
does not close the energy budget); the dry heat capacity (no moisture correction of cp);
no shallow convection (PlaSim mkshallow, used where the accession is negative) and no
momentum mixing (off by default in PlaSim too).
"""
from __future__ import annotations

import jax.numpy as jnp

from exogcm.physics.moisture import R_V, Water, H2O


def _saturate(T, q, p, gas_constant_dry, cp):
    """Condense the excess over saturation in two Newton steps (as PlaSim kuo).
    Returns (T, q, was_supersaturated)."""
    L = H2O.l_vaporisation
    sat = q > Water.q_sat(T, p, gas_constant_dry)
    for _ in range(2):
        qs = Water.q_sat(T, p, gas_constant_dry)
        c = jnp.where(sat, (q - qs) / (1.0 + L / cp * qs * L / (R_V * T**2)), 0.0)
        T, q = T + L / cp * c, q - c
    return T, q, sat


def kuo(water: Water, T, q, acc, Ts, ps, sigma, dsigma, kappa: float, cp: float,
        gas_constant_dry: float, gravity: float):
    """Kuo convection on (nlev, nlat, nlon) columns, level 0 at the top.

    T, q: environment after the other physics of the step; acc: moisture accession over
    the step [kg/kg] (dynamics + surface evaporation); Ts, ps: surface temperature and
    pressure. Returns (T, q, convective precipitation over the step [kg m-2], rain levels)
    where rain levels (nlev, ...) is 0 outside the cloud, 1 where it rains, 2 at the cloud
    top (PlaSim icclev, used by the cloud cover)."""
    nlev = T.shape[0]
    bottom = nlev - 1
    L = H2O.l_vaporisation
    R = gas_constant_dry
    sig = [float(s) for s in sigma]
    ds = [float(d) for d in dsigma]
    p = [s * ps for s in sig]
    qs = [Water.q_sat(T[k], p[k], R) for k in range(nlev)]
    rh = [jnp.minimum(1.0, q[k] / qs[k]) for k in range(nlev)]
    zero = jnp.zeros_like(ps)
    dT = [zero] * nlev                  # parcel minus environment, in the cloud
    dq = [zero] * nlev                  # saturation deficit of the environment, in the cloud

    # 1a) start at the surface: surface air, dry unstable against the lowest level
    if water.surface_start:
        T0 = Ts * sig[bottom] ** kappa
        q0 = water.wetness * Water.q_sat(Ts, ps, R) * rh[bottom]
        Tn, qn, sat = _saturate(T0, q0, p[bottom], R, cp)
        found = (acc[bottom] > 0) & (T0 > T[bottom]) & sat
        ilift = jnp.where(found, nlev, -1)            # nlev = the surface
        itop = jnp.where(found, bottom, -1)
        Tp, qp = jnp.where(found, Tn, 0.0), jnp.where(found, qn, 0.0)
        dT[bottom] = jnp.where(found, Tn - T[bottom], 0.0)
        dq[bottom] = jnp.where(found, jnp.maximum(qs[bottom] - q[bottom], 0.0), 0.0)
        w = jnp.where(found, ds[bottom], 0.0)
        pt, pq = cp * dT[bottom] * ds[bottom], L * dq[bottom] * ds[bottom]
        rh_sum, rh_w, acc_sum = rh[bottom] * w, w, L * acc[bottom] * w
    else:
        found = jnp.zeros(ps.shape, bool)
        ilift = itop = jnp.full(ps.shape, -1)
        Tp = qp = pt = pq = rh_sum = rh_w = acc_sum = zero

    # 1b) + 2) one sweep upward: a cloud whose top is the level below rises further while
    # buoyant; a column without convection yet tries to start from the level below
    for k in range(bottom - 1, -1, -1):
        kp = k + 1
        fac = (sig[k] / sig[kp]) ** kappa
        Tc, qc, satc = _saturate(Tp * fac, qp, p[k], R, cp)
        rise = found & (itop == kp) & satc & (Tc > T[k])
        Tb, qb, satb = _saturate(T[kp] * fac, q[kp], p[k], R, cp)
        start = ~found & (acc[kp] > 0) & satb & (Tb > T[k])
        top = rise | start
        Tp = jnp.where(rise, Tc, jnp.where(start, Tb, Tp))
        qp = jnp.where(rise, qc, jnp.where(start, qb, qp))
        itop = jnp.where(top, k, itop)
        ilift = jnp.where(start, kp, ilift)
        found = found | start
        dT[k] = jnp.where(top, Tp - T[k], 0.0)
        dq[k] = jnp.where(top, jnp.maximum(qs[k] - q[k], 0.0), 0.0)
        w = jnp.where(top, ds[k], 0.0)
        pt = pt + cp * dT[k] * ds[k]
        pq = pq + L * dq[k] * ds[k]
        rh_sum, rh_w, acc_sum = rh_sum + rh[k] * w, rh_w + w, acc_sum + L * acc[k] * w
        # the lifting level of a new cloud: its accession joins the cloud, and if it is
        # supersaturated itself it condenses in place (its deficit dq stays 0)
        acc_sum = acc_sum + jnp.where(start, L * acc[kp] * ds[kp], 0.0)
        Tl, _, _ = _saturate(T[kp], q[kp], p[kp], R, cp)
        lsat = start & (q[kp] > qs[kp])
        dT[kp] = jnp.where(lsat, Tl - T[kp], dT[kp])
        wl = jnp.where(lsat, ds[kp], 0.0)
        pt = pt + cp * (Tl - T[kp]) * wl
        rh_sum, rh_w = rh_sum + rh[kp] * wl, rh_w + wl

    # 3) closure: split the accession between moistening (beta) and heating + rain
    acc_sum = jnp.maximum(acc_sum, 0.0)
    rh_mean = jnp.where(rh_w > 0, rh_sum / jnp.where(rh_w > 0, rh_w, 1.0), 0.0)
    beta = jnp.where(pq > 0, (1.0 - rh_mean) ** water.beta_exponent, 0.0)
    deep = found & (acc_sum > 0) & (pt > 0)
    a_T = jnp.where(deep, acc_sum * (1.0 - beta) / jnp.where(pt > 0, pt, 1.0), 0.0)
    a_q = jnp.where(deep & (pq > 0), acc_sum * beta / jnp.where(pq > 0, pq, 1.0), 0.0)

    T_out, q_out, levels, rain = [], [], [], zero
    for k in range(nlev):
        cloud = deep & (k >= itop) & (k <= ilift)
        T_out.append(jnp.where(cloud, T[k] + a_T * dT[k], T[k]))
        q_out.append(jnp.where(cloud, q[k] - acc[k] + a_q * dq[k], q[k]))
        rain = rain + jnp.where(cloud, a_T * cp * dT[k] * ds[k] / L, 0.0)
        rains = cloud & (a_T * dT[k] > 0)
        levels.append(jnp.where(rains, jnp.where(itop == k, 2, 1), 0))
    return jnp.stack(T_out), jnp.stack(q_out), rain * ps / gravity, jnp.stack(levels)
