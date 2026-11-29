"""Diagnostic cloud cover (M5 step 4a): PlaSim rainmod.f90, subroutine mkclouds.

Clouds are not a prognostic variable: every step the cover of each level is diagnosed from
the state at the end of the moist physics, and kept in the physics state for output (and,
in the next step, for the radiation, as in PlaSim, where radmod runs before rainmod).

1. **Convective clouds** (cumulus / cumulonimbus): the total convective cover follows the
   convective rain rate P [mm/day],
       C = 0.245 + 0.125 ln P,   limited to 0.05 ... 0.8,
   spread over the n levels where the Kuo scheme rained with random overlap,
   c = 1 - (1 - C)^(1/n). Where the cloud top is above sigma = 0.4 and C >= 0.3, the top
   level gets an anvil (cirrus): + 2 (C - 0.3).
2. **Stratiform clouds** where the relative humidity of the cloud-free part,
   RH' = RH (1 - c), exceeds a critical value:
       c_ls = ((RH' - RH_crit) / (1 - RH_crit))^2,   RH_crit = max(0.85, sigma, 1 - sigma),
   so 85 % in the middle troposphere, more near the surface and the top.
3. **Total cover** with random overlap of the levels: 1 - prod(1 - c_k).
4. **Cloud water** (M5 step 4b; PlaSim mkclouds, after CCM3, Kiehl et al. 1996): in the
   cloudy part of a level the liquid water density falls off with height,
       rho_l = 0.21 g m-3 exp(-z / h_l),   h_l = 700 m ln(1 + water vapour path [kg m-2]),
   so moist columns have deeper, wetter clouds; q_l = rho_l / rho_air [kg/kg], at least
   1e-9 where there is cloud. z is the height of the level above the surface
   (hydrostatic, from the layer temperatures).

Deliberate difference: PlaSim converts the rain rate to mm per *planetary* solar day; here
it is mm per 86400 s, the units the fit was made in, so slowly rotating and tidally locked
planets are not affected by their day length. PlaSim's suppression of low clouds in
subsiding air is off by default there (clwcrit1 < clwcrit2) and is not included.
"""
from __future__ import annotations

import math

import jax.numpy as jnp

from exogcm.physics.moisture import Water

CONV_A, CONV_B = 0.245, 0.125           # convective cover fit (PlaSim zcca, zccb)
CONV_MIN, CONV_MAX = 0.05, 0.8          # limits of the total convective cover
ANVIL_SIGMA, ANVIL_MIN = 0.4, 0.3       # anvil: cloud top above sigma 0.4, cover >= 0.3
RH_CRIT_MIN = 0.85                      # critical relative humidity of stratiform clouds
CLW_DENSITY = 0.21e-3                   # kg m-3: cloud liquid water density at the surface
CLW_SCALE = 700.0                       # m per ln(1 + water vapour path [kg m-2])


def critical_humidity(sigma):
    s = jnp.asarray(sigma)
    return jnp.maximum(RH_CRIT_MIN, jnp.maximum(s, 1.0 - s))


def total_cover(cloud):
    """Total cloud cover of the column (random overlap), from (nlev, ...) level covers."""
    return 1.0 - jnp.prod(1.0 - cloud, axis=0)


def cloud_cover(T, q, ps, sigma, gas_constant_dry, conv_levels, conv_rain_mm_day):
    """Cloud cover [0..1] of each level, (nlev, nlat, nlon).

    conv_levels: (nlev, ...) 0 = no convective rain, 1 = convective rain, 2 = the cloud top
    (from kuo); conv_rain_mm_day: convective rain rate of the step [mm/day]."""
    nlev = T.shape[0]
    raining = conv_rain_mm_day > 0
    C = jnp.clip(CONV_A + CONV_B * jnp.log(jnp.where(raining, conv_rain_mm_day, 1.0)),
                 CONV_MIN, CONV_MAX)
    C = jnp.where(raining, C, 0.0)
    n = (conv_levels > 0).sum(0)
    c_conv = jnp.where(raining & (n > 0), 1.0 - (1.0 - C) ** (1.0 / jnp.maximum(n, 1)), 0.0)
    rh_crit = critical_humidity(sigma)
    out = []
    for k in range(nlev):
        s = float(sigma[k])
        c = jnp.where(conv_levels[k] > 0, c_conv, 0.0)
        if s < ANVIL_SIGMA:
            anvil = (conv_levels[k] == 2) & (C >= ANVIL_MIN)
            c = jnp.where(anvil, jnp.minimum(c + 2.0 * (C - ANVIL_MIN), 1.0), c)
        rh = q[k] / Water.q_sat(T[k], s * ps, gas_constant_dry) * (1.0 - c)
        c_ls = jnp.maximum(0.0, (rh - rh_crit[k]) / (1.0 - rh_crit[k])) ** 2
        out.append(jnp.minimum(c + c_ls, 1.0))
    return jnp.stack(out)


def level_heights(T, sigma, sigmah, gas_constant_dry, gravity):
    """Height [m] of the full levels above the surface (hydrostatic, dry gas constant as
    in PlaSim). sigmah: lower half levels (nlev,), the last one = 1."""
    nlev = T.shape[0]
    sh = [0.0] + [float(x) for x in sigmah]
    z_half = jnp.zeros_like(T[0])
    z = [None] * nlev
    for k in range(nlev - 1, -1, -1):
        H = gas_constant_dry * T[k] / gravity
        z[k] = z_half + H * math.log(sh[k + 1] / float(sigma[k]))
        if sh[k] > 0:
            z_half = z_half + H * math.log(sh[k + 1] / sh[k])
    return jnp.stack(z)


def cloud_water(T, q, ps, sigma, sigmah, gas_constant_dry, gravity, cloud):
    """In-cloud liquid water [kg/kg] of each level (CCM3 / PlaSim, see item 4 above)."""
    sh = jnp.concatenate([jnp.zeros(1, T.dtype), jnp.asarray(sigmah, T.dtype)])
    dsigma = (sh[1:] - sh[:-1])[:, None, None]
    pwat = (q * dsigma).sum(0) * ps / gravity                        # kg m-2
    h_l = CLW_SCALE * jnp.log1p(jnp.maximum(pwat, 0.0))
    z = level_heights(T, sigma, sigmah, gas_constant_dry, gravity)
    rho = jnp.asarray(sigma, T.dtype)[:, None, None] * ps[None] / (gas_constant_dry * T)
    ql = CLW_DENSITY * jnp.exp(-z / jnp.maximum(h_l, 1e-9)[None]) / rho
    return jnp.where((h_l[None] > 0) & (cloud > 0), jnp.maximum(ql, 1e-9), 0.0)
