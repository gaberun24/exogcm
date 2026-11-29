"""Water vapour physics (M5, step 1): evaporation, large-scale condensation, precipitation.

Specific humidity q [kg/kg] is a prognostic tracer of the dynamical core
(``SpectralFields.humidity``). Per time step, in PlaSim's order (gridpointd):

1. **Evaporation** from the surface by the bulk formula
       E = wetness * rho C_H |v| (q_sat(Ts, ps) - q_1)       [kg m-2 s-1]
   into the lowest layer (negative E = dew). ``wetness`` is the fraction of the surface
   that behaves as open water (1 = aquaplanet / ocean, 0 = dry rock). The surface loses
   the latent heat L E.
2. **Large-scale condensation** (PlaSim mklsp, rainmod.f90): where q exceeds saturation
   the excess condenses by linearised (Newton) steps, two by default (PlaSim does one)
       dq = (q - q_s) / (1 + L/cp dq_s/dT),   dq_s/dT = q_s L / (R_v T^2)
   and releases L dq / cp. The condensate falls to the surface at once (no re-evaporation
   in this first version) and is counted as precipitation.
3. **Negative values** produced by the spectral advection are removed column by column,
   conserving the column water (PlaSim's default behaviour for q).

Saturation: PlaSim's Magnus fit over liquid water (species table) above 273.16 K, over ice
(Murray 1967) below 238.16 K, blended linearly between (the mixed-phase range); the
condensation releases the latent heat of vaporisation, as in PlaSim (the fusion heat of
snow is released at the ground when it lands, land.py).

Moist convection (step 2) is the Kuo scheme in kuo.py; it runs before the large-scale
condensation, as in PlaSim rainstep.

Clouds (clouds.py) are diagnosed after the condensation and act on the radiation of the
next step (M5 step 4b); water vapour is radiatively active in the band scheme (k-table with
a vapour axis) and optionally in the gray scheme.

Falling precipitation evaporates in sub-saturated layers below (PlaSim mkrain).

Not yet included: shallow convection, the phase of precipitation aloft (it is decided by
the lowest level, land.py), virtual temperature in the dynamics.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from exogcm.species import R_UNIVERSAL, SPECIES

H2O = SPECIES["H2O"]
R_V = R_UNIVERSAL / H2O.molar_mass            # J kg-1 K-1
ICE_START, ICE_ALL = 273.16, 238.16           # K: the mixed-phase range
ICE_MAGNUS = (610.78, 21.8745584, 7.66)       # Murray (1967), over ice


@dataclass(frozen=True)
class Water:
    wetness: float = 1.0                       # fraction of the surface acting as open water
    initial_relative_humidity: float = 0.5
    iterations: int = 2                        # Newton steps of the condensation adjustment
    convection: bool = True                    # Kuo moist convection (kuo.py)
    surface_start: bool = True                 # convection may start with surface air (PlaSim ncsurf)
    beta_exponent: float = 3.0                 # Kuo moistening fraction (1 - RH)^n (PlaSim nbeta)
    rain_evaporation: float = 0.01             # evaporation of falling rain (PlaSim gamma); 0: off

    @staticmethod
    def latent_heat(T):
        """Latent heat of vaporisation [J/kg] (PlaSim ALV)."""
        return jnp.full_like(T, H2O.l_vaporisation)

    @staticmethod
    def ice_fraction(T):
        """Share of ice in the condensed phase: 0 at and above 273.16 K, 1 at and below
        238.16 K (-35 C), linear between (the mixed-phase range of ECMWF and CAM)."""
        return jnp.clip((ICE_START - T) / (ICE_START - ICE_ALL), 0.0, 1.0)

    @staticmethod
    def saturation_pressure(T):
        """Saturation vapour pressure [Pa]: PlaSim's Magnus fit over liquid water, and over
        ice the Magnus fit of Murray (1967), blended by the ice fraction."""
        T = jnp.maximum(T, 100.0)
        e_liq = H2O.saturation_pressure(T)
        e_ice = ICE_MAGNUS[0] * jnp.exp(ICE_MAGNUS[1] * (T - 273.16) / (T - ICE_MAGNUS[2]))
        f = Water.ice_fraction(T)
        return (1.0 - f) * e_liq + f * e_ice

    @staticmethod
    def q_sat(T, p, gas_constant_dry):
        """Saturation specific humidity [kg/kg] at temperature T [K] and pressure p [Pa]
        (over liquid water and, below 273.16 K, increasingly over ice)."""
        eps = gas_constant_dry / R_V            # M_w / M_dry
        es = jnp.minimum(Water.saturation_pressure(T), 0.5 * p)  # q_s < ~1
        return eps * es / (p - (1.0 - eps) * es)

    def evaporation(self, q_low, Ts, ps, ch, gas_constant_dry, wetness=None):
        """Surface moisture flux [kg m-2 s-1] (positive upward); ``wetness`` overrides the
        fixed one (the land model's soil water)."""
        wet = self.wetness if wetness is None else wetness
        return wet * ch * (self.q_sat(Ts, ps, gas_constant_dry) - q_low)

    def condensation(self, T, q, p, m, cp, gas_constant_dry):
        """Large-scale condensation. Returns (dT [K], dq [kg/kg], precipitation [kg m-2])
        for one adjustment; m = layer mass [kg m-2]."""
        L = self.latent_heat(T)
        cond = jnp.zeros_like(q)
        for _ in range(self.iterations):            # Newton steps (PlaSim does one)
            Tc, qc = T + L / cp * cond, q - cond
            qs = self.q_sat(Tc, p, gas_constant_dry)
            dqs_dT = qs * L / (R_V * Tc**2)
            # never re-evaporate more than was condensed in this adjustment
            cond = jnp.maximum(cond + (qc - qs) / (1.0 + L / cp * dqs_dT), 0.0)
        return L / cp * cond, -cond, (cond * m).sum(0)

    def evaporate_precipitation(self, T, q, p, m, cp, gas_constant_dry, source):
        """Evaporation of falling precipitation (PlaSim mkrain, nevapprec = 1). From the
        top down, the precipitation formed in each layer (``source`` [kg m-2], nlev first)
        joins the flux; in a sub-saturated layer the flux loses
            E = min(gamma (q_s - q) m / (1 + L/cp dq_s/dT), P)          [kg m-2]
        (gamma = ``rain_evaporation``, PlaSim 0.01), which moistens and cools the layer.
        Returns (dT [K], dq [kg/kg], precipitation reaching the surface [kg m-2])."""
        import jax
        p = jnp.broadcast_to(p, T.shape)
        m = jnp.broadcast_to(m, T.shape)

        def level(P, row):                    # top to bottom (lax.scan keeps the graph small)
            Tk, qk, pk, mk, sk = row
            P = P + sk
            L = self.latent_heat(Tk)
            qs = self.q_sat(Tk, pk, gas_constant_dry)
            dqs = qs * L / (R_V * Tk**2)
            E = jnp.clip(self.rain_evaporation * (qs - qk) * mk / (1.0 + L / cp * dqs), 0.0, P)
            return P - E, (-L / cp * E / mk, E / mk)

        P, (dT, dq) = jax.lax.scan(level, jnp.zeros_like(T[0]), (T, q, p, m, source))
        return dT, dq, P

    @staticmethod
    def fix_negative(q, m):
        """Set negative q to zero and rescale the column so its water is conserved."""
        total = (q * m).sum(0)
        pos = jnp.maximum(q, 0.0)
        ptot = (pos * m).sum(0)
        scale = jnp.where(ptot > 0, jnp.maximum(total, 0.0) / jnp.maximum(ptot, 1e-300), 0.0)
        return pos * scale

    def initial_humidity(self, T, p, gas_constant_dry, sigma=None):
        """Initial q: the initial relative humidity near the surface, decreasing linearly to
        zero at sigma = 0.25 (a dry stratosphere; an isothermal start would otherwise put
        tens of g/kg of water into the top layers)."""
        rh = self.initial_relative_humidity
        if sigma is not None:
            rh = rh * jnp.clip((sigma - 0.25) / 0.75, 0.0, 1.0)
        return rh * self.q_sat(T, p, gas_constant_dry)
