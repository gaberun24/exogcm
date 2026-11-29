"""Gas species table and mixture thermodynamics (docs/developer-notes.md).

Every gas is one row: molar mass, specific heat, phase-change data and the saturation
curve. Nothing in the dynamics or the condensation code names a gas; everything comes
from here.

DATA QUALITY: molar masses, triple and critical points are standard values. The
specific heats are single representative values (temperature dependence ignored), and
the saturation curves of all gases except water are one-term Clausius-Clapeyron fits
through the triple point with a constant latent heat. That is adequate for model
development and gives e.g. CO2 frost points of 195 K at 1 bar and 148 K at 610 Pa, but
it must be replaced by tabulated data (e.g. Fray & Schmitt 2009 for ices, NIST for
fluids) before scientific use. Values marked "approx." are particularly uncertain.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

R_UNIVERSAL = 8.314462618  # J mol-1 K-1


@dataclass(frozen=True)
class Species:
    name: str
    molar_mass: float          # kg mol-1
    cp: float                  # specific heat of the gas at constant pressure, J kg-1 K-1
    t_triple: float | None     # K
    p_triple: float | None     # Pa
    l_sublimation: float | None  # J kg-1, at the triple point
    l_vaporisation: float | None  # J kg-1, at the triple point
    t_critical: float | None   # K
    p_critical: float | None   # Pa
    # optional Magnus fit (p = a exp(b (T - t_triple) / (T - c))), used instead of CC
    magnus: tuple[float, float, float] | None = None

    @property
    def gas_constant(self) -> float:
        """Specific gas constant, J kg-1 K-1."""
        return R_UNIVERSAL / self.molar_mass

    @property
    def condensable(self) -> bool:
        return self.t_triple is not None and (self.l_sublimation or self.magnus) is not None

    def saturation_pressure(self, T):
        """Saturation vapour pressure over the condensed phase [Pa] (ice below the triple
        point, liquid above). Works on JAX and NumPy arrays."""
        T = jnp.asarray(T)
        if self.magnus is not None:
            a, b, c = self.magnus
            return a * jnp.exp(b * (T - self.t_triple) / (T - c))
        if not self.condensable:
            raise ValueError(f"{self.name} has no saturation curve")
        rv = self.gas_constant
        l_ice = self.l_sublimation
        l_liq = self.l_vaporisation if self.l_vaporisation else l_ice
        L = jnp.where(T < self.t_triple, l_ice, l_liq)
        return self.p_triple * jnp.exp(-L / rv * (1.0 / T - 1.0 / self.t_triple))

    def frost_point(self, p):
        """Temperature at which the gas condenses at partial pressure p [K] (inverse of
        :meth:`saturation_pressure`; Clausius-Clapeyron species only)."""
        if self.magnus is not None:
            a, b, c = self.magnus
            y = jnp.log(jnp.asarray(p) / a)
            return (b * self.t_triple - c * y) / (b - y)
        rv = self.gas_constant
        p = jnp.asarray(p)
        l_ice = self.l_sublimation
        l_liq = self.l_vaporisation if self.l_vaporisation else l_ice
        L = jnp.where(p < self.p_triple, l_ice, l_liq)
        return 1.0 / (1.0 / self.t_triple - rv / L * jnp.log(p / self.p_triple))


# fmt: off
SPECIES: dict[str, Species] = {s.name: s for s in [
    # water: PlaSim's Magnus fit over liquid (p_earth.f90 ra1, ra2, ra4), used over ice too as in PlaSim
    Species("H2O", 18.015e-3, 1870.0, 273.16, 611.657, 2.834e6, 2.501e6, 647.10, 22.064e6,
            magnus=(610.78, 17.2693882, 35.86)),
    Species("CO2", 44.010e-3,  820.0, 216.58, 5.185e5, 5.9e5,  3.47e5,  304.13, 7.3773e6),
    Species("N2",  28.013e-3, 1040.0,  63.15, 1.252e4, 2.5e5,  1.99e5,  126.19, 3.3958e6),
    Species("CH4", 16.043e-3, 2220.0,  90.69, 1.17e4,  5.86e5, 5.1e5,   190.56, 4.599e6),   # L approx.
    Species("NH3", 17.031e-3, 2060.0, 195.40, 6.06e3,  1.66e6, 1.37e6,  405.40, 11.33e6),   # L approx.
    Species("CO",  28.010e-3, 1040.0,  68.13, 1.54e4,  2.9e5,  2.15e5,  132.90, 3.494e6),   # L approx.
    Species("O2",  31.999e-3,  918.0,  54.36, 146.3,   2.4e5,  2.13e5,  154.58, 5.043e6),   # L approx.
    Species("Ar",  39.948e-3,  520.0,  83.81, 6.89e4,  1.9e5,  1.61e5,  150.69, 4.863e6),   # L approx.
    Species("H2",   2.016e-3, 14300.0, 13.80, 7.04e3,  None,   None,     33.20, 1.296e6),   # no fit yet
    Species("He",   4.0026e-3, 5193.0, None,  None,    None,   None,      5.19, 2.27e5),
]}
# fmt: on


@dataclass(frozen=True)
class Mixture:
    """A well-mixed background gas mixture given by mole fractions."""

    mole_fractions: dict[str, float]

    def __post_init__(self):
        total = sum(self.mole_fractions.values())
        if not 0.999 < total < 1.001:
            raise ValueError(f"mole fractions must sum to 1, got {total}")
        unknown = set(self.mole_fractions) - set(SPECIES)
        if unknown:
            raise ValueError(f"unknown species: {sorted(unknown)}")

    @property
    def molar_mass(self) -> float:
        return sum(x * SPECIES[s].molar_mass for s, x in self.mole_fractions.items())

    @property
    def mass_fractions(self) -> dict[str, float]:
        m = self.molar_mass
        return {s: x * SPECIES[s].molar_mass / m for s, x in self.mole_fractions.items()}

    @property
    def gas_constant(self) -> float:
        return R_UNIVERSAL / self.molar_mass

    @property
    def cp(self) -> float:
        """Mass-weighted specific heat, J kg-1 K-1."""
        return sum(w * SPECIES[s].cp for s, w in self.mass_fractions.items())

    @property
    def kappa(self) -> float:
        return self.gas_constant / self.cp

    def partial_pressure(self, species: str, p):
        return self.mole_fractions.get(species, 0.0) * p


EARTH_AIR = Mixture({"N2": 0.7808, "O2": 0.2095, "Ar": 0.0093, "CO2": 0.0004})
