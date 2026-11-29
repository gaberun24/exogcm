"""Condensation and freeze-out of one gas species (docs/developer-notes.md).

Atmosphere: where a layer is colder than the frost point of the species at its partial
pressure, enough gas condenses to warm the layer back to the frost point with the
released latent heat:  dm = cp m (T_f - T) / L.  The condensate falls to the surface
within the time step (no clouds yet).

Surface: the surface ice reservoir buffers the surface temperature. If the surface would
cool below the frost point, gas freezes out and its latent heat keeps the surface at
the frost point; if it would warm above it while ice is present, ice sublimates and the
latent heat is taken from the surface.

All mass changes are passed to the conservative mass exchange, so the surface pressure
responds (variable atmospheric mass, M2).

LIMITATION: the atmosphere has one global composition (M2). The partial pressure is
mole_fraction * p with a fixed mole fraction, which is exact only when the condensing
gas is the bulk constituent (e.g. CO2 on Mars). Trace condensables need transported
tracers (later milestone).
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from exogcm.species import SPECIES, Species


@dataclass(frozen=True)
class Condensable:
    species: str = "CO2"
    mole_fraction: float = 1.0
    ice_albedo: float = 0.6
    ice_albedo_depth: float = 10.0     # kg m-2 of ice for full ice albedo

    @property
    def sp(self) -> Species:
        return SPECIES[self.species]

    @property
    def latent_heat(self) -> float:
        """Latent heat of deposition [J/kg] (all condensation is treated as solid)."""
        s = self.sp
        return s.l_sublimation if s.l_sublimation else s.l_vaporisation

    def frost_point(self, p):
        return self.sp.frost_point(self.mole_fraction * p)

    def atmosphere(self, T, p, m, cp):
        """Layer condensation. T, p, m: layer temperature, pressure, mass (kg m-2).

        Returns (dT to apply, dm >= 0 condensed mass in kg m-2)."""
        tf = self.frost_point(p)
        deficit = jnp.maximum(tf - T, 0.0)
        dm = cp * m * deficit / self.latent_heat
        return deficit, dm

    def surface(self, Ts_star, ice, ps, heat_capacity):
        """Phase change at the surface after the surface temperature update.

        Ts_star: surface temperature before phase change; ice: reservoir [kg m-2].
        Returns (Ts, ice_new, flux) where flux > 0 is condensation onto the surface
        (mass removed from the atmosphere) in kg m-2 over this update.
        """
        L = self.latent_heat
        tf = self.frost_point(ps)
        condense = jnp.maximum(tf - Ts_star, 0.0) * heat_capacity / L
        sublimate = jnp.minimum(jnp.maximum(Ts_star - tf, 0.0) * heat_capacity / L, ice)
        Ts = Ts_star + (condense - sublimate) * L / heat_capacity
        return Ts, ice + condense - sublimate, condense - sublimate

    def albedo(self, ground_albedo, ice):
        f = jnp.clip(ice / self.ice_albedo_depth, 0.0, 1.0)
        return ground_albedo + f * (self.ice_albedo - ground_albedo)
