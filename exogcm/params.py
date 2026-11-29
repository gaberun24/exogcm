"""Planet parameters: may differ per planet and can be batched (docs/developer-notes.md).

Only the parameters needed by the dynamical core are defined so far. Composition,
stellar, orbital and surface parameters are added with the milestones that use them.
Defaults are PlaSim's Earth values (p_earth.f90, plasimmod.f90).
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import jax


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Params:
    radius: float = 6371220.0          # planet radius [m]              (plarad)
    gravity: float = 9.80665           # surface gravity [m s-2]        (ga)
    # rotation period [s]; PlaSim derives it from its 360-day calendar:
    # 86400 * 359 / 360 = 86160 s (the real sidereal day is 86164 s)
    sidereal_day: float = 86400.0 * 359.0 / 360.0
    gas_constant: float = 287.0        # specific gas constant, dry [J kg-1 K-1] (gascon, p_earth.f90)
    kappa: float = 0.286               # R / cp                         (akap)
    surface_pressure: float = 101100.0 # global mean surface pressure [Pa] (psurf)

    @property
    def omega(self):
        """Rotation rate [s-1]."""
        import math
        return 2.0 * math.pi / self.sidereal_day

    @classmethod
    def from_mixture(cls, mixture, **kwargs) -> "Params":
        """Gas constant and kappa from a background gas mixture (exogcm.species.Mixture)."""
        return cls(gas_constant=mixture.gas_constant, kappa=mixture.kappa, **kwargs)

    def replace(self, **changes) -> "Params":
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values.update(changes)
        return Params(**values)
