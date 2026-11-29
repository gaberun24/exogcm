"""Model state: time-dependent prognostic fields (docs/developer-notes.md).

Spectral fields are complex arrays, level-first: (nlev, ncoef) or (ncoef,), with
coefficients ordered like PlaSim (zonal wavenumber m outer, total wavenumber n inner;
see :mod:`exogcm.grid.spectral`). Fields are non-dimensional as in PlaSim:
radius = 1, time in units of 1/Omega, temperature in units of ct = (a Omega)^2 / R.

The leapfrog scheme needs two time levels: ``current`` (t) and ``previous``
(t - dt, already Robert-filtered), like PlaSim's s*p and s*m arrays.
``humidity`` is the specific humidity of water vapour [kg/kg] (spectral, like PlaSim's
sqp); it is None in dry runs, so dry runs and their tests are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from exogcm.config import Config


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SpectralFields:
    vorticity: jax.Array      # absolute vorticity, (nlev, ncoef)           (sz)
    divergence: jax.Array     # (nlev, ncoef)                               (sd)
    temperature: jax.Array    # deviation from reference profile t0, (nlev, ncoef) (st)
    log_ps: jax.Array         # ln(ps / psurf), (ncoef,)                    (sp)
    mean_ps: jax.Array        # target global-mean surface pressure [Pa], scalar
                              # (= atmospheric mass * g / area; used by the mass fixer)
    humidity: jax.Array | None = None   # specific humidity [kg/kg], (nlev, ncoef) or None

    @classmethod
    def zeros(cls, config: Config, mean_ps: float = 0.0, moist: bool = False) -> "SpectralFields":
        z = lambda s: jnp.zeros(s, dtype=config.complex_dtype)
        shape3 = (config.nlev, config.ncoef)
        return cls(vorticity=z(shape3), divergence=z(shape3), temperature=z(shape3),
                   log_ps=z((config.ncoef,)),
                   mean_ps=jnp.asarray(mean_ps, dtype=config.real_dtype),
                   humidity=z(shape3) if moist else None)

    def replace(self, **changes) -> "SpectralFields":
        values = dict(vorticity=self.vorticity, divergence=self.divergence,
                      temperature=self.temperature, log_ps=self.log_ps,
                      mean_ps=self.mean_ps, humidity=self.humidity)
        values.update(changes)
        return SpectralFields(**values)

    def map(self, f, *others: "SpectralFields") -> "SpectralFields":
        """Apply f field by field (also to several SpectralFields at once)."""
        return jax.tree_util.tree_map(f, self, *others)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class State:
    current: SpectralFields   # time t
    previous: SpectralFields  # time t - dt (Robert-filtered)
    step: jax.Array           # completed time steps, int32 scalar
    surface: Any = None       # surface state of a stateful physics package (pytree) or None

    @classmethod
    def zeros(cls, config: Config) -> "State":
        f = SpectralFields.zeros(config)
        return cls(current=f, previous=f, step=jnp.zeros((), dtype=jnp.int32))

    def replace(self, **changes) -> "State":
        values = dict(current=self.current, previous=self.previous, step=self.step,
                      surface=self.surface)
        values.update(changes)
        return State(**values)
