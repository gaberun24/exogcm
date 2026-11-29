"""Static configuration: everything that fixes array shapes or compiled code paths.

A ``Config`` is hashable and is passed to jitted functions as a static argument.
All planets in one batch share the same ``Config`` (docs/developer-notes.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import jax

# Resolutions supported by PlaSim's FFT (fftmod.f90), as (truncation, nlat).
# nlon = 2 * nlat and truncation = (nlon - 1) // 3 (plasimmod.f90:100-101).
SUPPORTED_NLAT = (32, 48, 64, 96, 128, 160, 192, 256)


def enable_x64() -> None:
    """Switch JAX to 64-bit floats. Call before creating any arrays."""
    jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class Config:
    """Fixed model configuration.

    Parameters
    ----------
    nlat : number of Gaussian latitudes (32 -> T21, 64 -> T42, ...)
    nlev : number of vertical sigma levels
    precision : 32 or 64 bit floats; 64 needs :func:`enable_x64`
    """

    nlat: int = 32
    nlev: int = 10
    precision: int = 64

    def __post_init__(self) -> None:
        if self.nlat % 2 or self.nlat < 4:
            raise ValueError(f"nlat must be even and >= 4, got {self.nlat}")
        if self.nlev < 1:
            raise ValueError(f"nlev must be >= 1, got {self.nlev}")
        if self.precision not in (32, 64):
            raise ValueError(f"precision must be 32 or 64, got {self.precision}")

    @property
    def nlon(self) -> int:
        return 2 * self.nlat

    @property
    def truncation(self) -> int:
        """Triangular truncation T (T21 for nlat=32)."""
        return (self.nlon - 1) // 3

    @property
    def ncoef(self) -> int:
        """Number of complex spectral coefficients, (T+1)(T+2)/2 (NCSP in PlaSim)."""
        t = self.truncation
        return (t + 1) * (t + 2) // 2

    @property
    def real_dtype(self):
        import jax.numpy as jnp
        return jnp.float64 if self.precision == 64 else jnp.float32

    @property
    def complex_dtype(self):
        import jax.numpy as jnp
        return jnp.complex128 if self.precision == 64 else jnp.complex64

    @classmethod
    def from_truncation(cls, truncation: int, **kwargs) -> "Config":
        """Build a config from the PlaSim truncation number (21, 42, 63, ...)."""
        table = {21: 32, 31: 48, 42: 64, 63: 96, 85: 128, 106: 160, 127: 192, 170: 256}
        if truncation not in table:
            raise ValueError(f"unsupported truncation T{truncation}; use one of {sorted(table)}")
        return cls(nlat=table[truncation], **kwargs)
