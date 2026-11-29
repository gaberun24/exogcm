"""Gaussian latitudes and weights, ordered like PlaSim (gaussmod.f90: inigau).

PlaSim orders latitudes from north to south: mu[0] is the largest sin(latitude).
The weights sum to 2, i.e. they integrate over mu in [-1, 1].
Computed once on the host in float64; these are setup tables, not traced values.
"""
from __future__ import annotations

import numpy as np


def gaussian_latitudes(nlat: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (mu, weights): sin(latitude) at the Gaussian points and their weights.

    Both have shape (nlat,), north to south, float64.
    """
    if nlat < 2 or nlat % 2:
        raise ValueError(f"nlat must be even and >= 2, got {nlat}")
    x, w = np.polynomial.legendre.leggauss(nlat)   # ascending: south to north
    return x[::-1].copy(), w[::-1].copy()
