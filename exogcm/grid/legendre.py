"""Normalised associated Legendre functions, a port of PlaSim's legini (legmod.f90:30).

Conventions (identical to PlaSim, so spectral coefficients can be compared directly):

* normalisation: integral of P_n^m(mu)^2 over mu in [-1, 1] equals 1
  (so P_0^0 = 1/sqrt(2) and P_1^0 = sqrt(3/2) mu);
* Condon-Shortley phase (-1)^m;
* H_n^m(mu) = (1 - mu^2) dP_n^m/dmu is returned alongside P (PlaSim's ``qj``).

Coefficients are ordered with m outer and n inner: (0,0), (0,1), ..., (0,T), (1,1), ...
Computed on the host in float64 with the standard stable recurrence.
"""
from __future__ import annotations

import numpy as np


def _epsilon(n: np.ndarray | int, m: int) -> np.ndarray:
    """eps_n^m = sqrt((n^2 - m^2) / (4 n^2 - 1))."""
    n = np.asarray(n, dtype=np.float64)
    return np.sqrt((n * n - m * m) / (4.0 * n * n - 1.0))


def legendre_tables(mu: np.ndarray, truncation: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (P, H), each of shape (len(mu), ncoef), for triangular truncation T.

    P[l, k] = P_n^m(mu_l) and H[l, k] = (1 - mu_l^2) dP_n^m/dmu (mu_l) for the k-th
    (m, n) pair in PlaSim order.
    """
    mu = np.asarray(mu, dtype=np.float64)
    T = truncation
    ncoef = (T + 1) * (T + 2) // 2
    P = np.zeros((mu.size, ncoef))
    H = np.zeros((mu.size, ncoef))
    cos2 = 1.0 - mu * mu

    # Extended table up to n = T+1 per m, so H_T^m can use P_{T+1}^m.
    pmm = np.full_like(mu, np.sqrt(0.5))            # P_0^0
    k = 0
    for m in range(T + 1):
        if m > 0:
            # P_m^m = -sqrt((2m+1)/(2m)) * sqrt(1-mu^2) * P_{m-1}^{m-1}
            pmm = -np.sqrt((2.0 * m + 1.0) / (2.0 * m)) * np.sqrt(cos2) * pmm
        col = np.zeros((T + 3 - m, mu.size))        # n = m .. T+2
        col[0] = pmm
        col[1] = np.sqrt(2.0 * m + 3.0) * mu * pmm  # P_{m+1}^m
        for j in range(2, T + 3 - m):
            n = m + j
            # P_n = (mu P_{n-1} - eps_{n-1} P_{n-2}) / eps_n
            col[j] = (mu * col[j - 1] - _epsilon(n - 1, m) * col[j - 2]) / _epsilon(n, m)
        for j in range(T + 1 - m):
            n = m + j
            P[:, k] = col[j]
            # (1-mu^2) dP_n/dmu = (n+1) eps_n P_{n-1} - n eps_{n+1} P_{n+1}
            lower = col[j - 1] if j > 0 else 0.0
            H[:, k] = (n + 1) * _epsilon(n, m) * lower - n * _epsilon(n + 1, m) * col[j + 1]
            k += 1
    return P, H
