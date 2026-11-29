"""Dry convective adjustment (simplified counterpart of PlaSim rainmod mkdca).

Pairs of adjacent layers that are statically unstable (potential temperature decreasing
upward) are mixed to a common potential temperature, conserving sum(m cp T) of the pair.
The sweep is repeated from the bottom upward ``sweeps`` times, which removes unstable
regions of any depth after enough passes.
"""
from __future__ import annotations

import jax.numpy as jnp


def dry_adjustment(T, sigma, dsigma, kappa: float, sweeps: int | None = None):
    """Return the adjusted temperature (nlev, nlat, nlon). Mass per layer ~ dsigma.

    The sweeps and the pairs within a sweep are loops of the compiled program (lax.fori_loop
    and lax.scan), not unrolled: the result is the same, the GPU compiler's work far less."""
    import jax
    nlev = T.shape[0]
    sweeps = 2 * nlev if sweeps is None else sweeps
    pi = jnp.asarray(sigma, T.dtype) ** kappa                 # Exner factor (ps cancels)
    m = jnp.asarray(dsigma, T.dtype)

    def pair(T, k):                                           # pair (k-1 above, k below)
        Tu, Tl = T[k - 1], T[k]
        th_up, th_lo = Tu / pi[k - 1], Tl / pi[k]
        unstable = th_up < th_lo
        th_mix = (m[k - 1] * Tu + m[k] * Tl) / (m[k - 1] * pi[k - 1] + m[k] * pi[k])
        T = T.at[k - 1].set(jnp.where(unstable, th_mix * pi[k - 1], Tu))
        T = T.at[k].set(jnp.where(unstable, th_mix * pi[k], Tl))
        return T, None

    def sweep(_, T):
        return jax.lax.scan(pair, T, jnp.arange(nlev - 1, 0, -1))[0]

    return jax.lax.fori_loop(0, sweeps, sweep, T)
