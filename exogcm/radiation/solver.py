"""Two-stream radiative transfer solvers (vectorised over columns, bands and g-points).

Arrays are level-first: optical depths per layer have shape (nlev, ...) with index 0 at
the top; fluxes are on half levels (nlev+1, ...), index 0 = top of atmosphere.

Longwave: no scattering, isothermal-layer source, diffusivity factor D (1.66 by default),
i.e. layer transmissivity exp(-D d_tau). With D = 1 and one band this is identical to the
gray scheme (exogcm.physics.gray_radiation).

Shortwave: delta-Eddington two-stream layer reflectance/transmittance (Meador & Weaver
1980 coefficients, as in ecRad's calc_reflectance_transmittance) combined with the adding
method (diffuse and direct albedos of the stack below each interface, then a downward
sweep). Asymmetry factor g = 0 is enough for gas Rayleigh scattering; delta scaling is
applied for non-zero g (clouds).

Partial cloud cover c of a layer (M5 step 4b): the layer's reflectances and
transmittances are the cover-weighted means of its clear and its cloudy part (gas +
cloud), and in the longwave its transmissivity is (1 - c) t_clear + c t_cloudy. Between
the layers the fluxes are horizontally mixed, i.e. the clouds of different layers overlap
at random (as in PlaSim).
"""
from __future__ import annotations

import jax.numpy as jnp


# --------------------------------------------------------------------- longwave

def longwave_fluxes(dtau, B_layer, B_surface, emissivity=1.0, diffusivity=1.66,
                    cloud_tr=None):
    """Upward and downward fluxes [W m-2] on half levels.

    dtau: (nlev, ...) layer optical depth; B_layer: (nlev, ...) layer pi*B (band-integrated,
    already multiplied by the g weight if summing over g); B_surface: (...) surface pi*B;
    cloud_tr: optional (nlev, ...) factor of the layer transmissivity from clouds,
    1 - c (1 - exp(-D tau_cloud)) (see cloud_transmissivity).
    Returns (up, down), each (nlev+1, ...).
    """
    nlev = dtau.shape[0]
    tr = jnp.exp(-diffusivity * dtau)
    if cloud_tr is not None:
        tr = tr * cloud_tr
    shape = jnp.broadcast_shapes(tr.shape[1:], jnp.shape(B_surface), B_layer.shape[1:])
    B_surface = jnp.broadcast_to(B_surface, shape)
    down = [jnp.zeros(shape, tr.dtype)]
    for k in range(nlev):
        down.append(down[-1] * tr[k] + (1.0 - tr[k]) * B_layer[k])
    up = [emissivity * B_surface + (1.0 - emissivity) * down[-1]]
    for k in range(nlev - 1, -1, -1):
        up.append(up[-1] * tr[k] + (1.0 - tr[k]) * B_layer[k])
    return jnp.stack(up[::-1]), jnp.stack(down)


def cloud_transmissivity(cover, tau_abs, diffusivity=1.66):
    """Grid-mean longwave transmissivity factor of partly cloudy layers: the cloudy part
    (cover c) transmits exp(-D tau_abs) of what the clear part transmits."""
    return 1.0 - cover * (1.0 - jnp.exp(-diffusivity * tau_abs))


# -------------------------------------------------------------------- shortwave

def delta_eddington_layer(tau, omega, g, mu0):
    """Layer properties for the adding method.

    Returns (R_dif, T_dif, R_dir, T_dir_diff, T_dir_dir), each with the shape of tau.
    R_dir/T_dir_diff are per unit direct flux at the top of the layer.
    """
    # delta scaling
    f = g * g
    tau_s = tau * (1.0 - omega * f)
    omega_s = omega * (1.0 - f) / (1.0 - omega * f)
    g_s = g / (1.0 + g)
    omega_s = jnp.clip(omega_s, 0.0, 1.0 - 1e-9)       # avoid the conservative singularity

    gamma1 = (7.0 - omega_s * (4.0 + 3.0 * g_s)) * 0.25
    gamma2 = -(1.0 - omega_s * (4.0 - 3.0 * g_s)) * 0.25
    gamma3 = (2.0 - 3.0 * g_s * mu0) * 0.25
    gamma4 = 1.0 - gamma3
    alpha1 = gamma1 * gamma4 + gamma2 * gamma3
    alpha2 = gamma1 * gamma3 + gamma2 * gamma4

    k = jnp.sqrt(jnp.maximum((gamma1 - gamma2) * (gamma1 + gamma2), 1e-12))
    e = jnp.exp(-k * tau_s)
    e2 = e * e
    k2e = 2.0 * k * e
    rf = 1.0 / (k + gamma1 + (k - gamma1) * e2)
    T_dif = k2e * rf
    R_dif = gamma2 * (1.0 - e2) * rf

    T_dd = jnp.exp(-tau_s / mu0)
    k_mu0 = k * mu0
    # avoid the removable singularity at k*mu0 = 1
    k_mu0 = jnp.where(jnp.abs(1.0 - k_mu0 * k_mu0) < 1e-6, k_mu0 * (1.0 + 1e-5), k_mu0)
    factor = omega_s / (1.0 - k_mu0 * k_mu0)
    kg3 = k * gamma3
    kg4 = k * gamma4
    R_dir = factor * ((1.0 - k_mu0) * (alpha2 + kg3)
                      - (1.0 + k_mu0) * (alpha2 - kg3) * e2
                      - k2e * (gamma3 - alpha2 * mu0) * T_dd) * rf
    T_dir_diff = -factor * ((1.0 + k_mu0) * (alpha1 + kg4) * T_dd
                            - (1.0 - k_mu0) * (alpha1 - kg4) * e2 * T_dd
                            - k2e * (gamma4 + alpha1 * mu0)) * rf
    R_dir = jnp.clip(R_dir, 0.0, 1.0)
    T_dir_diff = jnp.clip(T_dir_diff, 0.0, 1.0 - T_dd)
    return R_dif, T_dif, R_dir, T_dir_diff, T_dd


def add_cloud(tau, omega, g, tau_c, omega_c, g_c):
    """Optical properties of the cloudy part of a layer: gas (tau, omega, g) + cloud."""
    tau_t = tau + tau_c
    sca = omega * tau + omega_c * tau_c
    om = jnp.where(tau_t > 0, sca / jnp.where(tau_t > 0, tau_t, 1.0), 0.0)
    gg = jnp.where(sca > 0, (g * omega * tau + g_c * omega_c * tau_c)
                   / jnp.where(sca > 0, sca, 1.0), 0.0)
    return tau_t, om, gg


def shortwave_fluxes(tau, omega, g, mu0, albedo, flux_top, cloud=None):
    """Shortwave fluxes on half levels with the adding method.

    tau, omega, g: (nlev, ...) layer optical depth, single-scattering albedo, asymmetry.
    mu0: (...) cosine of the zenith angle (> 0 where lit); albedo: (...) surface albedo
    (same for direct and diffuse); flux_top: (...) downward direct flux at TOA, i.e.
    S * mu0 (zero at night). cloud: optional (cover, tau_c, omega_c, g_c), each
    broadcastable to tau: the cloud in the cloudy part of each layer.
    Returns (down_direct, down_diffuse, up), each (nlev+1, ...).
    """
    nlev = tau.shape[0]
    shape = tau.shape[1:]
    flux_top = jnp.broadcast_to(flux_top, shape)
    albedo = jnp.broadcast_to(albedo, shape)
    mu = jnp.broadcast_to(jnp.maximum(mu0, 1e-3), shape)
    R_dif, T_dif, R_dir, T_dd_dif, T_dd = delta_eddington_layer(tau, omega, g, mu)
    if cloud is not None:
        c, tau_c, omega_c, g_c = cloud
        cloudy = delta_eddington_layer(*add_cloud(tau, omega, g, tau_c, omega_c, g_c), mu)
        c = jnp.broadcast_to(c, tau.shape)
        R_dif, T_dif, R_dir, T_dd_dif, T_dd = (
            (1.0 - c) * clear + c * cld for clear, cld in
            zip((R_dif, T_dif, R_dir, T_dd_dif, T_dd), cloudy))

    # upward sweep: albedos of everything below each interface
    A_dif = [albedo]
    A_dir = [albedo]
    for k in range(nlev - 1, -1, -1):
        inv = 1.0 / (1.0 - A_dif[-1] * R_dif[k])
        A_dir.append(R_dir[k] + T_dif[k] * (T_dd[k] * A_dir[-1] + T_dd_dif[k] * A_dif[-1]) * inv)
        A_dif.append(R_dif[k] + T_dif[k] * T_dif[k] * A_dif[-1] * inv)
    A_dif = A_dif[::-1]     # index i = interface i (0 = TOA, nlev = surface)
    A_dir = A_dir[::-1]

    # downward sweep
    d_dir = [flux_top]
    d_dif = [jnp.zeros_like(flux_top)]
    for k in range(nlev):
        inv = 1.0 / (1.0 - R_dif[k] * A_dif[k + 1])
        dir_below = d_dir[-1] * T_dd[k]
        dif_below = (T_dif[k] * d_dif[-1] + T_dd_dif[k] * d_dir[-1]
                     + R_dif[k] * A_dir[k + 1] * dir_below) * inv
        d_dir.append(dir_below)
        d_dif.append(dif_below)
    d_dir = jnp.stack(d_dir)
    d_dif = jnp.stack(d_dif)
    up = jnp.stack(A_dif) * d_dif + jnp.stack(A_dir) * d_dir
    return d_dir, d_dif, up
