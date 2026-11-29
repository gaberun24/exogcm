"""BandRadiation: correlated-k gas optics + two-stream solvers for the model columns.

Every band carries both thermal emission (longwave solver) and stellar flux (shortwave
solver); the two are linear and computed separately, then added. The optical depth of a
layer in band b, g-point i is

    tau = k_mix(p, T)[b, i] * dp / g  +  sum over CIA pairs  +  water vapour continuum
          +  (Rayleigh, shortwave only)

with k_mix the mixture table per kg of air (exogcm.radiation.ktable).

Clouds (M5 step 4b): with cloud cover c and in-cloud water path W per layer, the cloudy
part of each layer adds tau_c = ext_b W with single-scattering albedo and asymmetry of the
band (exogcm.radiation.cloud_optics); the longwave solver sees its absorption part
lw_abs_b W. Clear and cloudy parts are combined per layer (solver.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from exogcm.radiation.bands import BandSet
from exogcm.radiation.continuum import CIATable, WaterContinuum
from exogcm.radiation.ktable import KTable, KTableQ
from exogcm.radiation.solver import cloud_transmissivity, longwave_fluxes, shortwave_fluxes

AVOGADRO = 6.02214076e23


@dataclass(frozen=True, eq=False)
class BandRadiation:
    bands: BandSet
    ktable: KTable | None                    # mixture table per kg of air (None: no lines)
    mole_fractions: dict[str, float]
    molar_mass: float                        # kg/mol of the mixture
    stellar_fractions: np.ndarray            # (nb,) fraction of the stellar flux per band
    rayleigh_sigma: np.ndarray               # (nb,) mixture cross-section per molecule [m2]
    cia: tuple[CIATable, ...] = ()
    diffusivity: float = 1.66
    surface_emissivity: float = 1.0
    # with a water cycle: the line mixture including water vapour, interpolated in q
    # (replaces ktable when the model passes q)
    ktable_vapour: KTableQ | None = None
    # water vapour continuum (MT_CKD), gray per band, with the model's humidity
    water_continuum: WaterContinuum | None = None
    band = True                              # tells PlanetPhysics to pass mu0 and albedo

    def optical_depth(self, p, dp, T, gravity, q=None):
        """Absorption optical depth (..., nb, ng) and Rayleigh optical depth (..., nb)."""
        nb, ng = self.bands.nb, self.bands.ng
        if self.ktable_vapour is not None and q is not None:
            tau = self.ktable_vapour.interp(p, T, q) * (dp / gravity)[..., None, None]
        elif self.ktable is not None:
            tau = self.ktable.interp(p, T) * (dp / gravity)[..., None, None]
        else:
            tau = jnp.zeros(T.shape + (nb, ng), T.dtype)
        R = 8.314462618 / self.molar_mass
        for c in self.cia:
            xa = self.mole_fractions.get(c.pair[0], 0.0)
            xb = self.mole_fractions.get(c.pair[1], 0.0)
            if xa > 0 and xb > 0:
                tau = tau + c.tau(xa, xb, p, dp, T, R, gravity)[..., None]
        if self.water_continuum is not None and q is not None:
            tau = tau + self.water_continuum.tau(p, dp, T, q, gravity,
                                                 self.molar_mass)[..., None]
        n_col = dp / gravity / (self.molar_mass / AVOGADRO)           # molecules per m2
        tau_ray = n_col[..., None] * jnp.asarray(self.rayleigh_sigma, T.dtype)
        return tau, tau_ray

    def compute_in_blocks(self, rows: int, sigmah, dsigma, T, Ts, ps, cp, gravity, mu0, flux_toa,
                          albedo, clouds=None, q=None):
        """compute() on blocks of ``rows`` latitude rows, one block after the other
        (jax.lax.map): the same numbers with the memory of one block. At T85 the band scheme
        with water vapour would need 11 GB for the whole grid at once."""
        import jax
        nlev, nlat, nlon = T.shape
        nb = nlat // rows
        b3 = lambda x: jnp.moveaxis(x.reshape(nlev, nb, rows, nlon), 1, 0)   # noqa: E731
        b2 = lambda x: jnp.broadcast_to(jnp.asarray(x, T.dtype), (nlat, nlon)).reshape(nb, rows, nlon)  # noqa: E731
        xs = {"T": b3(T), "Ts": b2(Ts), "ps": b2(ps), "mu0": b2(mu0), "flux": b2(flux_toa),
              "albedo": b2(albedo)}
        optics = None
        if q is not None:
            xs["q"] = b3(q)
        if clouds is not None:
            optics, cover, path, *rest = clouds
            xs["cover"], xs["path"] = b3(cover), b3(path)
            if rest and rest[0] is not None:
                xs["ice"] = b3(rest[0])

        def one(x):
            cl = None if optics is None else (optics, x["cover"], x["path"], x.get("ice"))
            return self.compute(sigmah, dsigma, x["T"], x["Ts"], x["ps"], cp, gravity, x["mu0"],
                                x["flux"], x["albedo"], cl, x.get("q"))

        out = jax.lax.map(one, xs)
        return {k: (jnp.moveaxis(v, 0, 1).reshape(nlev, nlat, nlon) if v.ndim == 4
                    else v.reshape(nlat, nlon)) for k, v in out.items()}

    def compute(self, sigmah, dsigma, T, Ts, ps, cp, gravity, mu0, flux_toa, albedo,
                clouds=None, q=None):
        """Heating and surface fluxes.

        T: (nlev, nlat, nlon); Ts, ps, mu0, flux_toa (stellar flux normal to the beam,
        S/r^2), albedo: (nlat, nlon); clouds: optional (optics, cover, path), with the cover
        and in-cloud water path [kg m-2] per layer (nlev, nlat, nlon) and CloudOptics for
        these bands; q: water vapour [kg/kg] (nlev, nlat, nlon), used with ktable_vapour.
        Returns dict with dT [K/s], sw_abs_surface, lw_down_surface, olr, sw_up_toa
        [W m-2].
        """
        sigma_full = 0.5 * (jnp.concatenate([jnp.zeros(1, T.dtype), jnp.asarray(sigmah[:-1], T.dtype)])
                            + jnp.asarray(sigmah, T.dtype))
        p = sigma_full[:, None, None] * ps[None]
        dp = jnp.asarray(dsigma, T.dtype)[:, None, None] * ps[None]
        tau_abs, tau_ray = self.optical_depth(p, dp, T, gravity, q)       # (nlev,...,nb,ng), (nlev,...,nb)
        gw = jnp.asarray(self.bands.gw, T.dtype)

        # longwave
        B = self.bands.planck(T)[..., None]                            # (nlev,...,nb,1)
        Bs = self.bands.planck(Ts)[..., None]                          # (...,nb,1)
        cloud_tr = sw_cloud = None
        if clouds is not None:
            optics, cover, path, *rest = clouds
            ice = rest[0] if rest else None
            cover_b = cover[..., None, None]                           # (nlev,...,1,1)
            ext, ssa, asym, lw_tau = optics.layer(path, ice)           # (nlev,...,nb)
            cloud_tr = cloud_transmissivity(cover_b, lw_tau[..., None], self.diffusivity)
            sw_cloud = (cover_b, ext[..., None], ssa[..., None], asym[..., None])
        lw_up, lw_dn = longwave_fluxes(tau_abs, B, Bs, self.surface_emissivity, self.diffusivity,
                                       cloud_tr)
        lw_up = (lw_up * gw).sum((-1, -2))
        lw_dn = (lw_dn * gw).sum((-1, -2))

        # shortwave
        lit = mu0 > 0
        mu = jnp.where(lit, mu0, 1.0)
        top = jnp.where(lit, flux_toa * mu0, 0.0)[..., None, None] \
            * jnp.asarray(self.stellar_fractions, T.dtype)[:, None]   # (...,nb,1)
        tau_sw = tau_abs + tau_ray[..., None]
        omega = jnp.where(tau_sw > 0, tau_ray[..., None] / jnp.maximum(tau_sw, 1e-30), 0.0)
        g_asym = jnp.zeros_like(tau_sw)
        d_dir, d_dif, sw_up = shortwave_fluxes(tau_sw, omega, g_asym, mu[..., None, None],
                                               albedo[..., None, None], top, sw_cloud)
        sw_dn = ((d_dir + d_dif) * gw).sum((-1, -2))
        sw_up = (sw_up * gw).sum((-1, -2))

        net_dn = (lw_dn - lw_up) + (sw_dn - sw_up)                     # (nlev+1, ...)
        dT = gravity / cp * (net_dn[:-1] - net_dn[1:]) / dp
        return {"dT": dT, "sw_abs_surface": sw_dn[-1] - sw_up[-1], "lw_down_surface": lw_dn[-1],
                "olr": lw_up[0], "sw_up_toa": sw_up[0], "sw_down_toa": sw_dn[0]}


def gray_band_radiation(kappa_lw: float, molar_mass: float, mole_fractions: dict[str, float],
                        edges=None, ng: int = 1, t_star: float = 5772.0,
                        rayleigh: bool = False, diffusivity: float = 1.0,
                        thermal_cutoff: float = 4000.0) -> BandRadiation:
    """A band scheme with a gray absorber of mass absorption coefficient kappa_lw [m2/kg]
    in the bands whose centre is below ``thermal_cutoff`` [cm-1] and none above. For tests
    and as a bridge from the gray scheme R0."""
    from exogcm.radiation.continuum import rayleigh_cross_section
    edges = np.array([1e-2, 4000.0, 50000.0]) if edges is None else np.asarray(edges)
    bands = BandSet.build(edges, ng=ng, t_max=1000.0)
    nb = bands.nb
    k = np.zeros((2, 2, nb, ng))
    k[:, :, bands.centres < thermal_cutoff, :] = kappa_lw
    table = KTable(p=np.array([1e-2, 1e8]), T=np.array([10.0, 3000.0]), k=k, gw=bands.gw)
    ray = rayleigh_cross_section(edges, mole_fractions) if rayleigh else np.zeros(nb)
    return BandRadiation(bands=bands, ktable=table, mole_fractions=mole_fractions,
                         molar_mass=molar_mass, stellar_fractions=bands.stellar_fractions(t_star),
                         rayleigh_sigma=ray, diffusivity=diffusivity)
