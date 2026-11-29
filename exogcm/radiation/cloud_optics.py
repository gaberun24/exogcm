"""Optical properties of liquid water clouds per spectral band (M5 step 4b).

The cloud water path W [kg m-2] of a layer (in the cloudy part) and the droplet effective
radius r_e set the cloud optics:

* **Stellar bands, 0.25-4 um** (Slingo 1989, J. Atmos. Sci. 46, 1419, the fit used in
  NCAR CCM3/CAM3): in four bands,
      tau = W (a + b / r_e),   1 - omega = c + d r_e,   g = e + f r_e
  with W in g m-2 and r_e in um (valid for 4.2 <= r_e <= 16.6 um). Every model band whose
  centre lies in 0.25-4 um gets the coefficients of the Slingo band that contains it;
  bands shortward of 0.25 um get those of the first band.
* **Thermal bands, beyond 4 um**: a gray absorber, mass absorption coefficient
  ``kappa_lw`` (PlaSim's acllwr, 0.1 m2 g-1), no scattering. In the longwave solver the
  cloudy part of a layer then has the emissivity 1 - exp(-D kappa_lw W), as in PlaSim.

The longwave solver has no scattering; in the stellar bands it gets the absorption part
tau (1 - omega) of the cloud. PlaSim uses Stephens' (1978) two-range fit instead of
Slingo's bands, because its shortwave scheme has two ranges only; with bands, Slingo's fit
is the natural choice (and keeps r_e as a physical parameter).

**Ice clouds.** The condensate of a layer is ice by the fraction f(T) of the mixed-phase
range (0 at and above 273.16 K, 1 at and below 238.16 K, linear between; moisture.py), with
the crystal effective radius r_i (default 30 um):

* stellar bands: geometric optics, tau = 3 W / (2 rho_ice r_i) (extinction efficiency 2,
  rho_ice = 917 kg m-3); 1 - omega from Slingo's linear fit c + d r evaluated at r_i (the
  absorption grows with the path length inside the particle; capped at 0.5); g = 0.77
  (typical of ice crystals, Fu 1996);
* thermal bands: gray absorption kappa_i = 0.005 + 1 / r_i [m2 g-1, r_i in um] (Ebert and
  Curry 1992, as in CAM3).

Liquid and ice parts of a layer add their optical depths, the single-scattering albedo and
the asymmetry are optical-depth weighted means (``CloudOptics.layer``). PlaSim treats every
cloud as liquid.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from exogcm.radiation.bands import band_flux_fraction

# Slingo (1989) Table 1, as in CCM3/CAM3 (abarl ... fbarl); bands 0.25-0.69, 0.69-1.19,
# 1.19-2.38, 2.38-4.00 um
SLINGO_UM = np.array([0.25, 0.69, 1.19, 2.38, 4.00])
SLINGO_A = np.array([2.817e-2, 2.682e-2, 2.264e-2, 1.281e-2])     # m2 g-1
SLINGO_B = np.array([1.305, 1.346, 1.454, 1.641])                 # um m2 g-1
SLINGO_C = np.array([-5.62e-8, -6.94e-6, 4.64e-4, 0.201])
SLINGO_D = np.array([1.63e-7, 2.35e-5, 1.24e-3, 7.56e-3])         # um-1
SLINGO_E = np.array([0.829, 0.794, 0.754, 0.826])
SLINGO_F = np.array([2.482e-3, 4.226e-3, 6.560e-3, 4.353e-3])     # um-1
R_EFF_RANGE = (4.2, 16.6)                                         # um, validity of the fit

KAPPA_LW = 100.0               # m2 kg-1 (PlaSim acllwr = 0.1 m2 g-1)
RHO_ICE = 917.0                # kg m-3
ICE_ASYM = 0.77
ICE_RADIUS_UM = 30.0
MAX_PATH = 1.0                 # kg m-2: cap of the in-cloud water path per layer (PlaSim)

# wavenumber edges [cm-1] of a minimal band set for the gray scheme: one thermal band
# beyond 4 um and the four Slingo bands (up to 0.1 um)
GRAY_EDGES = np.array([1e-2, 1e4 / 4.00, 1e4 / 2.38, 1e4 / 1.19, 1e4 / 0.69, 1e5])


@dataclass(frozen=True, eq=False)
class CloudOptics:
    ext: np.ndarray            # (nb,) extinction per kg of cloud water [m2 kg-1]
    ssa: np.ndarray            # (nb,) single-scattering albedo
    asym: np.ndarray           # (nb,) asymmetry factor
    lw_abs: np.ndarray         # (nb,) absorption per kg of cloud water [m2 kg-1]
    r_eff_um: float = 10.0
    stellar_fractions: np.ndarray | None = None   # (nb,), for the gray scheme's own bands
    # ice crystals (per kg of ice); None: all clouds liquid
    ice_ext: np.ndarray | None = None
    ice_ssa: np.ndarray | None = None
    ice_asym: np.ndarray | None = None
    ice_lw_abs: np.ndarray | None = None
    ice_r_eff_um: float = ICE_RADIUS_UM

    @classmethod
    def for_edges(cls, edges_cm, r_eff_um: float = 10.0, kappa_lw: float = KAPPA_LW,
                  t_star: float | None = None,
                  ice_r_eff_um: float | None = ICE_RADIUS_UM) -> "CloudOptics":
        """Cloud optics for the bands with wavenumber edges ``edges_cm`` (ascending)."""
        lo, hi = R_EFF_RANGE
        if not lo <= r_eff_um <= hi:
            raise ValueError(f"cloud drop radius must be within {lo}-{hi} um (Slingo's fit)")
        edges = np.asarray(edges_cm, float)
        lam = 1e4 / (0.5 * (edges[1:] + edges[:-1]))                  # band centres [um]
        nb = lam.size
        ext, ssa, asym, lw = (np.zeros(nb) for _ in range(4))
        r = r_eff_um
        for i, l in enumerate(lam):
            if l >= SLINGO_UM[-1]:                                    # thermal: gray absorber
                ext[i], ssa[i], asym[i], lw[i] = kappa_lw, 0.0, 0.0, kappa_lw
                continue
            j = int(np.clip(np.searchsorted(SLINGO_UM, l, side="right") - 1, 0, 3))
            ext[i] = (SLINGO_A[j] + SLINGO_B[j] / r) * 1e3            # m2 g-1 -> m2 kg-1
            ssa[i] = 1.0 - (SLINGO_C[j] + SLINGO_D[j] * r)
            asym[i] = SLINGO_E[j] + SLINGO_F[j] * r
            lw[i] = ext[i] * (1.0 - ssa[i])
        frac = None if t_star is None else band_flux_fraction(edges, t_star, nsub=800)
        ice = {}
        if ice_r_eff_um is not None:
            ri = float(ice_r_eff_um)
            ie, iw, ig, il = (np.zeros(nb) for _ in range(4))
            k_ice = (0.005 + 1.0 / ri) * 1e3                           # m2 kg-1
            for i, l in enumerate(lam):
                if l >= SLINGO_UM[-1]:
                    ie[i], iw[i], ig[i], il[i] = k_ice, 0.0, 0.0, k_ice
                    continue
                j = int(np.clip(np.searchsorted(SLINGO_UM, l, side="right") - 1, 0, 3))
                ie[i] = 3.0 / (2.0 * RHO_ICE * ri * 1e-6)
                iw[i] = 1.0 - min(max(SLINGO_C[j] + SLINGO_D[j] * ri, 0.0), 0.5)
                ig[i] = ICE_ASYM
                il[i] = ie[i] * (1.0 - iw[i])
            ice = dict(ice_ext=ie, ice_ssa=iw, ice_asym=ig, ice_lw_abs=il, ice_r_eff_um=ri)
        return cls(ext=ext, ssa=np.clip(ssa, 0.0, 1.0), asym=asym, lw_abs=lw,
                   r_eff_um=float(r_eff_um), stellar_fractions=frac, **ice)

    @classmethod
    def gray(cls, t_star: float = 5772.0, r_eff_um: float = 10.0,
             kappa_lw: float = KAPPA_LW,
             ice_r_eff_um: float | None = ICE_RADIUS_UM) -> "CloudOptics":
        """The five bands of GRAY_EDGES with the star's flux fractions, for the gray scheme
        (whose atmosphere is otherwise transparent to stellar light)."""
        o = cls.for_edges(GRAY_EDGES, r_eff_um, kappa_lw, t_star=t_star,
                          ice_r_eff_um=ice_r_eff_um)
        # normalised, so that a cloud-free column gets exactly the insolation
        return CloudOptics(ext=o.ext, ssa=o.ssa, asym=o.asym, lw_abs=o.lw_abs,
                           r_eff_um=o.r_eff_um,
                           stellar_fractions=o.stellar_fractions / o.stellar_fractions.sum(),
                           ice_ext=o.ice_ext, ice_ssa=o.ice_ssa, ice_asym=o.ice_asym,
                           ice_lw_abs=o.ice_lw_abs, ice_r_eff_um=o.ice_r_eff_um)

    def layer(self, path, ice=None):
        """Per-band optics of the cloudy part of layers with in-cloud condensate path
        ``path`` [kg m-2] and ice fraction ``ice`` (same shape; None: liquid): extinction
        optical depth, single-scattering albedo, asymmetry and longwave absorption optical
        depth, each path.shape + (nb,)."""
        import jax.numpy as jnp
        dt = path.dtype
        a = lambda x: jnp.asarray(x, dt)  # noqa: E731
        W = path[..., None]
        if ice is None or self.ice_ext is None:
            tau = W * a(self.ext)
            return tau, jnp.broadcast_to(a(self.ssa), tau.shape), \
                jnp.broadcast_to(a(self.asym), tau.shape), W * a(self.lw_abs)
        f = ice[..., None]
        tl, ti = (1.0 - f) * W * a(self.ext), f * W * a(self.ice_ext)
        tau = tl + ti
        sl, si = tl * a(self.ssa), ti * a(self.ice_ssa)
        scat = sl + si
        ssa = jnp.where(tau > 0, scat / jnp.maximum(tau, 1e-30), a(self.ssa))
        asym = jnp.where(scat > 0, (sl * a(self.asym) + si * a(self.ice_asym))
                         / jnp.maximum(scat, 1e-30), a(self.asym))
        lw = (1.0 - f) * W * a(self.lw_abs) + f * W * a(self.ice_lw_abs)
        return tau, ssa, asym, lw

    @property
    def nb(self) -> int:
        return self.ext.size
