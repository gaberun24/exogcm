"""Dry spectral dynamical core: a port of PlaSim's adiabatic step.

Fortran counterparts (plasim.f90 unless noted):

* :func:`adiabatic_tendencies` - gridpointa + calcgp + mktend (legmod.f90)
* :func:`semi_implicit_leapfrog` - spectrala (Hoskins & Simmons 1975 scheme, ECMWF vertical)
* :func:`diabatic_to_spectral` - the end of gridpointd
* :func:`dissipation_and_filter` - spectrald (implicit diffusion, Rayleigh friction,
  second half of the Robert-Asselin filter)

Deliberate differences from PlaSim, all small and documented:

* the non-dimensional time unit is exactly 1/Omega; PlaSim converts damping times
  with the 24-hour day instead of the sidereal day (initpm, ~0.3 % for Earth);
* the planetary vorticity coefficient is exact (PlaSim's EZ has 8 digits, see tests);
* frictional heating (PlaSim mkdheat, ndheat = 1) is not yet included;
* water vapour (``SpectralFields.humidity``, M5): with ``humidity_transport="spectral"``
  (PlaSim nqspec = 1) it is advected like temperature (flux form plus vertical advection,
  implicit diffusion, Robert filter); with ``"grid"`` the field holds grid-point values
  and is carried by the conservative, positive scheme of tracer.py (in the spirit of
  PlaSim's nqspec = 0), still on the leapfrog time levels. The virtual temperature effect
  on the dynamics is not yet included (a few-percent effect for Earth-like humidity).

Atmospheric mass (docs/developer-notes.md):

* ``variable_mass=False`` (default, PlaSim behaviour): the global mean of ln(ps) is held
  fixed ("conserve p", spectrala/spectrald set sp(1) = 0).
* ``variable_mass=True``: physics may return a surface-pressure tendency ``dps`` (mass
  exchange with the surface or with condensates). The target global-mean surface
  pressure ``mean_ps`` is advanced with the globally integrated source, and after every
  step a mass fixer shifts the (0,0) coefficient of ln(ps) so that the global mean of
  ps equals that target. The spectral ln(ps) equation alone does not conserve mass
  exactly, so the fixer is what makes the mass budget close.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from exogcm.config import Config
from exogcm.dycore.tracer import TracerGeometry, transport
from exogcm.dycore.vertical import (SemiImplicitMatrices, VerticalGrid,
                                       reference_temperature_profile)
from exogcm.grid.spectral import SpectralTransform
from exogcm.params import Params
from exogcm.state import SpectralFields, State


# --------------------------------------------------------------------- settings

@dataclass(frozen=True)
class DycoreSettings:
    """Numerical settings of the dynamical core (PlaSim namelist defaults for T21/L10)."""

    timestep: float = 2700.0                    # [s] (PlaSim mpstep = 45 min)
    robert_filter: float = 0.1                  # pnu
    sigma_levels: str = "plasim"                # neqsig = 0
    reference_temperature: float = 250.0        # isothermal t0 [K]
    # implicit hyperdiffusion: rate = (1/tdiss) * ((n - n0)/(T - n0))**order for n >= n0
    diffusion_n0: int = 15                      # nhdiff
    diffusion_order: int = 2                    # ndel (2 -> del^4 like PlaSim T21)
    tdiss_divergence: float = 0.2 * 86400.0     # tdissd [s]
    tdiss_vorticity: float = 1.1 * 86400.0      # tdissz [s]
    tdiss_temperature: float = 5.6 * 86400.0    # tdisst [s]
    # Rayleigh friction time per level [s], None = off (PlaSim tfrc; 0 = off)
    rayleigh_friction: tuple[float, ...] | None = None
    startup_halvings: int = 3                   # nkits
    variable_mass: bool = False                 # see module docstring
    humidity_transport: str = "spectral"        # "spectral" (nqspec=1) or "grid" (tracer.py)
    # physics filter (ExoPlaSim): damp the shortest spectral waves of the physics
    # tendencies ("gp": grid -> spectral) and/or of the fields the physics sees ("sp")
    physics_filter: str = "none"                # "none", "exp", "lh", "cesaro"
    physics_filter_at: str = "gp+sp"            # "gp", "sp" or "gp+sp"
    filter_kappa: float = 8.0                   # exp: f = exp(-kappa (n/N)^power)
    filter_power: int = 8
    filter_lh_n0: float | None = None           # lh: f = exp(-(n(n+1)/(n0(n0+1)))^2);
                                                # None: n0 such that f(N) = 0.1


# -------------------------------------------------------------------- constants

@dataclass(frozen=True, eq=False)
class Dycore:
    """All precomputed tables for one (Config, Params, DycoreSettings) combination."""

    config: Config
    params: Params
    settings: DycoreSettings
    tr: SpectralTransform
    vgrid: VerticalGrid
    # scalings
    omega: float
    cv: float                 # a * Omega          [m/s]
    ct: float                 # cv^2 / R           [K]
    delt: float               # timestep * Omega   (non-dimensional)
    # vertical (jnp, level-first)
    dsigma: jax.Array
    sigmah: jax.Array
    rdsig: jax.Array
    t0: jax.Array             # non-dimensional reference temperature
    g: jax.Array
    c: jax.Array
    tau: jax.Array
    tkp: jax.Array
    t01s2: jax.Array
    # spectral
    surface_geopotential: jax.Array   # so: phi_s / cv^2, (ncoef,)
    rest_log_ps: jax.Array            # ln(ps/psurf) of the resting state over the orography
    nn1: jax.Array                    # n (n + 1), (ncoef,)
    diff_d: jax.Array                 # non-dim diffusion rates (nlev, ncoef)
    diff_z: jax.Array
    diff_t: jax.Array
    friction: jax.Array               # non-dim Rayleigh rate per level, (nlev,)
    plavor: float                     # coefficient of 2 mu at (0, 1)
    rcsq: jax.Array                   # 1 / cos^2(lat), (nlat, 1)
    tracer_geo: TracerGeometry        # grid-point humidity transport
    filter_gp: jax.Array              # physics filter factors per coefficient, (ncoef,)
    filter_sp: jax.Array

    @property
    def grid_humidity(self) -> bool:
        return self.settings.humidity_transport == "grid"

    @classmethod
    def build(cls, config: Config, params: Params,
              settings: DycoreSettings = DycoreSettings(),
              orography: np.ndarray | None = None) -> "Dycore":
        tr = SpectralTransform.build(config)
        vgrid = VerticalGrid.build(config.nlev, settings.sigma_levels)
        omega = params.omega
        cv = params.radius * omega
        ct = cv * cv / params.gas_constant
        t0 = reference_temperature_profile(vgrid, "isothermal",
                                           settings.reference_temperature) / ct
        si = SemiImplicitMatrices.build(vgrid, t0, params.kappa)

        rdt, cdt = config.real_dtype, config.complex_dtype
        a = lambda x: jnp.asarray(x, dtype=rdt)

        n = np.asarray(tr.n)
        T = config.truncation
        n0 = settings.diffusion_n0
        shape = np.where(n >= n0, ((n - n0) / max(T - n0, 1)) ** settings.diffusion_order, 0.0)
        rate = lambda tdiss: (1.0 / (tdiss * omega)) if tdiss and tdiss > 0 else 0.0
        diff = lambda tdiss: a(np.tile(rate(tdiss) * shape, (config.nlev, 1)))

        fr = settings.rayleigh_friction or (0.0,) * config.nlev
        friction = a([rate(t) for t in fr])

        so = np.zeros(config.ncoef, dtype=np.complex128)
        rest_lnps = np.zeros(config.ncoef, dtype=np.complex128)
        if orography is not None:   # surface geopotential on the grid [m2 s-2]
            so = np.asarray(tr.grid_to_spec(jnp.asarray(orography, dtype=rdt))) / cv**2
            # hydrostatic rest over the mountains, isothermal at the reference temperature:
            # ln ps = -phi_s / (R T0) + c, c such that the global-mean ps is psurf. Built in
            # spectral space, so t0 ln ps + so has no n > 0 part and the rest is exact.
            T0 = float(settings.reference_temperature)
            phis = np.asarray(tr.spec_to_grid(jnp.asarray(so * cv**2, dtype=cdt)))
            lnps = -phis / (params.gas_constant * T0)
            w = np.asarray(tr.weights)[:, None]
            c = -np.log((np.exp(lnps) * w).sum() / (w.sum() * config.nlon))
            rest_lnps = -so * cv**2 / (params.gas_constant * T0)
            rest_lnps[0] += c * np.sqrt(2.0)                 # constant c -> coefficient c sqrt 2

        if settings.humidity_transport not in ("spectral", "grid"):
            raise ValueError(f"unknown humidity transport {settings.humidity_transport!r}")
        mu = np.asarray(tr.mu)
        geo = TracerGeometry.build(mu, np.asarray(tr.weights), config.nlon, params.radius,
                                   vgrid.dsigma)
        f = physics_filter_factors(n, T, settings)
        at = settings.physics_filter_at
        if at not in ("gp", "sp", "gp+sp"):
            raise ValueError(f"unknown physics filter place {at!r}")
        ones = np.ones_like(f)
        return cls(config=config, params=params, settings=settings, tr=tr, vgrid=vgrid,
                   omega=omega, cv=cv, ct=ct, delt=settings.timestep * omega,
                   dsigma=a(vgrid.dsigma), sigmah=a(vgrid.sigmah), rdsig=a(vgrid.rdsig),
                   t0=a(t0), g=a(si.g), c=a(si.c), tau=a(si.tau), tkp=a(si.tkp),
                   t01s2=a(si.t01s2),
                   surface_geopotential=jnp.asarray(so, dtype=cdt),
                   rest_log_ps=jnp.asarray(rest_lnps, dtype=cdt),
                   nn1=a(n * (n + 1.0)),
                   diff_d=diff(settings.tdiss_divergence),
                   diff_z=diff(settings.tdiss_vorticity),
                   diff_t=diff(settings.tdiss_temperature),
                   friction=friction, plavor=2.0 / np.sqrt(1.5),
                   rcsq=a(1.0 / (1.0 - mu * mu))[:, None], tracer_geo=geo,
                   filter_gp=a(f if "gp" in at else ones),
                   filter_sp=a(f if "sp" in at else ones))

    # ------------------------------------------------------------ helpers

    def _spec_cos2(self, grid: jax.Array) -> jax.Array:
        """sum_l w_l P / cos^2 * Fourier(grid): used for the kinetic-energy term (PlaSim qq)."""
        fc = self.tr._fourier(grid)[..., self.tr.m]
        return jnp.einsum("...lk,lk->...k", fc, self.tr._wP_cos2)

    def _div(self, a: jax.Array, b: jax.Array) -> jax.Array:
        """Spectral divergence of the vector (a, b) given as U-like, V-like grid fields."""
        return self.tr.uv_to_vortdiv(a, b)[1]

    def _vort(self, a: jax.Array, b: jax.Array) -> jax.Array:
        return self.tr.uv_to_vortdiv(a, b)[0]

    def relative_vorticity(self, vort_abs: jax.Array) -> jax.Array:
        return vort_abs.at[..., 1].add(-self.plavor)

    @property
    def physics_interval(self) -> float:
        """Seconds over which a physics tendency acts in one leapfrog step (2 dt)."""
        return 2.0 * self.settings.timestep

    def global_mean(self, grid: jax.Array) -> jax.Array:
        """Area-weighted global mean of a grid field (..., nlat, nlon)."""
        w = self.tr.weights / jnp.sum(self.tr.weights)
        return jnp.einsum("...lj,l->...", grid, w) / self.config.nlon

    def mean_ps(self, log_ps: jax.Array) -> jax.Array:
        return self.global_mean(self.params.surface_pressure * jnp.exp(self.tr.spec_to_grid(log_ps)))

    # ----------------------------------------------------- initial state

    def rest_state(self, key: jax.Array | None = None, noise_kelvin: float = 0.0) -> State:
        """Isothermal atmosphere at rest (T = t0) with optional temperature noise; ps = psurf,
        or over orography in hydrostatic balance with the global mean psurf."""
        f = SpectralFields.zeros(self.config, mean_ps=self.params.surface_pressure)
        f = f.replace(log_ps=self.rest_log_ps.astype(f.log_ps.dtype))
        vort = f.vorticity.at[:, 1].set(self.plavor)
        temp = f.temperature
        if key is not None and noise_kelvin > 0:
            grid = noise_kelvin * jax.random.normal(
                key, (self.config.nlev, self.config.nlat, self.config.nlon))
            temp = self.tr.grid_to_spec(grid.astype(self.config.real_dtype)) / self.ct
            temp = temp.at[:, 0].set(0.0).astype(self.config.complex_dtype)
        f = f.replace(vorticity=vort, temperature=temp)
        return State(current=f, previous=f, step=jnp.zeros((), dtype=jnp.int32))


def physics_filter_factors(n, truncation: int, settings: DycoreSettings) -> np.ndarray:
    """ExoPlaSim physics filter f(n) for total wavenumbers n (legmod.f90)."""
    n = np.asarray(n, dtype=float)
    N = float(truncation)
    kind = settings.physics_filter
    if kind == "none":
        return np.ones_like(n)
    if kind == "cesaro":
        return 1.0 - n / (N + 1.0)
    if kind == "exp":
        return np.exp(-settings.filter_kappa * (n / N) ** settings.filter_power)
    if kind == "lh":
        n0 = settings.filter_lh_n0
        if n0 is None:          # f(N) = 0.1: n0 (n0 + 1) = N (N + 1) / sqrt(ln 10)
            n0 = 0.5 * (np.sqrt(1.0 + 4.0 * N * (N + 1.0) / np.sqrt(np.log(10.0))) - 1.0)
        return np.exp(-(n * (n + 1.0) / (n0 * (n0 + 1.0))) ** 2)
    raise ValueError(f"unknown physics filter {kind!r}")


def filter_for_physics(dc: "Dycore", f: SpectralFields) -> SpectralFields:
    """The spectral fields as the physics sees them (ExoPlaSim "sp" filter); the planetary
    vorticity is left alone."""
    k = dc.filter_sp
    vort = dc.relative_vorticity(f.vorticity) * k
    return f.replace(vorticity=vort.at[..., 1].add(dc.plavor), divergence=f.divergence * k,
                     temperature=f.temperature * k, log_ps=f.log_ps * k,
                     humidity=f.humidity if f.humidity is None or dc.grid_humidity
                     else f.humidity * k)


# ------------------------------------------------------------ grid diagnostics

class GridFields(NamedTuple):
    """Dimensional grid-point fields at one time level (PlaSim gridpointd 'dimensionalize')."""
    u: jax.Array      # [m/s]  (nlev, nlat, nlon)
    v: jax.Array      # [m/s]
    T: jax.Array      # [K]
    ps: jax.Array     # [Pa]   (nlat, nlon)
    q: jax.Array | None = None   # specific humidity [kg/kg] (nlev, nlat, nlon) or None
    # adiabatic (dynamical) humidity tendency [1/s] of the step, for moist convection (Kuo)
    dq_adv: jax.Array | None = None


def to_grid(dc: Dycore, f: SpectralFields) -> GridFields:
    U, V = dc.tr.vortdiv_to_uv(dc.relative_vorticity(f.vorticity), f.divergence)
    sec = jnp.sqrt(dc.rcsq)
    T = dc.ct * (dc.tr.spec_to_grid(f.temperature) + dc.t0[:, None, None])
    ps = dc.params.surface_pressure * jnp.exp(dc.tr.spec_to_grid(f.log_ps))
    q = None if f.humidity is None else (
        f.humidity if dc.grid_humidity else dc.tr.spec_to_grid(f.humidity))
    return GridFields(u=dc.cv * U * sec, v=dc.cv * V * sec, T=T, ps=ps, q=q)


# ------------------------------------------------------- adiabatic tendencies

class Tendencies(NamedTuple):
    divergence: jax.Array    # script D (non-linear part)      sdt
    temperature: jax.Array   # script T                         stt
    vorticity: jax.Array     #                                  szt
    log_ps: jax.Array        # -(script P): minus ln(ps) tendency, without divergence  spt
    humidity: jax.Array | None = None   # specific humidity tendency                sqt


def adiabatic_tendencies(dc: Dycore, f: SpectralFields) -> Tendencies:
    """Non-linear adiabatic tendencies at time t (PlaSim gridpointa, calcgp, mktend). Dry."""
    tr = dc.tr
    # spectral -> grid (invlega + fc2gp)
    U, V = tr.vortdiv_to_uv(dc.relative_vorticity(f.vorticity), f.divergence)
    D = tr.spec_to_grid(f.divergence)
    Z = tr.spec_to_grid(f.vorticity)                 # absolute vorticity
    T = tr.spec_to_grid(f.temperature)               # T' = T - t0
    gpj = tr.spec_to_grid_dmu(f.log_ps)              # (1 - mu^2) d lnps / d mu
    gpm = tr.spec_to_grid_dlon(f.log_ps)             # d lnps / d lambda

    ds = dc.dsigma[:, None, None]
    sh = dc.sigmah[:, None, None]
    rdsig = dc.rdsig[:, None, None]
    tkp = dc.tkp[:, None, None]
    kappa = dc.params.kappa
    tv = T                                           # dry: virtual = actual (ztv1 = ztv2 = gt)

    # calcgp
    vgp = dc.rcsq * (U * gpm + V * gpj)              # V . grad(ln ps)      zvgpg
    cum_d = jnp.cumsum(ds * D, axis=0)
    cum_v = jnp.cumsum(ds * vgp, axis=0)
    tot = cum_d[-1] + cum_v[-1]
    gvp = cum_v[-1]                                  # vertical integral of V.grad lnps
    sdot = sh[:-1] * tot - (cum_d[:-1] + cum_v[:-1])  # sigma-dot * ps-ish on half levels (N-1)
    pad = lambda x: jnp.concatenate([jnp.zeros_like(x[:1]), x, jnp.zeros_like(x[:1])], axis=0)
    gtd = pad(sdot * (T[1:] - T[:-1]))               # index k+1 <-> half level k
    gud = pad(sdot * (U[1:] - U[:-1]))
    gvd = pad(sdot * (V[1:] - V[:-1]))
    below = lambda x: x[1:]                          # half level below full level j
    above = lambda x: x[:-1]                         # half level above full level j

    ztpta = jnp.einsum("kj,k...->j...", dc.c, vgp)
    ztptb = jnp.einsum("kj,k...->j...", dc.c, vgp + D)
    zsumd = jnp.cumsum(vgp * ds, axis=0)
    t01 = dc.t01s2[:, None, None]
    t01m = jnp.concatenate([jnp.zeros_like(t01[:1]), t01[:-1]], axis=0)   # t01s2[j-1]
    shm = jnp.concatenate([jnp.zeros_like(sh[:1]), sh[:-1]], axis=0)      # sigmah[j-1]

    tn = (T * D + kappa * tv * (vgp - ztptb) + tkp * (vgp - ztpta)
          - rdsig * (below(gtd) + above(gtd)
                     + gvp * (t01 * sh + t01m * shm)
                     - zsumd * (t01m + t01)
                     + vgp * ds * t01m))
    guz = -U * Z - gpj * tv - rdsig * (below(gvd) + above(gvd))
    gvz = V * Z - gpm * tv - rdsig * (below(gud) + above(gud))

    ke = U * U + V * V                               # + non-linear geopotential (0 when dry)
    # mktend: fu = gvz, fv = guz
    sdt = dc._div(gvz, guz) + 0.5 * dc.nn1 * dc._spec_cos2(ke)
    szt = dc._vort(gvz, guz)
    stt = tr.grid_to_spec(tn) - dc._div(U * T, V * T)
    spt = tr.grid_to_spec(gvp)
    sqt = None
    if f.humidity is not None and not dc.grid_humidity:   # same advective form as T
        q = tr.spec_to_grid(f.humidity)
        gqd = pad(sdot * (q[1:] - q[:-1]))
        sqt = tr.grid_to_spec(q * D - rdsig * (below(gqd) + above(gqd))) - dc._div(U * q, V * q)
    return Tendencies(divergence=sdt, temperature=stt, vorticity=szt, log_ps=spt, humidity=sqt)


# -------------------------------------------------- semi-implicit leapfrog

def _transport_humidity(dc: Dycore, cur: SpectralFields, prev: SpectralFields, log_ps_new,
                        delt2) -> jax.Array:
    """Grid-point humidity at t + dt: q(t - dt) carried by the winds at t over 2 dt."""
    g = to_grid(dc, cur)
    ps = lambda lp: dc.params.surface_pressure * jnp.exp(dc.tr.spec_to_grid(lp))  # noqa: E731
    return transport(dc.tracer_geo, prev.humidity, ps(prev.log_ps), g.u, g.v,
                     delt2 / dc.omega, ps_target=ps(log_ps_new))


def _bm1(dc: Dycore, delt) -> jax.Array:
    """Inverse semi-implicit matrices per total wavenumber n, (T+1, nlev, nlev) (makebm)."""
    N = dc.config.nlev
    base = delt * delt * (jnp.outer(dc.dsigma, dc.t0) + dc.tau @ dc.g)   # A[i, j]
    nvals = jnp.arange(dc.config.truncation + 1, dtype=dc.config.real_dtype)
    inv_nn1 = jnp.where(nvals > 0, 1.0 / jnp.maximum(nvals * (nvals + 1.0), 1.0), 0.0)
    A = base[None] + inv_nn1[:, None, None] * jnp.eye(N, dtype=base.dtype)[None]
    A = jnp.where((nvals > 0)[:, None, None], A, jnp.eye(N, dtype=base.dtype)[None])
    return jnp.linalg.inv(A)


def semi_implicit_leapfrog(dc: Dycore, state: State, tend: Tendencies, delt, filter_on):
    """PlaSim spectrala: returns (new current at t+dt, new previous after filter part 1)."""
    cur, prev = state.current, state.previous
    n = dc.tr.n
    nn1 = dc.nn1
    inv_nn1 = jnp.where(n > 0, 1.0 / jnp.where(n > 0, nn1, 1.0), 0.0)

    zgt = jnp.einsum("kj,kc->jc", dc.g, tend.temperature)        # g^T stt
    zgm = jnp.einsum("kj,kc->jc", dc.g, prev.temperature)        # g^T atm
    t0 = dc.t0[:, None]
    zt = zgt - t0 * tend.log_ps[None, :]
    zm = zgm + t0 * prev.log_ps[None, :]
    za = tend.divergence * inv_nn1 + dc.surface_geopotential[None, :]
    zb = prev.divergence * inv_nn1
    zz = zb + delt * (zm + za + delt * zt)                       # (nlev, ncoef)
    bm1 = _bm1(dc, delt)[n]                                      # (ncoef, nlev, nlev)
    dbar = jnp.einsum("ic,cij->jc", zz, bm1)                     # sum_i zz_i bm1[i, j]
    dbar = jnp.where(n[None, :] > 0, dbar, 0.0)

    spt = tend.log_ps + jnp.einsum("k,kc->c", dc.dsigma, dbar)
    stt = tend.temperature - jnp.einsum("kj,kc->jc", dc.tau, dbar)

    delt2 = 2.0 * delt
    log_ps = prev.log_ps - delt2 * spt
    if not dc.settings.variable_mass:
        log_ps = log_ps.at[0].set(dc.rest_log_ps[0])             # conserve mean ln(ps)
    new = SpectralFields(
        vorticity=prev.vorticity + delt2 * tend.vorticity,
        divergence=2.0 * dbar - prev.divergence,
        temperature=prev.temperature + delt2 * stt,
        log_ps=log_ps,
        mean_ps=prev.mean_ps,                                    # leapfrog: from t - dt
        humidity=None if prev.humidity is None else (
            _transport_humidity(dc, cur, prev, log_ps, delt2) if dc.grid_humidity
            else prev.humidity + delt2 * tend.humidity),
    )
    pnu = dc.settings.robert_filter
    filt = cur.map(lambda c, p: (1.0 - 2.0 * pnu) * c + pnu * p, prev)
    new_prev = jax.tree_util.tree_map(lambda a, b: jnp.where(filter_on, a, b), filt, prev)
    return new, new_prev


# --------------------------------------------------------- diabatic forcing

class GridTendencies(NamedTuple):
    """Dimensional physics tendencies on the grid [unit/s].

    ``dps`` [Pa/s] is the surface-pressure change from mass exchange (only used with
    ``variable_mass=True``); None means no exchange.
    """
    du: jax.Array
    dv: jax.Array
    dT: jax.Array
    dps: jax.Array | None = None
    dq: jax.Array | None = None   # specific humidity tendency [1/s]


def combine(*physics):
    """Sum the tendencies of several physics callables (applied to the same state)."""
    def combined(dc: Dycore, g: GridFields) -> GridTendencies:
        outs = [p(dc, g) for p in physics]
        dps = [o.dps for o in outs if o.dps is not None]
        return GridTendencies(du=sum(o.du for o in outs), dv=sum(o.dv for o in outs),
                              dT=sum(o.dT for o in outs), dps=sum(dps) if dps else None)
    return combined


class SpectralPhysics(NamedTuple):
    divergence: jax.Array
    vorticity: jax.Array
    temperature: jax.Array
    log_ps: jax.Array | None      # non-dimensional ln(ps) tendency
    mean_ps: jax.Array | None     # global-mean ps tendency [Pa per non-dim time]
    humidity: jax.Array | None = None


def diabatic_to_spectral(dc: Dycore, gt: GridTendencies, g: GridFields) -> SpectralPhysics:
    """Grid tendencies -> non-dimensional spectral tendencies (end of PlaSim gridpointd)."""
    w = dc.omega
    cos = 1.0 / jnp.sqrt(dc.rcsq)
    U = gt.du * cos / (dc.cv * w)
    V = gt.dv * cos / (dc.cv * w)
    vort, div = dc.tr.uv_to_vortdiv(U, V)
    stt = dc.tr.grid_to_spec(gt.dT / (dc.ct * w))
    spt = mps = None
    if gt.dps is not None and dc.settings.variable_mass:
        spt = dc.tr.grid_to_spec(gt.dps / g.ps / w)
        mps = dc.global_mean(gt.dps) / w
    sqt = None if gt.dq is None else (
        gt.dq / w if dc.grid_humidity else dc.tr.grid_to_spec(gt.dq / w) * dc.filter_gp)
    k = dc.filter_gp                                 # ExoPlaSim "gp" physics filter
    return SpectralPhysics(div * k, vort * k, stt * k, None if spt is None else spt * k, mps,
                           sqt)


def mass_fixer(dc: Dycore, log_ps: jax.Array, target: jax.Array) -> jax.Array:
    """Shift the (0,0) coefficient of ln(ps) so that the global mean ps equals target.

    Adding a constant c to ln(ps) multiplies ps everywhere by exp(c); the coefficient
    of a constant field c is c * sqrt(2) in this normalisation.
    """
    c = jnp.log(target / dc.mean_ps(log_ps))
    return log_ps.at[0].add(c * jnp.sqrt(2.0))


def dissipation_and_filter(dc: Dycore, new: SpectralFields, new_prev: SpectralFields,
                           phys: SpectralPhysics | None, delt, filter_on):
    """PlaSim spectrald: physics, implicit diffusion and friction, Robert filter part 2."""
    delt2 = 2.0 * delt
    sdp, szp, stp = new.divergence, new.vorticity, new.temperature
    log_ps, mean_ps = new.log_ps, new.mean_ps
    sqp = new.humidity
    if phys is not None and sqp is not None and phys.humidity is not None:
        sqp = sqp + delt2 * phys.humidity
    if phys is not None:
        sdp = sdp + delt2 * phys.divergence
        szp = szp + delt2 * phys.vorticity
        stp = stp + delt2 * phys.temperature
        if phys.log_ps is not None:
            log_ps = log_ps + delt2 * phys.log_ps
            mean_ps = mean_ps + delt2 * phys.mean_ps

    fr = dc.friction[:, None]
    imp = lambda rate: rate / (1.0 + delt2 * rate)
    stt = -imp(dc.diff_t) * stp
    sdt = -imp(fr) * sdp - imp(dc.diff_d) * sdp
    szt = -imp(fr) * szp - imp(dc.diff_z) * szp
    # no friction or diffusion on the planetary vorticity
    szt = szt.at[:, 1].add(dc.plavor * (imp(dc.friction) + imp(dc.diff_z[:, 1])))

    sdp, szp, stp = sdp + delt2 * sdt, szp + delt2 * szt, stp + delt2 * stt
    if sqp is not None and not dc.grid_humidity:     # same implicit diffusion as T
        sqp = sqp - delt2 * imp(dc.diff_t) * sqp
    if dc.settings.variable_mass:
        log_ps = mass_fixer(dc, log_ps, mean_ps)
    else:
        log_ps = log_ps.at[0].set(dc.rest_log_ps[0])
    new = SpectralFields(vorticity=szp, divergence=sdp, temperature=stp,
                         log_ps=log_ps, mean_ps=mean_ps, humidity=sqp)
    pnu = dc.settings.robert_filter
    filt = new_prev.map(lambda m, p: m + pnu * p, new)
    new_prev = jax.tree_util.tree_map(lambda a, b: jnp.where(filter_on, a, b), filt, new_prev)
    return new, new_prev


# ------------------------------------------------------------- full step

Physics = Callable[[Dycore, GridFields], GridTendencies]
# A stateful physics package has ``stateful = True`` and is called as
# physics(dc, grid, surface_state, time_seconds) -> (GridTendencies, new_surface_state).


def step(dc: Dycore, state: State, physics=None, delt=None, filter_on=True,
         update_surface=True) -> State:
    """One time step: adiabatic semi-implicit leapfrog, then physics and dissipation.

    Physics is evaluated on the provisional state at t + dt, as in PlaSim (gridpointd
    runs after spectrala).
    """
    delt = dc.delt if delt is None else delt
    tend = adiabatic_tendencies(dc, state.current)
    new, new_prev = semi_implicit_leapfrog(dc, state, tend, delt, filter_on)
    phys = None
    surface = state.surface
    if physics is not None:
        g = to_grid(dc, filter_for_physics(dc, new) if dc.settings.physics_filter != "none"
                    else new)
        if dc.grid_humidity and new.humidity is not None:      # transport over 2 dt
            g = g._replace(dq_adv=(new.humidity - state.previous.humidity) * dc.omega
                           / (2.0 * delt))
        elif tend.humidity is not None:          # PlaSim mkdqtgp: needed by the Kuo scheme
            g = g._replace(dq_adv=dc.tr.spec_to_grid(tend.humidity) * dc.omega)
        if getattr(physics, "stateful", False):
            t = (state.step + 1).astype(dc.config.real_dtype) * dc.settings.timestep
            gt, new_surface = physics(dc, g, state.surface, t)
            if update_surface:
                surface = new_surface
        else:
            gt = physics(dc, g)
        phys = diabatic_to_spectral(dc, gt, g)
    new, new_prev = dissipation_and_filter(dc, new, new_prev, phys, delt, filter_on)
    return State(current=new, previous=new_prev, step=state.step + 1, surface=surface)


def startup(dc: Dycore, state: State, physics=None) -> State:
    """PlaSim's initial short steps (nkits): dt/2^k, without time filter, previous kept.

    Afterwards ``previous`` holds the initial state and ``current`` the state at t0 + dt.
    The surface state is not advanced during these sub-steps. The sub-steps run in a
    fori_loop with the step length traced, so the model step is compiled once, not k times.
    """
    k = dc.settings.startup_halvings
    if k > 0:
        def body(j, s):
            delt = jnp.ldexp(jnp.asarray(dc.delt, dc.config.real_dtype), j - k)   # exact
            new = step(dc, s, physics, delt=delt, filter_on=False, update_surface=False)
            return s.replace(current=new.current)
        state = jax.lax.fori_loop(0, k, body, state)
    return state.replace(step=state.step + 1)


def run(dc: Dycore, state: State, nsteps: int, physics=None) -> State:
    """Advance ``nsteps`` full steps with lax.scan (jit this function with static nsteps)."""
    def body(s, _):
        return step(dc, s, physics), None
    state, _ = jax.lax.scan(body, state, None, length=nsteps)
    return state
