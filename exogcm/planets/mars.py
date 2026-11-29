"""Mars-like test planet with a CO2 atmosphere that freezes out seasonally.

Constants follow PlaSim's p_mars.f90 where it has them (radius, gravity, day, year,
eccentricity, obliquity, surface pressure). Radiation is gray (R0) and the surface is a
single slab, so this is a qualitative test of the freeze-out machinery, not a Mars model.
"""
from __future__ import annotations

import jax

from exogcm.config import Config
from exogcm.dycore.core import Dycore, DycoreSettings
from exogcm.params import Params
from exogcm.physics.condensation import Condensable
from exogcm.physics.gray_radiation import GrayRadiation
from exogcm.physics.orbit import Orbit
from exogcm.physics.planet_physics import PlanetPhysics
from exogcm.species import Mixture

SOL_SIDEREAL = 88642.663          # p_mars.f90
YEAR = 59355072.0                 # p_mars.f90 sidereal_year [s] (687 Earth days)
MIXTURE = Mixture({"CO2": 0.95, "N2": 0.03, "Ar": 0.02})


def mars_params(surface_pressure: float = 610.0) -> Params:
    return Params.from_mixture(MIXTURE, radius=3396200.0, gravity=3.728,
                               sidereal_day=SOL_SIDEREAL, surface_pressure=surface_pressure)


def mars_physics() -> PlanetPhysics:
    return PlanetPhysics(
        orbit=Orbit(flux=586.0, year=YEAR, eccentricity=0.0934, obliquity=25.19,
                    ls_perihelion=251.0, ls0=0.0),
        radiation=GrayRadiation(tau_surface=0.2, pressure_exponent=2.0,
                                tau_ps_ref=610.0, tau_ps_exponent=1.0),
        condensable=Condensable("CO2", mole_fraction=0.95, ice_albedo=0.6,
                                ice_albedo_depth=10.0),
        ground_albedo=0.25,
        surface_heat_capacity=1.0e5,
        drag_coefficient=3.0e-3,
    )


def mars_setup(config: Config = Config(nlat=32, nlev=10), steps_per_sol: int = 96,
               T_init: float = 200.0, key=None):
    """Return (dycore, physics, initial state) for the Mars-like test planet.

    96 steps per sol keeps the spectral advective Courant number u dt N / a below ~0.6
    for 100 m/s jets at T21 (48 steps per sol blew up after ~40 sols). The top two
    levels get PlaSim's default L10 Rayleigh friction (20 and 100 days).
    """
    params = mars_params()
    solar_day = 1.0 / (1.0 / SOL_SIDEREAL - 1.0 / YEAR)
    friction = None
    if config.nlev == 10:
        friction = (20 * 86400.0, 100 * 86400.0) + (0.0,) * 8
    settings = DycoreSettings(timestep=solar_day / steps_per_sol, variable_mass=True,
                              reference_temperature=T_init, rayleigh_friction=friction)
    dc = Dycore.build(config, params, settings)
    physics = mars_physics()
    key = jax.random.PRNGKey(0) if key is None else key
    state = dc.rest_state(key, noise_kelvin=0.5)
    # rest_state is isothermal at the reference temperature
    state = state.replace(surface=physics.initial_surface(dc, T_init))
    return dc, physics, state
