"""The heat that comes out of a rocky planet: radioactive decay, the heat left from its
formation, and tides. An estimate for ``surface.geothermal_flux``, not a thermal history.

**Radioactive heat.** The silicate part of the Earth produces about 20 TW today, isotope by
isotope (:data:`EARTH_HEAT_TW`). A planet of the same rock holds these isotopes in
proportion to the mass of its mantle; at another age each has decayed (or not yet) by its
half-life.

**Heat left over.** A planet also loses the heat of its formation, slowly. How much is not
modelled: it is the Urey ratio, the share of the radioactive heat in what comes out today
(the Earth: 20 of 47 TW, about 0.4; a planet that cools slowly under one rigid plate: more).

**Tides** on an eccentric orbit with the rotation locked (Peale and Cassen 1978):
P = 21/2 (k2 / Q) G M*^2 R^5 n e^2 / a^6, with k2 / Q about 0.003 for a cold rocky body
(Mars), 0.025 for the Earth with its oceans, 0.015 for Io.
"""
from __future__ import annotations

import math

G = 6.6743e-11
M_EARTH, R_EARTH, M_SUN, AU = 5.9722e24, 6.371e6, 1.98847e30, 1.495978707e11
EARTH_AGE_GYR = 4.55
EARTH_MANTLE_SHARE = 0.675            # of the mass (the rest is the iron core)
# today's radioactive heat of the silicate Earth [TW] and the half-lives [Gyr]
EARTH_HEAT_TW = {"U-238": (7.5, 4.468), "U-235": (0.3, 0.704), "Th-232": (8.2, 14.05),
                 "K-40": (3.9, 1.248)}
EARTH_FLUX, MARS_FLUX, IO_FLUX = 0.092, 0.02, 2.2      # W m-2, for comparison


def rocky_radius(mass_earths: float, core_share: float = 0.325) -> float:
    """Radius [Earth radii] of a rocky planet of this mass and iron core share: Zeng, Sasselov
    and Jacobsen 2016, R = (1.07 - 0.21 CMF) M^(1/3.7), fitted for 1 to 8 Earth masses (below
    that rock is squeezed less: Mars comes out 5 % too large)."""
    return (1.07 - 0.21 * float(core_share)) * float(mass_earths) ** (1.0 / 3.7)


def radiogenic_power(mass_kg: float, age_gyr: float, mantle_share: float = EARTH_MANTLE_SHARE) -> float:
    """Radioactive heat [W] of a planet of Earth-like rock."""
    scale = mass_kg / M_EARTH * mantle_share / EARTH_MANTLE_SHARE
    return 1e12 * scale * sum(tw * 2.0 ** (-(age_gyr - EARTH_AGE_GYR) / half)
                              for tw, half in EARTH_HEAT_TW.values())


def tidal_power(radius_m: float, star_mass_kg: float, distance_m: float, eccentricity: float,
                k2_over_q: float) -> float:
    """Tidal heating [W] of a synchronously rotating body on an eccentric orbit."""
    n = math.sqrt(G * star_mass_kg / distance_m ** 3)
    return 10.5 * k2_over_q * G * star_mass_kg ** 2 * radius_m ** 5 * n * eccentricity ** 2 \
        / distance_m ** 6


def heat_flow(radius_km: float, gravity: float, age_gyr: float = EARTH_AGE_GYR,
              urey: float = 0.42, mantle_share: float = EARTH_MANTLE_SHARE,
              star_mass: float = 1.0, distance_au: float | None = None,
              eccentricity: float = 0.0, k2_over_q: float = 0.003) -> dict:
    """The planet's heat flow [W m-2] and its parts. The mass comes from radius and gravity;
    ``star_mass`` in solar masses."""
    if not 0.05 <= urey <= 1.0:
        raise ValueError("the Urey ratio must be between 0.05 and 1")
    if not (radius_km > 0 and gravity > 0 and age_gyr > 0):
        raise ValueError("radius, gravity and age must be positive")
    R = 1000.0 * radius_km
    mass = gravity * R * R / G
    area = 4.0 * math.pi * R * R
    radio = radiogenic_power(mass, age_gyr, mantle_share)
    inside = radio / urey
    tidal = 0.0
    if distance_au and eccentricity > 0 and k2_over_q > 0:
        tidal = tidal_power(R, star_mass * M_SUN, distance_au * AU, eccentricity, k2_over_q)
    total = (inside + tidal) / area
    return {"mass_kg": mass, "mass_earths": mass / M_EARTH,
            "density": mass / (4.0 / 3.0 * math.pi * R ** 3),
            "escape_speed": math.sqrt(2.0 * G * mass / R),
            "radiogenic_W": radio, "leftover_W": inside - radio, "tidal_W": tidal,
            "radiogenic_flux": radio / area, "interior_flux": inside / area,
            "tidal_flux": tidal / area, "flux": total,
            "earth_flux": EARTH_FLUX, "mars_flux": MARS_FLUX, "io_flux": IO_FLUX}
