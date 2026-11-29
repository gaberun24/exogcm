"""Generated terrain (planets/terrain.py) and the planet's heat flow (planets/interior.py)."""
import json

import numpy as np
import pytest

from exogcm.planets import interior, terrain

SMALL = {"width": 256, "erosion": 0.0}


def test_same_seed_same_map_and_another_seed_another():
    a, ia = terrain.generate({**SMALL, "seed": 3})
    b, _ = terrain.generate({**SMALL, "seed": 3})
    c, _ = terrain.generate({**SMALL, "seed": 4})
    assert a.shape == (128, 256) and a.dtype == np.float32
    assert np.array_equal(a, b) and not np.allclose(a, c)
    w = np.cos(np.radians(90 - (np.arange(128) + 0.5) * 180 / 128))[:, None]
    assert abs(float((a * w).sum() / (w.sum() * 256))) < 1.0           # heights about their mean [m]
    json.dumps({k: v for k, v in ia.items() if k != "_fields"})        # plain numbers for the GUI


def test_heights_go_as_one_over_gravity():
    """The same plates on a planet of half the gravity: mountain belts twice as high."""
    one, i1 = terrain.generate({**SMALL, "roughness": 0.0, "volcanoes": 0, "gravity": 9.80665})
    half, i2 = terrain.generate({**SMALL, "roughness": 0.0, "volcanoes": 0, "gravity": 4.903325})
    assert i2["highest_belt_km"] == pytest.approx(2 * i1["highest_belt_km"], rel=1e-5)
    assert np.allclose(half, 2 * one, rtol=1e-4, atol=0.5)
    lim = terrain.limits(3.72)                                          # Mars: its own measured sizes
    assert lim["shield_km"] == pytest.approx(21.9, rel=0.01) and lim["lowland_km"] == pytest.approx(5.5, rel=0.01)


def test_earth_like_numbers_and_the_sea_that_floods_the_ocean_crust():
    z, info = terrain.generate({"width": 512, "erosion": 0.5})
    h = info["height_km"]
    sea = info["suggested_sea_level_m"] / 1000
    assert 5.0 < h["max"] - sea < 10.5                                  # Everest: 8.8 km above the sea
    assert -9.0 < h["min"] - sea < -3.5
    assert 0.5 < info["low_share"] < 0.8
    w = np.cos(np.radians(90 - (np.arange(256) + 0.5) * 180 / 256))[:, None] * np.ones((1, 512))
    assert float(w[z < 1000 * sea].sum() / w.sum()) == pytest.approx(info["low_share"], abs=0.01)
    assert info["erosion"]["deepest_valley_km"] > 0.3 and len(info["plates"]) == 14


def test_one_rigid_plate_has_no_belts_and_keeps_its_volcanoes_to_the_limit():
    z, info = terrain.generate({**SMALL, "width": 512, "tectonics": "one_plate", "radius_km": 3390.0,
                                "gravity": 3.72, "craters": 1.0, "volcanoes": 3, "volcano_height": 1.0,
                                "roughness": 0.0, "ocean_share": 0.35})
    assert info["highest_belt_km"] == 0.0 and info["plates"] == []
    assert info["craters"]["count"] > 50 and info["craters"]["smallest_km"] >= 2.5 * info["pixel_km"] - 1e-6
    top = info["height_km"]["max"]
    assert 12.0 < top < 21.9 + 4.0            # shield + bulge within the limit (plus the lowlands' share of the mean)


def test_parameters_are_checked():
    with pytest.raises(ValueError):
        terrain.check({"plates": 1})
    with pytest.raises(ValueError):
        terrain.check({"tectonics": "sideways"})
    with pytest.raises(ValueError):
        terrain.check({"colour": 3})
    assert terrain.check({"width": 1023})["width"] == 1020


def test_heat_flow_of_the_earth_of_an_old_planet_and_of_io():
    e = interior.heat_flow(6371.0, 9.80665)
    assert e["mass_earths"] == pytest.approx(1.0, rel=0.01)
    assert e["radiogenic_W"] == pytest.approx(19.9e12, rel=0.01)
    assert e["flux"] == pytest.approx(0.092, rel=0.05)                  # 47 TW over the sphere
    old = interior.heat_flow(6371.0, 9.80665, age_gyr=9.0)
    young = interior.heat_flow(6371.0, 9.80665, age_gyr=1.0)
    assert old["flux"] < 0.75 * e["flux"] and young["flux"] > 1.8 * e["flux"]
    # Io: about 1e14 W of tides (2 W m-2) with k2/Q = 0.015
    p = interior.tidal_power(1.8216e6, 1.898e27, 4.217e8, 0.0041, 0.015)
    assert 0.6e14 < p < 1.6e14
    locked = interior.heat_flow(6371.0, 9.80665, star_mass=0.6, distance_au=0.05, eccentricity=0.05)
    assert locked["tidal_flux"] > locked["interior_flux"]
    assert interior.rocky_radius(1.0) == pytest.approx(1.0, abs=0.01)
    assert interior.rocky_radius(0.599) == pytest.approx(0.86, abs=0.02)   # (0.6 Earth masses)
