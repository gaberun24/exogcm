"""Build a model from a plain JSON-compatible planet configuration (used by the GUI).

A configuration is a nested dict with the sections ``run``, ``planet``, ``orbit``,
``atmosphere``, ``surface`` (see :data:`DEFAULT_CONFIG`). Missing keys fall back to the
defaults. ``atmosphere.physics`` selects the physics package:

* ``"planet"``: PlanetPhysics (orbit, gray radiation, slab surface, convection,
  optional condensable gas, variable mass);
* ``"held_suarez"``: Held-Suarez dynamics test (ignores orbit/surface).

``atmosphere.radiation`` selects the radiation scheme of the planet physics:

* ``"gray"``: one longwave band with optical depth ``lw_optical_depth`` (R0);
* ``"band"``: correlated-k bands (R2) built from the gas composition and the data in
  ``data/cia`` (HITRAN CIA) and ``data/ktables`` (ExoMolOP k-tables), plus Rayleigh
  scattering; the stellar spectrum is a blackbody at ``orbit.star_temperature``.

``surface.map`` (optional) gives the planet topography, land and sea
(exogcm.planets.surface_map, :data:`DEFAULT_MAP`): ``source`` is ``"plasim:T21"`` (the
PlaSim Earth surface files for that resolution in data/maps/plasim/) or the name of an
imported elevation field in data/maps/ (``<name>.npz``); the sea level comes from
``sea_level_m``, ``ocean_fraction`` or ``water_layer_m`` (the first of the last two that is
set wins over sea_level_m). Without a map the surface is uniform (aquaplanet or uniform
ground) with ``surface.albedo``, ``heat_capacity`` and ``wetness``; with a map these are
the ocean's. The land has soil layers, snow and soil water (``map.land_model = "soil"``,
physics/land.py; ``map.land_albedo``, ``field_capacity_mm``, ``glacier_above_m``; with a
PlaSim map its own glaciers, field capacity and land albedo unless ``plasim_fields`` is
false) or, with ``"slab"``, one layer with ``land_heat_capacity`` and ``land_wetness``.
Shallow seas hold less heat: an ocean cell's heat capacity is at most that of its mean
depth of water (bathymetry). ``ocean.model = "two_layer"`` replaces the still slab by a
mixed layer (``mixed_layer_m``, its heat capacity then replaces surface.heat_capacity on the
sea) over a deep layer (``deep_layer_m``) with Ekman heat transport from the wind stress
and diffusion (physics/ocean.py; ``diffusivity`` null: 25000 m2/s x 50 m / total depth,
``ekman_damping`` 1e-5 s-1). ``surface.sea_ice`` (null: on with ``atmosphere.water``) lets
the ocean freeze (physics/sea_ice.py): the ocean cells of the map, or without a map the
whole surface; ``sea_ice_max_thickness_m`` (9, PlaSim) stops growth at the bottom.
``surface.geothermal_flux`` [W m-2] heats the ocean and the soil from below (Earth about
0.087; it sets the thickness of thick ice).

With ``atmosphere.water`` the clouds are radiatively active unless
``atmosphere.cloud_radiation`` is false; ``cloud_drop_radius_um`` is the droplet effective
radius of their optics (Slingo's fit, 4.2-16.6 um). ``lw_vapour_absorption`` [m2/kg] lets
water vapour add gray longwave optical depth in the gray scheme.
"""
from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

import jax

from exogcm import paths
from exogcm.config import Config
from exogcm.dycore.core import Dycore, DycoreSettings
from exogcm.params import Params
from exogcm.physics.boundary_layer import BoundaryLayer
from exogcm.physics.condensation import Condensable
from exogcm.physics.gray_radiation import GrayRadiation
from exogcm.physics.held_suarez import HeldSuarez
from exogcm.physics.land import Land
from exogcm.physics.moisture import Water
from exogcm.physics.ocean import LIQUIDS, Ocean
from exogcm.physics.orbit import Orbit
from exogcm.physics.planet_physics import PlanetPhysics
from exogcm.physics.sea_ice import SeaIce
from exogcm.planets.surface_map import (GRAVITY_EARTH, SurfaceMap, model_cells, read_elevation,
                                           read_plasim, regrid, spectral_smoother)
from exogcm.radiation.cloud_optics import R_EFF_RANGE, CloudOptics
from exogcm.species import Mixture

DEFAULT_CONFIG: dict = {
    "run": {"name": "run", "truncation": 21, "levels": 10, "precision": 64,
            "duration_days": 30.0, "output_every_hours": 6.0, "steps_per_day": 96,
            "physics_filter": "none", "physics_filter_at": "gp+sp",
            # continue from another run: its id (same runs folder) or a checkpoint.npz path;
            # the resolution may differ (io/restart.py)
            "restart_from": None},
    "planet": {"radius_km": 6371.22, "gravity": 9.80665, "rotation_period_hours": 23.9333},
    "orbit": {"stellar_flux": 1367.0, "year_days": 360.0, "eccentricity": 0.0,
              "obliquity": 23.44, "ls_perihelion": 282.9, "tidally_locked": False,
              "substellar_lon": 180.0, "star_temperature": 5772.0,
              # radius and mass of the star [Sun = 1]: not used by the model (the flux and the
              # year are), kept so that the GUI can show the star and the distance again
              "star_radius": None, "star_mass": None},
    "atmosphere": {"physics": "planet", "radiation": "gray", "surface_pressure": 101100.0,
                   "composition": {"N2": 0.78, "O2": 0.21, "Ar": 0.01},
                   "condensable": None, "ice_albedo": 0.6,
                   "lw_optical_depth": 1.0, "optical_depth_ps_exponent": 0.0,
                   "initial_temperature": 250.0,
                   "water": False, "initial_relative_humidity": 0.5, "moist_convection": True,
                   "humidity_transport": "grid", "cloud_radiation": True,
                   "cloud_drop_radius_um": 10.0, "lw_vapour_absorption": 0.0,
                   # ice crystals of clouds below freezing (null: every cloud is liquid)
                   "ice_crystal_radius_um": 30.0,
                   "boundary_layer": "plasim",
                   # band radiation with water: the MT_CKD water vapour continuum (if the data
                   # are in data/mtckd, tools/fetch_mtckd.sh)
                   "water_continuum": True,
                   # evaporation of falling rain (PlaSim gamma; 0 = off)
                   "rain_evaporation": 0.01,
                   # the radiation is computed this often and held in between (0: every
                   # step). For tidally locked planets, or time steps much shorter than the day
                   "radiation_every_hours": 0.0},
    "surface": {"albedo": 0.3, "heat_capacity": 1.0e6, "wetness": 1.0, "map": None,
                "sea_ice": None, "sea_ice_max_thickness_m": 9.0, "geothermal_flux": 0.0,
                # albedo of sea ice: null = PlaSim's, 0.5 at the melting point rising to 0.7
                # in the cold; a number fixes it (THAI: 0.25, ice under a red star is dark)
                "sea_ice_albedo": None,
                # roughness length [m] of uniform ground without a map (null: 2 m, PlaSim's
                # land value with the drag of unresolved mountains)
                "roughness_m": None,
                # warm start of the surface (soil, sea, deep ocean): null = uniform
                # atmosphere.initial_temperature; {"equator": K, "pole": K}: T = pole +
                # (equator - pole) cos^2(latitude), on a tidally locked planet cos(angle from
                # the substellar point) on the day side and the pole value at night
                "initial_profile": None,
                # flow of thick floating sea ice (sea glaciers, physics/sea_glacier.py); the
                # rate factor of Glen's law [Pa^-3 s^-1] (ice at -10 C)
                "sea_glacier": False, "sea_glacier_rate_factor": 3.5e-25,
                # initial sea ice: null, or {"edge_deg": E, "max_m": H}: none within E degrees
                # of the substellar point (tidally locked) or of the equator, then thickening
                # linearly to H at the antistellar point (or the poles)
                "initial_sea_ice": None},
    # "slab": the ocean is surface.heat_capacity of still water; "two_layer": a mixed
    # layer and a deep layer with Ekman heat transport and diffusion (physics/ocean.py)
    "ocean": {"model": "slab", "mixed_layer_m": 50.0, "deep_layer_m": 150.0,
              "diffusivity": None, "ekman_damping": 1.0e-5, "liquid": "water",
              # "shallow_water": a multi-layer ocean on its own grid (sw_ocean.py)
              # min_basin_cells: every connected sea of at least this many ocean cells flows,
              # each by itself (smaller ones stay still water); None: only the largest sea
              "sw": {"res_deg": 1.0, "max_lat": 78.0, "min_basin_cells": 20,
                     "n_layers": 2, "H": [150.0, 600.0],
                     "hmin": [50.0, 100.0], "T_abyss": 275.0, "alpha": 2.0e-4,
                     "kappa_h": 500.0, "kappa_T": 1000.0, "r_bottom_days": 300.0,
                     "r_interface_days": 100.0, "tau_entrain_days": 5.0,
                     "tau_detrain_years": 10.0, "b_min_kelvin": 0.5,
                     # local sinking where a layer is not lighter than the one below
                     # (deep-water formation; None: off), and the mean thickness restored
                     # from below too
                     "tau_sink_days": 30.0, "restore_both_ways": True,
                     # shear mixing between the layers below this bulk Richardson number
                     # (0: off), with this time scale
                     "ri_crit": 0.65, "tau_shear_hours": 6.0}},
}

DEFAULT_MAP: dict = {
    "source": None,                 # "plasim:T21" | "<name>" of data/maps/<name>.npz
    "sea_level_m": 0.0,             # on the elevation datum of the source
    "ocean_fraction": None,         # or: the ocean's share of the surface
    "water_layer_m": None,          # or: ocean volume / planet area [m]
    "orography_filter": 0.1,        # Lander-Hoskins f(N); None: truncation only
    "land_albedo": 0.2,             # snow-free land (PlaSim maps: their own, see below)
    "land_model": "soil",           # "soil": soil layers, snow, soil water (physics/land.py);
                                    # "slab": one layer with the two values below
    "land_heat_capacity": 2.0e6,    # slab only: J m-2 K-1 (about half a metre of wet soil)
    "land_wetness": 0.2,            # slab only: evaporation efficiency of land
    "field_capacity_mm": 500.0,     # soil water capacity (PlaSim wsmax 0.5 m)
    # the soil (land_model "soil"): volumetric heat capacity [J m-3 K-1] and conductivity
    # [W m-1 K-1] (PlaSim: wet soil, thermal inertia sqrt(k rho c) about 2100; dry dusty
    # regolith as on Mars: 250, e.g. 1.2e6 and 0.052), the thickness of the surface layer
    # and of the layers below it [m] (null: 0.2 and 0.4, 0.8, 1.6, 3.2, 6.4). The surface
    # layer should be thinner than the skin depth of the day, sqrt(k / (rho c) * day / pi)
    "soil_capacity": 2.4e6, "soil_conductivity": 1.8,
    "soil_top_m": None, "soil_layers_m": None,
    "glacier_above_m": None,        # land higher than this is glacier (PlaSim dzglac)
    "plasim_fields": True,          # PlaSim maps: their glaciers, field capacity, land albedo,
                                    # roughness
    "land_roughness_m": 2.0,        # roughness length of land (PlaSim dz0land: with the drag
                                    # of unresolved mountains)
}
WATER_HEAT = 1025.0 * 3990.0        # J m-3 K-1, sea water
MIN_SEA_DEPTH = 10.0                # m: the shallowest sea's heat capacity

PRESETS: dict[str, dict] = {
    "Mars (CO2 freeze-out)": {
        "run": {"name": "mars", "duration_days": 669.0, "output_every_hours": 24.0},
        "planet": {"radius_km": 3396.2, "gravity": 3.728, "rotation_period_hours": 24.6229},
        "orbit": {"stellar_flux": 586.0, "year_days": 686.98, "eccentricity": 0.0934,
                  "obliquity": 25.19, "ls_perihelion": 251.0},
        "atmosphere": {"surface_pressure": 610.0,
                       "composition": {"CO2": 0.95, "N2": 0.03, "Ar": 0.02},
                       "condensable": "CO2", "lw_optical_depth": 0.2,
                       "optical_depth_ps_exponent": 1.0, "initial_temperature": 170.0},
        "surface": {"albedo": 0.25, "heat_capacity": 1.0e5},
    },
    "Earth-like, dry": {
        "run": {"name": "earth_dry", "duration_days": 60.0, "steps_per_day": 48},
        "atmosphere": {"lw_optical_depth": 1.2, "initial_temperature": 260.0},
    },
    "Tidally locked CO2 world (collapse test)": {
        "run": {"name": "locked_co2", "duration_days": 200.0, "output_every_hours": 24.0},
        "planet": {"radius_km": 5000.0, "gravity": 7.0, "rotation_period_hours": 240.0},
        "orbit": {"stellar_flux": 400.0, "year_days": 10.0, "obliquity": 0.0,
                  "tidally_locked": True},
        "atmosphere": {"surface_pressure": 20000.0, "composition": {"CO2": 1.0},
                       "condensable": "CO2", "lw_optical_depth": 0.5,
                       "optical_depth_ps_exponent": 1.0, "initial_temperature": 200.0},
        "surface": {"albedo": 0.2, "heat_capacity": 2.0e5},
    },
    "Earth-like aquaplanet (water cycle)": {
        # M5 test case: global ocean, water vapour transport, evaporation, Kuo convection,
        # large-scale rain and radiatively active clouds; ocean albedo 0.07 (PlaSim 0.069),
        # the clouds give the planetary albedo; sea ice where the ocean freezes. In the gray
        # scheme the fixed longwave depth stands in for the water vapour greenhouse.
        "run": {"name": "aquaplanet", "duration_days": 60.0, "steps_per_day": 48},
        "atmosphere": {"lw_optical_depth": 1.2, "initial_temperature": 270.0,
                       "water": True, "initial_relative_humidity": 0.5},
        "surface": {"albedo": 0.07, "heat_capacity": 1.0e7, "wetness": 1.0},
    },
    "Earth with continents (PlaSim T21 map, water cycle)": {
        # The aquaplanet with Earth's continents and mountains from PlaSim's T21 surface
        # files (tools/fetch_maps.sh): soil layers, snow, soil water, PlaSim's glaciers,
        # field capacity and land albedo; two-layer ocean (50 m mixed layer over 150 m,
        # Ekman transport and diffusion) with sea ice (the equilibrium takes years); gray
        # radiation.
        "run": {"name": "earth_t21", "duration_days": 360.0, "steps_per_day": 48,
                "output_every_hours": 24.0},
        "atmosphere": {"lw_optical_depth": 1.2, "initial_temperature": 275.0,
                       "water": True, "initial_relative_humidity": 0.5},
        "surface": {"albedo": 0.07, "heat_capacity": 2.05e8, "wetness": 1.0,
                    "map": {"source": "plasim:T21"},
                    "initial_profile": {"equator": 300.0, "pole": 250.0}},
        "ocean": {"model": "two_layer"},
    },
    "Mars with band radiation (CO2 frost; needs the spectral data)": {
        # The Mars preset with the absorption of CO2 computed band by band from its
        # ExoMolOP table (python -m exogcm.fetch) instead of a gray optical depth.
        "run": {"name": "mars_band", "duration_days": 669.0, "output_every_hours": 24.0},
        "planet": {"radius_km": 3396.2, "gravity": 3.728, "rotation_period_hours": 24.6229},
        "orbit": {"stellar_flux": 586.0, "year_days": 686.98, "eccentricity": 0.0934,
                  "obliquity": 25.19, "ls_perihelion": 251.0, "star_temperature": 5772.0},
        "atmosphere": {"radiation": "band", "surface_pressure": 610.0,
                       "composition": {"CO2": 0.95, "N2": 0.03, "Ar": 0.02},
                       "condensable": "CO2", "initial_temperature": 170.0,
                       "radiation_every_hours": 0.5},
        "surface": {"albedo": 0.25, "heat_capacity": 1.0e5},
    },
    # TRAPPIST-1e as in THAI, the TRAPPIST-1 Habitable Atmosphere Intercomparison (Fauchez et
    # al. 2020, Geosci. Model Dev. 13, 707, tables 1 and 2): 0.910 Earth radii, 0.930 g,
    # rotation locked to the 6.1 day orbit, 900 W m-2 from a 2600 K star; isothermal start at
    # 300 K. Here the star is a blackbody of 2600 K (THAI: a BT-Settl spectrum). Global means
    # in balance (2026-11): Ben 1 214 K, OLR 160 W m-2, albedo 0.28 (THAI models: 213-220 K,
    # 160-164, 0.27-0.30); Hab 1 241 K, albedo 0.25 (232-246 K, 0.22-0.28).
    "TRAPPIST-1e, THAI Ben 1 (dry land planet, N2 + 400 ppm CO2; needs the spectral data)": {
        # bare ground of albedo 0.3, roughness 0.01 m, 2e6 J m-3 K-1 (half a metre of it)
        "run": {"name": "thai_ben1", "duration_days": 150.0, "output_every_hours": 24.0},
        "planet": {"radius_km": 5797.6, "gravity": 9.12, "rotation_period_hours": 146.4},
        "orbit": {"stellar_flux": 900.0, "year_days": 6.1, "eccentricity": 0.0, "obliquity": 0.0,
                  "tidally_locked": True, "star_temperature": 2600.0, "star_radius": 0.119,
                  "star_mass": 0.09},
        "atmosphere": {"radiation": "band", "surface_pressure": 100000.0,
                       "composition": {"N2": 0.9996, "CO2": 0.0004}, "condensable": None,
                       "initial_temperature": 300.0, "radiation_every_hours": 3.0},
        "surface": {"albedo": 0.3, "heat_capacity": 1.0e6, "wetness": 0.0, "roughness_m": 0.01},
    },
    "TRAPPIST-1e, THAI Hab 1 (ocean planet, N2 + 400 ppm CO2; needs the spectral data)": {
        # a 100 m slab ocean without heat transport, albedo 0.06; sea ice and snow 0.25; the
        # water cycle with clouds. THAI leaves the sea-ice scheme to the model: here the ice
        # may grow 50 m thick. From the 300 K start the deep slab cools by about 5 K per
        # Earth year: these 300 orbits (5 years) show the eyeball forming, the equilibrium
        # takes about 1500 (continue the run from its saved state).
        "run": {"name": "thai_hab1", "duration_days": 300.0, "output_every_hours": 48.0},
        "planet": {"radius_km": 5797.6, "gravity": 9.12, "rotation_period_hours": 146.4},
        "orbit": {"stellar_flux": 900.0, "year_days": 6.1, "eccentricity": 0.0, "obliquity": 0.0,
                  "tidally_locked": True, "star_temperature": 2600.0, "star_radius": 0.119,
                  "star_mass": 0.09},
        "atmosphere": {"radiation": "band", "surface_pressure": 100000.0,
                       "composition": {"N2": 0.9996, "CO2": 0.0004}, "condensable": None,
                       "initial_temperature": 300.0, "water": True,
                       "initial_relative_humidity": 0.5, "radiation_every_hours": 3.0},
        "surface": {"albedo": 0.06, "heat_capacity": 4.0e8, "wetness": 1.0, "sea_ice": True,
                    "sea_ice_albedo": 0.25, "sea_ice_max_thickness_m": 50.0},
    },
    "Held-Suarez (dynamics test)": {
        "run": {"name": "held_suarez", "duration_days": 300.0, "output_every_hours": 24.0,
                "steps_per_day": 32},
        "atmosphere": {"physics": "held_suarez", "initial_temperature": 250.0},
    },
}

DATA_DIR = paths.data_dir()

TRUNCATIONS = {21: 32, 31: 48, 42: 64, 63: 96, 85: 128}


def merge(base: dict, override: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "composition":
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


PRESET_NAME = re.compile(r"^[^\\/:*?\"<>|\x00-\x1f]{1,80}$")


def presets_dir(data_dir=None) -> Path:
    return (Path(data_dir) if data_dir is not None else DATA_DIR) / "presets"


def _preset_file(name: str, data_dir=None) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60] or "preset"
    return presets_dir(data_dir) / f"{slug}.json"


def user_presets(data_dir=None) -> dict[str, dict]:
    """The user's own presets: <data>/presets/*.json, each {"name": ..., "config": {...}}
    (the settings that differ from the defaults). A file that cannot be read is skipped."""
    out = {}
    d = presets_dir(data_dir)
    if d.is_dir():
        for f in sorted(d.glob("*.json")):
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
                name, cfg = str(rec["name"]), rec["config"]
                if isinstance(cfg, dict) and name not in PRESETS:
                    out[name] = cfg
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return out


def save_preset(name: str, cfg: dict, data_dir=None) -> Path:
    """Keep a configuration as one of the user's own presets."""
    name = (name or "").strip()
    if not PRESET_NAME.match(name):
        raise ValueError("preset name: 1 to 80 characters, none of \\ / : * ? \" < > |")
    if name in PRESETS:
        raise ValueError(f"'{name}' is a built-in preset: choose another name")
    f = _preset_file(name, data_dir)
    f.parent.mkdir(parents=True, exist_ok=True)
    for other in f.parent.glob("*.json"):          # the same name under another file name
        try:
            if json.loads(other.read_text(encoding="utf-8")).get("name") == name:
                f = other
        except (OSError, ValueError, AttributeError):
            pass
    f.write_text(json.dumps({"name": name, "config": cfg}, indent=1), encoding="utf-8")
    return f


def delete_preset(name: str, data_dir=None) -> bool:
    d = presets_dir(data_dir)
    for f in d.glob("*.json") if d.is_dir() else []:
        try:
            if json.loads(f.read_text(encoding="utf-8")).get("name") == name:
                f.unlink()
                return True
        except (OSError, ValueError, AttributeError):
            pass
    return False


def preset(name: str, data_dir=None) -> dict:
    """A built-in preset, or one of the user's own, with the defaults filled in."""
    if name in PRESETS:
        return merge(DEFAULT_CONFIG, PRESETS[name])
    return merge(DEFAULT_CONFIG, user_presets(data_dir)[name])


def validate(cfg: dict) -> list[str]:
    """Return a list of human-readable problems (empty if the config is usable)."""
    errs = []
    r, pl, o, a, s = (cfg[k] for k in ("run", "planet", "orbit", "atmosphere", "surface"))
    if a.get("boundary_layer", "plasim") not in ("plasim", "bulk"):
        errs.append('atmosphere.boundary_layer must be "plasim" or "bulk"')
    oc = cfg.get("ocean") or {}
    if oc.get("model", "slab") not in ("slab", "two_layer", "shallow_water"):
        errs.append('ocean.model must be "slab", "two_layer" or "shallow_water"')
    if oc.get("model") == "shallow_water" and not sea_ice_on(s, a):
        errs.append("the shallow-water ocean needs sea ice (surface.sea_ice)")
    if oc.get("liquid", "water") not in LIQUIDS:
        errs.append(f"ocean.liquid must be one of {sorted(LIQUIDS)}")
    for k in ("mixed_layer_m", "deep_layer_m"):
        if not float(oc.get(k, 50.0)) > 0:
            errs.append(f"ocean.{k} must be positive")
    if oc.get("diffusivity") is not None and not float(oc["diffusivity"]) >= 0:
        errs.append("ocean.diffusivity must not be negative")
    if not float(oc.get("ekman_damping", 1e-5)) > 0:
        errs.append("ocean.ekman_damping must be positive")
    if int(r["truncation"]) not in TRUNCATIONS:
        errs.append(f"truncation must be one of {sorted(TRUNCATIONS)}")
    if not 3 <= int(r["levels"]) <= 60:
        errs.append("levels must be between 3 and 60")
    for key, val in [("radius_km", pl["radius_km"]), ("gravity", pl["gravity"]),
                     ("rotation_period_hours", pl["rotation_period_hours"]),
                     ("surface_pressure", a["surface_pressure"]),
                     ("duration_days", r["duration_days"]),
                     ("output_every_hours", r["output_every_hours"])]:
        if not float(val) > 0:
            errs.append(f"{key} must be positive")
    comp = a.get("composition") or {}
    if comp and abs(sum(float(x) for x in comp.values()) - 1.0) > 1e-3:
        errs.append("composition mole fractions must sum to 1")
    try:
        Mixture({k: float(v) for k, v in comp.items()})
    except ValueError as e:
        errs.append(str(e))
    if a.get("condensable") and a["condensable"] not in comp:
        errs.append("the condensable gas must be part of the composition")
    if a.get("radiation", "gray") not in ("gray", "band"):
        errs.append("radiation must be 'gray' or 'band'")
    if a.get("water") and a["physics"] != "planet":
        errs.append("the water cycle needs the planet physics")
    if r.get("physics_filter", "none") not in ("none", "exp", "lh", "cesaro"):
        errs.append("physics_filter must be none, exp, lh or cesaro")
    if r.get("physics_filter_at", "gp+sp") not in ("gp", "sp", "gp+sp"):
        errs.append("physics_filter_at must be gp, sp or gp+sp")
    if a.get("humidity_transport", "grid") not in ("spectral", "grid"):
        errs.append("humidity_transport must be 'spectral' or 'grid'")
    lo, hi = R_EFF_RANGE
    if not lo <= float(a.get("cloud_drop_radius_um", 10.0)) <= hi:
        errs.append(f"cloud_drop_radius_um must be within {lo}-{hi}")
    if not float(a.get("lw_vapour_absorption", 0.0)) >= 0:
        errs.append("lw_vapour_absorption must not be negative")
    if not 0 <= float(a.get("initial_relative_humidity", 0.5)) <= 1:
        errs.append("initial_relative_humidity must be in [0, 1]")
    if not 0 <= float(s.get("wetness", 1.0)) <= 1:
        errs.append("wetness must be in [0, 1]")
    if s.get("sea_ice") not in (None, True, False):
        errs.append("surface.sea_ice must be true, false or null (on with a water cycle)")
    for k in ("sea_ice_albedo", "roughness_m"):
        if s.get(k) is not None and not (0 < float(s[k]) < (1 if k == "sea_ice_albedo" else 100)):
            errs.append(f"surface.{k} must be between 0 and {1 if k == 'sea_ice_albedo' else 100}")
    if not float(s.get("sea_ice_max_thickness_m", 9.0)) > 0.1:
        errs.append("surface.sea_ice_max_thickness_m must be above 0.1 m")
    prof = s.get("initial_profile")
    if prof is not None:
        try:
            if not 0 < float(prof["pole"]) <= float(prof["equator"]):
                errs.append("surface.initial_profile needs 0 < pole <= equator")
        except (KeyError, TypeError, ValueError):
            errs.append('surface.initial_profile must be null or {"equator": K, "pole": K}')
    if not float(s.get("geothermal_flux", 0.0)) >= 0:
        errs.append("surface.geothermal_flux must not be negative")
    if s.get("map"):
        errs.extend(validate_map(merge(DEFAULT_MAP, s["map"]), cfg))
    if not float(o.get("star_temperature", 5772.0)) > 0:
        errs.append("star_temperature must be positive")
    if not 0 <= float(o["eccentricity"]) < 1:
        errs.append("eccentricity must be in [0, 1)")
    return errs


def remarks(cfg: dict) -> list[str]:
    """Remarks on a usable configuration that probably does not do what was meant (the GUI
    shows them, they do not stop a run)."""
    a = cfg.get("atmosphere", {})
    out = []
    x = float((a.get("composition") or {}).get("H2O", 0.0) or 0.0)
    if x > 0 and not a.get("water"):
        p = x * float(a.get("surface_pressure", 0.0))
        out.append(f"H2O in the composition is a permanent gas here ({p:.3g} Pa of it "
                   "everywhere): it absorbs radiation, but it cannot condense, rain, snow or "
                   "freeze out. For water that does, switch on the water cycle and give the "
                   "surface a water store (a sea in the map, or a wet surface).")
    if x > 0 and a.get("water"):
        out.append("H2O among the gases does nothing for the radiation while the water cycle is "
                   "on (the vapour then comes from evaporation); it only changes the mean molar "
                   "mass of the air. Take it out of the composition.")
    s = cfg.get("surface", {})
    w = float(s.get("wetness", 1.0) if s.get("wetness") is not None else 1.0)
    if a.get("water") and s.get("map") and w < 1:
        how = "does not evaporate at all" if w == 0 else f"evaporates at {100 * w:.0f}% of the rate of open water"
        out.append(f"With a map, surface.wetness ({w:g}) is the sea's: a sea {how}. "
                   "For a sea of water set it to 1.")
    return out


def missing_data(cfg: dict, data_dir=None) -> list[str]:
    """What this configuration needs of the downloadable data (exogcm.fetch) or of the
    surface maps and does not find: one line each, with what to do. The GUI does not start
    a run while this is not empty (a band-radiation run without the tables of its gases
    would compute a transparent atmosphere without complaint)."""
    from exogcm import fetch
    d = Path(data_dir) if data_dir is not None else DATA_DIR
    have = {k: v["installed"] for k, v in fetch.status(d)["sets"].items()}
    a, s = cfg["atmosphere"], cfg["surface"]
    out, need = [], {}
    src = str((s.get("map") or {}).get("source") or "")
    if src.startswith("plasim:"):
        t = src.split(":", 1)[1]
        nlat = TRUNCATIONS.get(int(t[1:])) if t[1:].isdigit() else None
        if nlat and not (d / "maps" / "plasim" / t / f"N{nlat:03d}_surf_0129.sra").exists():
            need["maps"] = "Earth's surface map"
    elif src and not (d / "maps" / f"{src}.npz").exists():
        out.append(f"The surface map '{src}' is not in {d / 'maps'}: generate one on the Planet "
                   "tab, import one on the map card, or choose another map.")
    if a.get("radiation") == "band" and a.get("physics", "planet") == "planet":
        gases = {g for g, x in (a.get("composition") or {}).items() if float(x or 0) > 0}
        if a.get("water"):
            gases.add("H2O")
            if a.get("water_continuum", True) and not have["mtckd"]:
                need["mtckd"] = "The water vapour continuum"
        for g in sorted(gases & set(fetch.KTABLE_GASES)):
            if not have[fetch.KTABLE_GASES[g]]:
                need[fetch.KTABLE_GASES[g]] = f"The absorption table of {g}"
        if not have["cia"]:
            need["cia"] = "The collision-induced absorption data"
        if gases & {"H2", "He"} and not have["cia-h2"]:
            need["cia-h2"] = "The collision-induced absorption of hydrogen and helium"
    for name, what in need.items():
        out.append(f"{what} is not downloaded ({fetch.DATASETS[name]['size_mb']:g} MB): press "
                   f"Download on the Data card of Setup, or run  python -m exogcm.fetch {name}"
                   + ("  (or switch the radiation to gray)" if name != "maps" else ""))
    return out


def maps_dir(data_dir=None) -> Path:
    return (Path(data_dir) if data_dir is not None else DATA_DIR) / "maps"


def validate_map(m: dict, cfg: dict) -> list[str]:
    errs = []
    src = m.get("source")
    if not src:
        return ["surface.map needs a source"]
    if str(src).startswith("plasim:"):
        res = str(src).split(":", 1)[1]
        if res != f"T{int(cfg['run']['truncation'])}":
            errs.append(f"the PlaSim map {res} needs run.truncation {res[1:]}")
    if m.get("ocean_fraction") is not None and not 0 <= float(m["ocean_fraction"]) <= 1:
        errs.append("map.ocean_fraction must be in [0, 1]")
    if m.get("water_layer_m") is not None and float(m["water_layer_m"]) < 0:
        errs.append("map.water_layer_m must not be negative")
    f = m.get("orography_filter")
    if f is not None and not 0 < float(f) <= 1:
        errs.append("map.orography_filter must be in (0, 1] or null")
    if not 0 <= float(m.get("land_wetness", 0.2)) <= 1:
        errs.append("map.land_wetness must be in [0, 1]")
    if not 0 <= float(m.get("land_albedo", 0.2)) <= 1:
        errs.append("map.land_albedo must be in [0, 1]")
    if not float(m.get("land_heat_capacity", 2e6)) > 0:
        errs.append("map.land_heat_capacity must be positive")
    if m.get("land_model", "soil") not in ("soil", "slab"):
        errs.append('map.land_model must be "soil" or "slab"')
    if not float(m.get("field_capacity_mm", 500.0)) >= 0:
        errs.append("map.field_capacity_mm must not be negative")
    g = m.get("glacier_above_m")
    if g is not None:
        try:
            float(g)
        except (TypeError, ValueError):
            errs.append("map.glacier_above_m must be a height in m or null")
    return errs


def load_surface_map(m: dict, config: Config, tr, data_dir=None) -> SurfaceMap:
    """The surface map of the configuration on the model grid."""
    m = merge(DEFAULT_MAP, m)
    src = str(m["source"])
    if src.startswith("plasim:"):
        d = maps_dir(data_dir) / "plasim" / src.split(":", 1)[1]
        stem = f"N{config.nlat:03d}_surf_"
        oro = d / f"{stem}0129.sra"
        if not oro.exists():
            raise FileNotFoundError(f"{oro} is missing (tools/fetch_maps.sh)")
        opt = lambda code: (d / f"{stem}{code}.sra") if (d / f"{stem}{code}.sra").exists() \
            else None  # noqa: E731
        return read_plasim(oro, opt("0172"), GRAVITY_EARTH, source=src,
                           glacier_sra=opt("0232"), capacity_sra=opt("0229"),
                           albedo_sra=opt("0174"), roughness_sra=opt("0173"))
    path = Path(src)
    if not path.is_absolute():
        path = maps_dir(data_dir) / (src if src.endswith(".npz") else src + ".npz")
    elev = read_elevation(path)
    if m.get("ocean_fraction") is not None:
        sea = elev.sea_level_for(ocean_fraction=float(m["ocean_fraction"]))
    elif m.get("water_layer_m") is not None:
        sea = elev.sea_level_for(water_layer_m=float(m["water_layer_m"]))
    else:
        sea = elev.sea_level_for(sea_level_m=float(m.get("sea_level_m") or 0.0))
    f = m.get("orography_filter")
    return regrid(elev, sea, tr.mu, tr.weights, config.nlon,
                  smooth=spectral_smoother(tr, config.truncation,
                                           None if f is None else float(f)))


def surface_properties(smap: SurfaceMap | None, s: dict, m: dict | None):
    """(albedo, heat capacity, wetness): floats without a map, (nlat, nlon) arrays with."""
    import numpy as np
    if smap is None:
        return float(s["albedo"]), float(s["heat_capacity"]), float(s.get("wetness", 1.0))
    m = merge(DEFAULT_MAP, m)
    land = smap.land_mask
    c_sea = float(s["heat_capacity"])
    deep = smap.ocean_depth > 0
    c_sea = np.where(deep, np.minimum(c_sea, WATER_HEAT * np.maximum(smap.ocean_depth,
                                                                     MIN_SEA_DEPTH)), c_sea)
    a_land = float(m["land_albedo"])
    if m.get("plasim_fields", True) and smap.land_albedo is not None:
        a_land = smap.land_albedo
    return (np.where(land, a_land, float(s["albedo"])),
            np.where(land, float(m["land_heat_capacity"]), c_sea),
            np.where(land, float(m["land_wetness"]), float(s.get("wetness", 1.0))))


def make_ocean(cfg: dict, smap: SurfaceMap | None, config: Config, params: Params, tr):
    """The two-layer ocean (or None for the still slab)."""
    import numpy as np
    oc = cfg.get("ocean") or {}
    if oc.get("model", "slab") != "two_layer":
        return None
    shape = (config.nlat, config.nlon)
    mask = np.ones(shape, bool) if smap is None else ~smap.land_mask
    depth = np.zeros(shape) if smap is None else smap.ocean_depth
    lat_e, _ = model_cells(tr.mu, tr.weights, config.nlon)
    lat = np.degrees(np.arcsin(np.asarray(tr.mu)))
    d = oc.get("diffusivity")
    return Ocean.build(mask, depth, lat_e, lat, params.radius,
                       2.0 * np.pi / params.sidereal_day,
                       surface_m=float(oc.get("mixed_layer_m", 50.0)),
                       deep_m=float(oc.get("deep_layer_m", 150.0)),
                       diffusivity=None if d is None else float(d),
                       damping=float(oc.get("ekman_damping", 1e-5)),
                       liquid=str(oc.get("liquid", "water")))


def initial_surface_temperature(cfg: dict, dc):
    """Initial surface temperature: a number, or a (nlat, nlon) field from
    surface.initial_profile (warm start)."""
    import numpy as np
    prof = cfg["surface"].get("initial_profile")
    T0 = float(cfg["atmosphere"]["initial_temperature"])
    if not prof:
        return T0
    eq, pole = float(prof["equator"]), float(prof["pole"])
    lat = np.arcsin(np.asarray(dc.tr.mu, float))[:, None]
    lon = np.asarray(dc.tr.lon, float)[None, :]
    o = cfg["orbit"]
    if o.get("tidally_locked"):
        c = np.cos(lat) * np.cos(lon - np.radians(float(o.get("substellar_lon", 180.0))))
        w = np.maximum(c, 0.0)
    else:
        w = np.cos(lat) ** 2 * np.ones_like(lon)
    return pole + (eq - pole) * w


def make_sw_ocean(cfg: dict, smap: SurfaceMap | None, config: Config, params: Params, tr,
                  timestep: float, data_dir=None):
    """The multi-layer shallow-water ocean and its coupler, or None."""
    import numpy as np
    from exogcm.physics.ocean_coupling import SWCoupler, ocean_sea_mask
    from exogcm.physics.sw_ocean import SWParams
    oc = cfg.get("ocean") or {}
    if oc.get("model") != "shallow_water":
        return None
    o = merge(DEFAULT_CONFIG["ocean"]["sw"], oc.get("sw") or {})
    n = int(o["n_layers"])
    T_abyss = float(o["T_abyss"])
    p = SWParams(n_layers=n, H=tuple(float(x) for x in o["H"])[:n],
                 hmin=tuple(float(x) for x in o["hmin"])[:n],
                 T_init=tuple(T_abyss + 10.0 * (n - k) for k in range(n)), T_abyss=T_abyss,
                 T_freeze=271.25, alpha=float(o["alpha"]), gravity=params.gravity,
                 radius=params.radius, omega=2.0 * np.pi / params.sidereal_day,
                 kappa_h=float(o["kappa_h"]), kappa_T=float(o["kappa_T"]),
                 r_bottom_days=float(o["r_bottom_days"]),
                 r_interface_days=float(o["r_interface_days"]),
                 tau_entrain_days=float(o["tau_entrain_days"]),
                 tau_detrain_years=float(o["tau_detrain_years"]),
                 b_min_kelvin=float(o["b_min_kelvin"]),
                 tau_sink_days=(float("inf") if o["tau_sink_days"] is None
                                else float(o["tau_sink_days"])),
                 restore_both_ways=bool(o["restore_both_ways"]),
                 ri_crit=float(o["ri_crit"] or 0.0),
                 tau_shear_hours=float(o["tau_shear_hours"]))
    lat = np.degrees(np.arcsin(np.asarray(tr.mu, float)))
    lon = np.degrees(np.asarray(tr.lon, float))
    lat_e, _ = model_cells(tr.mu, tr.weights, config.nlon)
    w = np.asarray(tr.weights, float)
    area = (params.radius**2 * 2 * np.pi / config.nlon * 2 * w / w.sum())[:, None] \
        * np.ones((1, config.nlon))
    atm_ocean = np.ones((config.nlat, config.nlon), bool) if smap is None else ~smap.land_mask
    sea_o = ocean_sea_mask(float(o["res_deg"]), float(o["max_lat"]), smap, lat, lon, data_dir,
                           (cfg["surface"].get("map") or None))
    mb = o.get("min_basin_cells")
    return SWCoupler.build(p, float(o["res_deg"]), float(o["max_lat"]), sea_o, lat, lon, lat_e,
                           atm_ocean, timestep, area,
                           min_basin_cells=None if mb is None else int(mb))


def radiation_every(a: dict, o: dict, timestep: float, solar_day: float, notes=None) -> int:
    """Steps between two radiation computations (atmosphere.radiation_every_hours)."""
    hours = float(a.get("radiation_every_hours") or 0.0)
    n = max(1, round(hours * 3600.0 / timestep))
    if n > 1 and notes is not None:
        notes.append(f"radiation every {n} steps ({n * timestep / 3600:.2f} h), held in between")
        if not o.get("tidally_locked") and n * timestep > solar_day / 12.0:
            notes.append(f"warning: the star moves {360 * n * timestep / solar_day:.0f} degrees "
                         f"across the sky between two radiation steps")
    return n


def make_sea_glacier(cfg: dict, smap: SurfaceMap | None, config: Config, params: Params, tr):
    """Sea-glacier flow of thick sea ice, or None."""
    import numpy as np
    from exogcm.physics.sea_glacier import SeaGlacier
    s, a = cfg["surface"], cfg["atmosphere"]
    if not (s.get("sea_glacier") and sea_ice_on(s, a)):
        return None
    lat_e, _ = model_cells(tr.mu, tr.weights, config.nlon)
    mask = np.ones((config.nlat, config.nlon), bool) if smap is None else ~smap.land_mask
    return SeaGlacier.build(mask, lat_e, params.radius, params.gravity,
                            rate_factor=float(s.get("sea_glacier_rate_factor", 3.5e-25)))


def initial_sea_ice(cfg: dict, dc):
    """Initial sea-ice thickness [m] (nlat, nlon) from surface.initial_sea_ice, or None."""
    import numpy as np
    spec = cfg["surface"].get("initial_sea_ice")
    if not spec:
        return None
    edge, hmax = float(spec["edge_deg"]), float(spec["max_m"])
    lat = np.arcsin(np.asarray(dc.tr.mu, float))[:, None]
    lon = np.asarray(dc.tr.lon, float)[None, :]
    o = cfg["orbit"]
    if o.get("tidally_locked"):
        c = np.cos(lat) * np.cos(lon - np.radians(float(o.get("substellar_lon", 180.0))))
        ang = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
        x = (ang - edge) / max(180.0 - edge, 1e-6)
    else:
        x = (np.abs(np.degrees(lat)) - edge) / max(90.0 - edge, 1e-6) * np.ones_like(lon)
    return hmax * np.clip(x, 0.0, 1.0)


def sea_ice_on(s: dict, a: dict) -> bool:
    v = s.get("sea_ice")
    return bool(a.get("water")) if v is None else bool(v)


def make_sea_ice(smap: SurfaceMap | None, s: dict, a: dict, config: Config) -> SeaIce | None:
    """Sea ice on the ocean cells (all cells without a map), or None."""
    import numpy as np
    if not sea_ice_on(s, a):
        return None
    hmax = float(s.get("sea_ice_max_thickness_m", 9.0))
    more = {}
    if s.get("sea_ice_albedo") is not None:          # one albedo at every temperature
        al = float(s["sea_ice_albedo"])
        more = dict(albedo_warm=al, albedo_max=al, albedo_slope=0.0)
    if smap is None:
        return SeaIce(mask=np.ones((config.nlat, config.nlon), bool), max_thickness=hmax, **more)
    return SeaIce(mask=~smap.land_mask, max_thickness=hmax, **more)


def make_boundary_layer(cfg: dict, smap: SurfaceMap | None) -> BoundaryLayer | None:
    """Boundary layer of atmosphere.boundary_layer ("plasim": stability-dependent exchange
    and vertical diffusion; "bulk": a constant coefficient on the lowest level). Without a
    map the surface is sea (Charnock roughness) if it holds an ocean (a water cycle, sea
    ice, or a heat capacity of at least 1e7 J m-2 K-1, about 2.5 m of water), else land."""
    import numpy as np
    a, s = cfg["atmosphere"], cfg["surface"]
    if a.get("boundary_layer", "plasim") != "plasim":
        return None
    m = merge(DEFAULT_MAP, s.get("map") or {})
    z0 = float(m.get("land_roughness_m", 2.0))
    if smap is None and s.get("roughness_m") is not None:
        z0 = float(s["roughness_m"])
    if smap is None:
        sea = bool(a.get("water")) or sea_ice_on(s, a) or float(s["heat_capacity"]) >= 1e7
        return BoundaryLayer(land=None if sea else True, land_roughness=z0)
    if m.get("plasim_fields", True) and smap.roughness is not None:
        z0 = np.where(smap.land_mask, smap.roughness, z0)
    return BoundaryLayer(land=smap.land_mask, land_roughness=z0)


def make_land(smap: SurfaceMap | None, m: dict | None, albedo) -> Land | None:
    """The soil/snow model of the land cells (physics/land.py), or None (slab land)."""
    import numpy as np
    if smap is None:
        return None
    m = merge(DEFAULT_MAP, m)
    if m.get("land_model", "soil") != "soil":
        return None
    land = smap.land_mask
    use_map = bool(m.get("plasim_fields", True))
    glacier = np.zeros_like(land)
    if use_map and smap.glacier is not None:
        glacier = glacier | smap.glacier
    if m.get("glacier_above_m") is not None:
        glacier = glacier | (smap.orography > float(m["glacier_above_m"]))
    cap = np.full(land.shape, float(m.get("field_capacity_mm", 500.0)))
    if use_map and smap.field_capacity is not None:
        cap = np.asarray(smap.field_capacity, float)
    soil = {"soil_capacity": float(m.get("soil_capacity") or 2.4e6),
            "soil_conductivity": float(m.get("soil_conductivity") or 1.8)}
    if m.get("soil_top_m"):
        soil["top"] = float(m["soil_top_m"])
    if m.get("soil_layers_m"):
        soil["layers"] = tuple(float(x) for x in m["soil_layers_m"])
    return Land(mask=land, glacier=glacier & land,
                ground_albedo=np.broadcast_to(np.asarray(albedo, float), land.shape),
                field_capacity=np.where(land, cap, 0.0), **soil)


U_REF = 100.0       # wind speed [m/s] the default time step must handle
COURANT = 0.6       # target spectral Courant number u dt N / a


def stable_timestep(radius_m: float, truncation: int, u_ref: float = U_REF,
                    courant: float = COURANT) -> float:
    """Longest time step [s] for which the spectral leapfrog advection stays stable with
    winds up to ``u_ref`` (u dt N / a < courant). The run also halves the step itself if
    stronger winds develop (exogcm.io.simulate)."""
    return courant * radius_m / (u_ref * truncation)


def add_humidity(dc: Dycore, state, water: Water):
    """Give a dry state a water-vapour field at the water's initial relative humidity."""
    import jax.numpy as jnp
    from exogcm.dycore.core import to_grid
    g = to_grid(dc, state.current)
    sig = jnp.asarray(dc.vgrid.sigma, g.T.dtype)[:, None, None]
    q = water.initial_humidity(g.T, sig * g.ps[None], dc.params.gas_constant, sigma=sig)
    sq = q if dc.grid_humidity else dc.tr.grid_to_spec(q)
    return state.replace(current=state.current.replace(humidity=sq),
                         previous=state.previous.replace(humidity=sq))


def make_radiation(a: dict, o: dict, mix: Mixture, data_dir=None):
    """Radiation scheme for the atmosphere section; returns (scheme, notes)."""
    if a.get("radiation", "gray") == "band":
        from exogcm.radiation.setup import band_radiation_for
        d = Path(data_dir) if data_dir is not None else DATA_DIR
        return band_radiation_for(mix, cia_dir=d / "cia", ktable_dir=d / "ktables",
                                  t_star=float(o.get("star_temperature", 5772.0)),
                                  water_vapour=bool(a.get("water")),
                                  continuum_dir=(d / "mtckd") if a.get("water_continuum", True)
                                  else None)
    return GrayRadiation(tau_surface=float(a["lw_optical_depth"]),
                         tau_ps_ref=float(a["surface_pressure"]),
                         tau_ps_exponent=float(a["optical_depth_ps_exponent"]),
                         vapour_absorption=float(a.get("lw_vapour_absorption", 0.0))), []


def make_cloud_optics(a: dict, o: dict, radiation):
    """Cloud optics for the radiation scheme, or None if clouds are not radiatively active."""
    if not (a.get("water") and a.get("cloud_radiation", True)):
        return None
    r_eff = float(a.get("cloud_drop_radius_um", 10.0))
    r_ice = a.get("ice_crystal_radius_um", 30.0)
    r_ice = None if r_ice is None else float(r_ice)
    if getattr(radiation, "band", False):
        return CloudOptics.for_edges(radiation.bands.edges, r_eff, ice_r_eff_um=r_ice)
    return CloudOptics.gray(float(o.get("star_temperature", 5772.0)), r_eff, ice_r_eff_um=r_ice)


def build(cfg: dict, key=None, data_dir=None, notes: list | None = None):
    """Return (dycore, physics, initial state, steps_per_output, n_outputs).

    ``notes`` (optional list) receives human-readable remarks, e.g. which radiation data
    were found."""
    cfg = merge(DEFAULT_CONFIG, cfg)
    errs = validate(cfg)
    if errs:
        raise ValueError("; ".join(errs))
    r, pl, o, a, s = (cfg[k] for k in ("run", "planet", "orbit", "atmosphere", "surface"))
    config = Config(nlat=TRUNCATIONS[int(r["truncation"])], nlev=int(r["levels"]),
                    precision=int(r["precision"]))
    mix = Mixture({k: float(v) for k, v in a["composition"].items()})
    sidereal = float(pl["rotation_period_hours"]) * 3600.0
    year = float(o["year_days"]) * 86400.0
    params = Params.from_mixture(mix, radius=float(pl["radius_km"]) * 1000.0,
                                 gravity=float(pl["gravity"]), sidereal_day=sidereal,
                                 surface_pressure=float(a["surface_pressure"]))
    if o["tidally_locked"]:
        solar_day = sidereal
    else:
        solar_day = 1.0 / (1.0 / sidereal - 1.0 / year) if abs(year - sidereal) > 1 else sidereal
    timestep = min(solar_day / int(r["steps_per_day"]),
                   stable_timestep(params.radius, int(r["truncation"])))
    held_suarez = a["physics"] == "held_suarez"
    friction = None
    if config.nlev == 10 and not held_suarez:
        friction = (20 * 86400.0, 100 * 86400.0) + (0.0,) * 8
    settings = DycoreSettings(timestep=timestep, variable_mass=not held_suarez,
                              reference_temperature=float(a["initial_temperature"]),
                              rayleigh_friction=friction,
                              humidity_transport=str(a.get("humidity_transport", "grid")),
                              physics_filter=str(r.get("physics_filter", "none")),
                              physics_filter_at=str(r.get("physics_filter_at", "gp+sp")))
    smap = None
    if s.get("map"):
        from exogcm.grid.spectral import SpectralTransform
        smap = load_surface_map(s["map"], config, SpectralTransform.build(config), data_dir)
        if notes is not None:
            w = SpectralTransform.build(config).weights
            notes.append(f"surface map {smap.source}: sea level {smap.sea_level:.0f} m, "
                         f"land {100 * smap.land_fraction(w):.1f}% of the model cells, "
                         f"highest {smap.orography.max():.0f} m")
    orography = None if smap is None else params.gravity * smap.orography
    dc = Dycore.build(config, params, settings, orography=orography)
    key = jax.random.PRNGKey(0) if key is None else key
    state = dc.rest_state(key, noise_kelvin=0.5)
    if held_suarez:
        physics = HeldSuarez()
    else:
        radiation, rad_notes = make_radiation(a, o, mix, data_dir)
        if notes is not None:
            notes.extend(rad_notes)
        cond = None
        if a.get("condensable"):
            cond = Condensable(a["condensable"], mole_fraction=float(mix.mole_fractions[a["condensable"]]),
                               ice_albedo=float(a["ice_albedo"]))
        albedo, heat, wet = surface_properties(smap, s, s.get("map"))
        from exogcm.grid.spectral import SpectralTransform
        ocean = make_ocean(cfg, smap, config, params, SpectralTransform.build(config))
        sw_ocean = make_sw_ocean(cfg, smap, config, params, SpectralTransform.build(config),
                                 timestep, data_dir)
        if sw_ocean is not None and notes is not None:
            notes.append(f"ocean: {sw_ocean.params.n_layers}-layer shallow water on a "
                         f"{sw_ocean.grid.res_deg:g} deg grid (+-{sw_ocean.grid.max_lat:g} deg), "
                         f"{int(sw_ocean.grid.sea.sum())} sea cells in "
                         f"{sw_ocean.grid.n_basins} separate sea(s), {sw_ocean.n_sub} substep(s) "
                         f"per model step; {int(sw_ocean.covered.sum())} model sea cells covered")
        if ocean is not None:          # the sea's heat capacity is the mixed layer's
            import numpy as np
            heat = np.where(ocean.mask, ocean.capacity()[0],
                            np.broadcast_to(np.asarray(heat, float), ocean.mask.shape))
            if notes is not None:
                notes.append(f"ocean: two layers {ocean.surface_depth.max():.0f} + "
                             f"{ocean.deep_depth.max():.0f} m, Ekman transport, diffusion "
                             f"{ocean.diffusivity:.0f} m2/s; explicit diffusion number "
                             f"{ocean.stability(timestep):.3f}")
        physics = PlanetPhysics(
            orbit=Orbit(flux=float(o["stellar_flux"]), year=year,
                        eccentricity=float(o["eccentricity"]), obliquity=float(o["obliquity"]),
                        ls_perihelion=float(o["ls_perihelion"]),
                        synchronous=bool(o["tidally_locked"]),
                        substellar_lon=float(o["substellar_lon"])),
            radiation=radiation,
            cloud_optics=make_cloud_optics(a, o, radiation),
            condensable=cond, ground_albedo=albedo, surface_heat_capacity=heat,
            surface_map=smap, land=make_land(smap, s.get("map"), albedo),
            sea_ice=make_sea_ice(smap, s, a, config),
            geothermal_flux=float(s.get("geothermal_flux", 0.0)), ocean=ocean,
            boundary_layer=make_boundary_layer(cfg, smap), sw_ocean=sw_ocean,
            radiation_every=radiation_every(a, o, timestep, solar_day, notes),
            sea_glacier=make_sea_glacier(cfg, smap, config, params,
                                         SpectralTransform.build(config)),
            water=Water(wetness=wet,
                        initial_relative_humidity=float(a.get("initial_relative_humidity", 0.5)),
                        convection=bool(a.get("moist_convection", True)),
                        rain_evaporation=float(a.get("rain_evaporation", 0.01)))
            if a.get("water") else None)
        state = state.replace(surface=physics.initial_surface(
            dc, initial_surface_temperature(cfg, dc), initial_sea_ice(cfg, dc)))
        if physics.water is not None:
            state = add_humidity(dc, state, physics.water)
    steps_per_output = max(1, round(float(r["output_every_hours"]) * 3600.0 / timestep))
    n_outputs = max(1, math.ceil(float(r["duration_days"]) * solar_day
                                 / (steps_per_output * timestep)))
    return dc, physics, state, steps_per_output, n_outputs
