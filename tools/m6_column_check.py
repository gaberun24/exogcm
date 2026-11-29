"""M6 sanity check: clear-sky fluxes of single columns with the real ExoMolOP k-tables.

    wsl -d Ubuntu-24.04 -u root -- bash /mnt/c/.../tools/py.sh tools/m6_column_check.py

Earth-like column: 288 K surface, 6.5 K/km to a 217 K isothermal stratosphere, 1 bar.
Prints OLR for several compositions and the CO2 doubling forcing. Reference values
(line-by-line, clear sky, fixed temperatures): CO2 doubling instantaneous TOA forcing
~ 3-4 W/m2 with water vapour, ~ 4-5 W/m2 in a dry atmosphere (e.g. Pincus et al. 2020,
RFMIP; Mlynczak et al. 2016).
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from exogcm.physics.gray_radiation import SIGMA_SB  # noqa: E402
from exogcm.radiation.setup import band_radiation_for  # noqa: E402
from exogcm.planets.builder import DATA_DIR  # noqa: E402
from exogcm.species import Mixture  # noqa: E402

NLEV = 40
sigmah = np.linspace(0, 1, NLEV + 1)[1:] ** 2.0           # finer near the top
dsigma = np.diff(np.concatenate([[0.0], sigmah]))
sig = 0.5 * (np.concatenate([[0.0], sigmah[:-1]]) + sigmah)
PS, G, TS = 1.0e5, 9.80665, 288.0
T = np.maximum(TS * sig ** (287.0 * 0.0065 / G), 217.0)
col = lambda a: jnp.asarray(a)[:, None, None]               # noqa: E731
one = lambda v: jnp.full((1, 1), v)                          # noqa: E731


def fluxes(comp, flux=1361.0 / 4 * 2, mu0=0.5):
    t0 = time.time()
    rad, notes = band_radiation_for(Mixture(comp), cia_dir=DATA_DIR / "cia",
                                    ktable_dir=DATA_DIR / "ktables")
    t_build = time.time() - t0
    r = rad.compute(sigmah, dsigma, col(T), one(TS), one(PS), 1004.0, G, one(mu0), one(flux),
                    one(0.15))
    r = {k: np.asarray(v).squeeze() for k, v in r.items()}
    return r, notes, t_build


cases = {
    "N2/O2 only": {"N2": 0.79, "O2": 0.21},
    "280 ppm CO2": {"N2": 0.79 - 280e-6, "O2": 0.21, "CO2": 280e-6},
    "560 ppm CO2": {"N2": 0.79 - 560e-6, "O2": 0.21, "CO2": 560e-6},
    "280 ppm CO2 + 0.3% H2O (const.)": {"N2": 0.787 - 280e-6, "O2": 0.21, "CO2": 280e-6, "H2O": 0.003},
    "560 ppm CO2 + 0.3% H2O (const.)": {"N2": 0.787 - 560e-6, "O2": 0.21, "CO2": 560e-6, "H2O": 0.003},
}
print(f"surface emission sigma Ts^4 = {SIGMA_SB * TS**4:.1f} W/m2")
res = {}
for name, comp in cases.items():
    r, notes, tb = fluxes(comp)
    res[name] = r
    print(f"{name:34s} OLR {float(r['olr']):7.2f}  LW down sfc {float(r['lw_down_surface']):7.2f}  "
          f"SW abs sfc {float(r['sw_abs_surface']):7.2f}  SW up TOA {float(r['sw_up_toa']):6.2f}  "
          f"(setup {tb:5.1f} s)")
    for n in notes:
        print("     ", n)
dry = res["280 ppm CO2"]["olr"] - res["560 ppm CO2"]["olr"]
wet = res["280 ppm CO2 + 0.3% H2O (const.)"]["olr"] - res["560 ppm CO2 + 0.3% H2O (const.)"]["olr"]
print(f"CO2 doubling forcing (OLR change): dry {float(dry):.2f} W/m2, with H2O {float(wet):.2f} W/m2")
print(f"CO2 greenhouse (280 ppm, dry): {float(res['N2/O2 only']['olr'] - res['280 ppm CO2']['olr']):.2f} W/m2")
