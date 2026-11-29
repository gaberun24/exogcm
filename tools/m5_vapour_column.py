"""Clear-sky OLR of an Earth-like column with the model's water vapour (band radiation,
ExoMolOP H2O + CO2 k-tables, HITRAN CIA): how much the vapour traps, lines only.

    python tools/m5_vapour_column.py            (needs data/ktables and data/cia)
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from exogcm.physics.moisture import Water  # noqa: E402
from exogcm.planets.builder import DATA_DIR  # noqa: E402
from exogcm.radiation.setup import band_radiation_for  # noqa: E402
from exogcm.species import Mixture  # noqa: E402

nlev = 40
sh = np.linspace(0, 1, nlev + 1)[1:] ** 2.0
ds = np.diff(np.concatenate([[0.0], sh]))
sig = 0.5 * (np.concatenate([[0.0], sh[:-1]]) + sh)
one = lambda v: jnp.full((1, 1), v)  # noqa: E731
rad, notes = band_radiation_for(Mixture({"N2": 0.78, "O2": 0.21, "Ar": 0.0097, "CO2": 0.0003}),
                                cia_dir=DATA_DIR / "cia", ktable_dir=DATA_DIR / "ktables",
                                water_vapour=True)
for n in notes:
    print("  ", n)
for Ts in (288.0, 300.0):
    T = jnp.asarray(np.maximum(Ts * sig ** (287.0 * 0.0065 / 9.80665), 200.0))[:, None, None]
    rh = jnp.asarray(np.clip(0.77 * (sig - 0.02) / 0.98, 0.0, 1.0))[:, None, None]
    q = rh * Water.q_sat(T, jnp.asarray(sig)[:, None, None] * 1e5, 287.04)
    pw = float((q[:, 0, 0] * jnp.asarray(ds)).sum() * 1e5 / 9.80665)
    row = []
    for f in (0.0, 0.5, 1.0, 2.0):
        r = rad.compute(sh, ds, T, one(Ts), one(1e5), 1004.0, 9.80665, one(0.5), one(680.0),
                        one(0.15), q=f * q)
        row.append(float(np.asarray(r["olr"]).squeeze()))
    print(f"Ts {Ts:.0f} K, water vapour {pw:.1f} kg/m2: OLR dry {row[0]:.1f}, half {row[1]:.1f}, "
          f"full {row[2]:.1f}, double {row[3]:.1f} W/m2; sigma Ts^4 = {5.670374e-8 * Ts**4:.1f}")
