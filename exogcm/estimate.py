"""A quick estimate of what the air of a configuration does to the surface temperature.

One column of air under the planet's mean light is brought to radiative-convective
equilibrium with the model's own radiation scheme (the gas data, pressure, gravity and
levels of the configuration), so the estimate uses the same absorption as the 3-D run will.
It answers "how strong is the greenhouse effect of this gas mixture at this pressure" in a
few seconds; it is not a climate:

* the light is the global mean (a quarter of the stellar flux, the star 60 degrees from the
  zenith), there is no day and night, no poles, no heat transport. The mean of a planet's
  real surface temperatures is lower than this number, the more so the thinner the air;
* no clouds, no condensation; with the water cycle on, water vapour is put in at a fixed
  relative humidity (``RELATIVE_HUMIDITY``), which is an assumption;
* the surface exchanges heat with the lowest layer by a bulk formula (``EXCHANGE``, the
  product of a drag coefficient and a wind speed), convection is the model's dry adjustment.

    python -m exogcm.estimate config.json          one estimate, printed as JSON
    python -m exogcm.estimate --serve              a worker for the GUI: one JSON object
                                                      per line on stdin, one answer per line
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

SIGMA_SB = 5.670374e-8
RELATIVE_HUMIDITY = 0.5      # of the water vapour, where the water cycle is on
EXCHANGE = 0.01              # C_D |V| of the surface heat exchange [m/s]
STEP_LIMIT = 3.0             # largest temperature change per iteration [K]
RELAX = 0.5                  # share of the stability limit taken per iteration
CHUNK = 25                   # iterations per compiled call

_RADIATION: dict = {}        # radiation schemes by gas mixture (the tables take seconds to read)
_STEPS: dict = {}            # compiled iteration steps


def _ground_albedo(cfg: dict) -> float:
    s = cfg["surface"]
    m = s.get("map") or {}
    return float(m["land_albedo"] if m.get("land_albedo") is not None else s["albedo"])


def _radiation(a: dict, o: dict, mix, data_dir):
    from exogcm.planets.builder import make_radiation
    key = (a.get("radiation", "gray"), tuple(sorted(mix.mole_fractions.items())), bool(a.get("water")),
           float(o.get("star_temperature", 5772.0)), bool(a.get("water_continuum", True)),
           float(a.get("lw_optical_depth", 0.0)), float(a.get("surface_pressure", 0.0))
           if a.get("radiation", "gray") != "band" else 0.0,
           float(a.get("optical_depth_ps_exponent", 0.0)), float(a.get("lw_vapour_absorption", 0.0)),
           str(data_dir))
    if key not in _RADIATION:
        if len(_RADIATION) > 6:
            _RADIATION.clear()
            _STEPS.clear()
        _RADIATION[key] = make_radiation(a, o, mix, data_dir)
    return key, _RADIATION[key]


def column_equilibrium(cfg: dict, data_dir=None, max_iter: int = 40000) -> dict:
    """The estimate for a configuration (see the module text). Returns a dict of plain
    numbers: surface_temperature, airless_temperature, greenhouse [K], the fluxes [W m-2],
    the temperature profile, and what it found about the gas that can freeze out."""
    import jax
    import jax.numpy as jnp
    from exogcm.dycore.vertical import sigma_half_levels
    from exogcm.physics.convection import dry_adjustment
    from exogcm.physics.moisture import Water
    from exogcm.planets.builder import DEFAULT_CONFIG, merge
    from exogcm.species import SPECIES, Mixture

    jax.config.update("jax_enable_x64", True)
    cfg = merge(DEFAULT_CONFIG, cfg)
    r, pl, o, a = (cfg[k] for k in ("run", "planet", "orbit", "atmosphere"))
    mix = Mixture({k: float(v) for k, v in a["composition"].items() if float(v) > 0})
    R, kappa = float(mix.gas_constant), float(mix.kappa)
    cp = R / kappa
    grav, ps, S = float(pl["gravity"]), float(a["surface_pressure"]), float(o["stellar_flux"])
    albedo = _ground_albedo(cfg)
    nlev = int(r["levels"])
    sigmah = np.asarray(sigma_half_levels(nlev), float)
    dsigma = np.diff(np.concatenate([[0.0], sigmah]))
    sigma = 0.5 * (np.concatenate([[0.0], sigmah[:-1]]) + sigmah)
    key, (rad, notes) = _radiation(a, o, mix, data_dir)
    band = bool(getattr(rad, "band", False))
    wet = bool(a.get("water"))
    t_airless = (S * (1.0 - albedo) / (4.0 * SIGMA_SB)) ** 0.25

    skey = (key, nlev, grav, wet)
    if skey not in _STEPS:
        sg, ds, sh = (jnp.asarray(x) for x in (sigma, dsigma, sigmah))

        def one_step(T, Ts, boost, ps, S, albedo):
            one = jnp.ones((1, 1))
            T3 = T[:, None, None]
            q = (RELATIVE_HUMIDITY * Water.q_sat(T3, sg[:, None, None] * ps, R)) if wet else None
            if band:
                x = rad.compute(sh, ds, T3, Ts * one, ps * one, cp, grav, 0.5 * one,
                                0.5 * S * one, albedo * one, None, q)
                dT, sw, lwd, olr = x["dT"][:, 0, 0], x["sw_abs_surface"][0, 0], \
                    x["lw_down_surface"][0, 0], x["olr"][0, 0]
                sw_in, sw_out = x["sw_down_toa"][0, 0], x["sw_up_toa"][0, 0]
            else:
                dT, lwd, olr = rad.heating(sh, ds, T3, Ts * one, ps * one, cp, grav, q, None)
                dT, lwd, olr = dT[:, 0, 0], lwd[0, 0], olr[0, 0]
                sw_in = 0.25 * S
                sw_out = albedo * sw_in
                sw = sw_in - sw_out
            # heat from the surface to the lowest layer (upward where the surface is the
            # warmer one, measured against the air brought down to the surface adiabatically)
            link = sg[-1] * ps / (R * T[-1]) * cp * EXCHANGE            # W m-2 K-1
            heat = link * (Ts - T[-1] * sg[-1] ** (-kappa))
            net_s = sw + lwd - SIGMA_SB * Ts**4 - heat
            # a common time step for the layers (the convective adjustment then conserves
            # energy), as long as the fastest layer allows; the surface relaxes by itself
            capacity = cp * ds * ps / grav                              # J m-2 K-1
            conv = dT * capacity
            conv = conv.at[-1].add(heat)                                # W m-2 into each layer
            response = (8.0 * SIGMA_SB * T**3).at[-1].add(link)
            tau = RELAX * boost * jnp.min(capacity / response)
            Tn = T + jnp.clip(conv / capacity * tau, -STEP_LIMIT, STEP_LIMIT)
            Tsn = Ts + jnp.clip(RELAX * net_s / (4.0 * SIGMA_SB * Ts**3 + link), -STEP_LIMIT, STEP_LIMIT)
            Tn = dry_adjustment(Tn[:, None, None], sigma, dsigma, kappa)[:, 0, 0]
            toa = sw_in - sw_out - olr
            return Tn, Tsn, jnp.stack([toa, net_s, sw, lwd, olr, sw_in, sw_out, heat,
                                       jnp.abs(Tn - T).max()])

        def chunk(T, Ts, boost, ps, S, albedo):
            def body(_, c):
                return one_step(c[0], c[1], boost, ps, S, albedo)
            return jax.lax.fori_loop(0, CHUNK, body, (T, Ts, jnp.zeros(9)))

        _STEPS[skey] = jax.jit(chunk)
    chunk = _STEPS[skey]

    T = jnp.full((nlev,), t_airless) * jnp.asarray(sigma) ** min(kappa, 0.2)
    Ts = jnp.asarray(t_airless)
    boost, err_prev, d, it = 1.0, math.inf, None, 0
    converged = False
    while it < max_iter:
        Tn, Tsn, d = chunk(T, Ts, boost, ps, S, albedo)
        d = np.asarray(d)
        it += CHUNK
        if not np.all(np.isfinite(d)):
            break
        err = abs(d[0]) + abs(d[1]) + d[8]
        if err > err_prev and boost > 1.0:         # too bold: back to the last state, smaller steps
            boost = max(0.5 * boost, 1.0)
            err_prev = math.inf
            continue
        T, Ts, err_prev = Tn, Tsn, err
        boost = min(1.25 * boost, 2000.0)
        if abs(d[0]) < 0.02 and abs(d[1]) < 0.02 and d[8] < 2e-3:
            converged = True
            break
    T, Ts = np.asarray(T, float), float(Ts)
    out = {
        "converged": bool(converged), "iterations": it, "last_change": float(d[8]), "boost": boost,
        "surface_net": float(d[1]),
        "surface_temperature": Ts, "airless_temperature": t_airless,
        "greenhouse": Ts - t_airless, "ground_albedo": albedo,
        "air_temperature": float(T[-1]), "coldest_layer": float(T.min()),
        "mean_air_temperature": float((T * dsigma).sum() / dsigma.sum()),
        "toa_net": float(d[0]), "absorbed_surface": float(d[2]), "back_radiation": float(d[3]),
        "olr": float(d[4]), "light_in": float(d[5]), "light_reflected": float(d[6]),
        "planetary_albedo": float(d[6] / d[5]) if d[5] > 0 else None,
        "surface_heat_flux": float(d[7]),
        "sigma": [float(x) for x in sigma], "temperature": [float(x) for x in T],
        "radiation": "band" if band else "gray", "water_vapour": RELATIVE_HUMIDITY if wet else None,
        "notes": list(notes or []),
    }
    cond = a.get("condensable")
    x = float(a["composition"].get(cond, 0.0)) if cond else 0.0
    if cond and x > 0 and SPECIES[cond].condensable:
        sp = SPECIES[cond]
        frost_s = float(np.asarray(sp.frost_point(x * ps)))
        frost_k = np.asarray(sp.frost_point(x * sigma * ps), float)
        cold = [float(sigma[k]) for k in range(nlev) if T[k] < frost_k[k]]
        out["freeze_out"] = {"gas": cond, "frost_point_surface": frost_s,
                             "margin": Ts - frost_s, "condenses_in_air_at_sigma": cold}
    return out


def _answer(req: dict, data_dir=None) -> dict:
    try:
        return {"id": req.get("id"), "result": column_equilibrium(req["config"], data_dir)}
    except Exception as e:  # noqa: BLE001  (the worker must answer every request)
        return {"id": req.get("id"), "error": f"{type(e).__name__}: {e}"}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--serve":
        print(json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            line = line.strip()
            if line:
                print(json.dumps(_answer(json.loads(line))), flush=True)
        return 0
    cfg = json.load(open(argv[0]))
    print(json.dumps(_answer({"config": cfg.get("config", cfg)}), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
