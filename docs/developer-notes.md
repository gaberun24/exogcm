# Developer notes

How the code is laid out, the design decisions that are referred to from the source, and the
traps that cost the most time. For installing and using the model see the [README](../README.md).

## Layout

```
exogcm/
  config.py, params.py, state.py   what is fixed for a run, what may differ per planet, the prognostic fields
  species.py                       the gases: molar mass, heat capacity, saturation curves, latent heats
  grid/                            Gaussian grid, spherical harmonic transforms (triangular truncation)
  dycore/                          primitive equations, semi-implicit leapfrog, diffusion, the humidity tracer
  physics/                         radiation (gray), surface fluxes, boundary layer, convection, clouds, rain,
                                   soil and snow, sea ice, sea glaciers, the oceans, condensation of the main gas
  radiation/                       band (correlated-k) radiation: tables, continuum, cloud optics, the solver
  planets/                         configuration -> model (builder.py), surface maps, terrain, interior heat
  io/                              output, checkpoint and restart (also to another resolution)
  gui/                             the HTTP server (server.py), one process per run (runner.py), the page (static/)
  estimate.py                      one-column radiative-convective estimate shown before a run
  fetch.py, paths.py               the downloadable data, and where files live
tests/                             pytest; GPU and data tests skip themselves where these are missing
tools/                             development scripts
```

A run is a separate Python process (`python -m exogcm.gui.runner <run folder>`): the GUI
server only writes `config.json`, starts the process and reads what it writes
(`status.json`, `progress.log`, `snapshots/`). New runs therefore always use the code on
disk; only changes to `server.py` need a server restart. The page (`static/index.html`) is
read on every load.

## Design decisions

- **Config, Params, State.** `Config` (resolution, levels) is fixed at compile time and shared
  by all planets of a batch. `Params` (radius, gravity, rotation, gas constants) are data and
  may differ per planet. `State` holds the prognostic fields in spectral space.
- **Double precision** by default: validation runs and the conservation tests need it. Single
  precision works for the dry core and is about twice as fast on a processor.
- **Composition-general thermodynamics.** The gas constant and the heat capacity come from the
  mixture (`species.Mixture`), not from constants for air. They are uniform in space: an
  atmosphere whose composition changes strongly from place to place (a non-dilute
  condensable) is not modelled exactly.
- **Variable atmospheric mass.** The surface pressure is a prognostic field that the physics
  may change: when the main gas freezes onto the ground, the column loses that mass
  (`physics/mass_exchange.py`), and the global mean pressure follows the seasons.
- **Condensation of one gas** (`physics/condensation.py`): where the surface or a layer is
  colder than the frost point at the partial pressure of the gas, it condenses until the
  latent heat brings the temperature back to the frost point; frost on the ground has its own
  albedo and sublimates when warmed.
- **Radiation in stages.** Gray radiation (one hand-set optical depth) is always available.
  Band radiation mixes the k-tables of the gases by random overlap once at set-up; with a
  water cycle the mixture is precomputed on a grid of vapour amounts so that the model's own
  humidity sets the water absorption.
- **Humidity on the grid.** Water vapour is carried in grid-point space by three conservative
  one-dimensional remaps (north-south, east-west, vertical), not spectrally: spectral
  transport of a field that jumps between 0 and saturation rings, and the clouds diagnosed
  from it flicker from one grid point to the next.

## Traps

### Compile time: unrolled Python loops

JAX hands a Python `for` loop to the compiler as one copy of the loop body per pass. The
compile time of XLA grows faster than linearly with the size of the graph: a dry convection
written as 20 passes over 9 layer pairs, three start-up half steps and the ocean's substeps
made the full Earth compile for more than 13 minutes. As `lax.fori_loop` / `lax.scan` the
same model compiles in 15 seconds, and the loops cost 10 to 30 microseconds per pass.

**Rule:** over levels, passes and substeps use `lax.scan` or `lax.fori_loop` whenever the
body is large or the count is more than a few dozen.

### Step time: a pathological fused kernel on the graphics card

On the GPU, XLA merges operations into large kernels. Its `multi_output_fusion` pass put the
whole moist convection scheme (3000 instructions, 56 outputs, each level computed from the
one below) into one kernel together with a neighbouring sum over longitudes; the code
generator of that reduction kernel then expanded the shared sub-expressions again at every
use. The numbers stayed right, only the time went: 15 s per step for the Earth at T42 instead
of 10 ms, 12 s instead of 25 ms for a tidally locked ocean planet with band radiation, while
the Earth at T21 was unaffected. Whether XLA fuses depends on a cost estimate, so switching
off almost any physics component "cured" it.

How it was found: the time of single steps against a `lax.scan`;
`jax.profiler.trace(dir, create_perfetto_trace=True)` and the trace summed by kernel name
(one kernel had 99.9 % of the time); then `XLA_FLAGS=--xla_dump_to=... --xla_dump_hlo_as_text`
and the body of that fusion in the optimised HLO.

Both remedies are in: `exogcm/__init__.py` appends
`--xla_disable_hlo_passes=multi_output_fusion` to `XLA_FLAGS` (opt out with
`EXOGCM_NO_XLA_FLAGS=1`; the package must be imported before JAX computes anything), and
`physics/planet_physics.py` puts `jax.lax.optimization_barrier` between the physics
components. `tests/test_gpu_speed.py` fails if a step of the main set-ups takes more than
500 ms on a graphics card.

Also worth knowing: the GPU is not bitwise deterministic (the same program twice differs by
about 1e-12 after a day), so the restart test compares the saved state bitwise and the
continued run to 1e-9; and two processes on one card slow each other by an order of
magnitude, so measure on an empty card.

### Humidity transport at the poles

Flow across a pole is, in the polar row of the grid, a large east-west divergence cancelled
by an equally large north-south convergence. In a transport split into one-dimensional steps
the two did not cancel exactly, the layers of a column drifted apart in mass, and putting
them back on the model levels became a spurious vertical motion: the polar rows of a cold
planet got two to three times the snowfall of their neighbours. The cure
(`dycore/tracer.py`): the north-south step goes first, it carries the flux `v cos(lat) dt`
rather than a swept area, and after the horizontal steps the air mass of a polar row is
levelled along the row by a small conservative east-west shift, the water going with the
air. Averaging the whole row instead also cures the snow but smears the humidity along the
row. Tests: `tests/test_tracer.py`.

### Radiation that is not computed every step

Band radiation is more than half of a step. With `atmosphere.radiation_every_hours` it is
computed that often and its heating rates and fluxes are held in between, while the
surface's own emission still follows its temperature every step. This is safe where the star
does not move in the sky meanwhile (tidally locked planets, or steps much shorter than the
day); the model warns at start how many degrees the star moves between two radiation steps.

### Data units

ExoMolOP k-tables (petitRADTRANS HDF5 format): `kcoeff` in cm2 per molecule, pressures in
bar, band edges in wavenumbers; they are converted to m2/kg and regridded to the model's
bands on a common pressure-temperature grid at set-up. The tables start at 100 K: colder
layers use the 100 K values. HITRAN CIA files hold binary absorption coefficients in
cm5 per molecule squared.

## Testing

`python -m pytest -q` runs everything. On a machine without the data or without a graphics
card the tests that need them are skipped (the reasons are printed with `-rs`). Two tests
compare the ocean with the numpy program it was ported from; they run when
`EXOGCM_OCEAN_CORE` names the folder of that program.
