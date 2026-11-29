# ExoGCM

A 3-D climate model for rocky planets that you drive from your browser: pick a star, build a
planet, mix an atmosphere out of any gases, press Start, and watch winds, clouds, ice caps and
ocean currents form. It runs on an NVIDIA graphics card (fast) or on an ordinary processor
(slower), and it is written in Python with [JAX](https://github.com/jax-ml/jax).

![Winds and ocean currents of an Earth run, on a turning globe](docs/img/globe.webp)

> **Experimental preview (version 0.1 alpha).** The model runs complete climates and its
> parts are tested against known answers, but only two whole climates have been compared with
> other climate models so far (see [Has it been checked?](#has-it-been-checked)). Treat the
> numbers as a first estimate, not as a published result. Bug reports are exactly what this
> preview is for: see [Reporting problems](#reporting-problems).

ExoGCM is a rewrite of the PlaSim / ExoPlaSim climate model (Fortran) for graphics cards,
extended with atmospheres of arbitrary composition, gases that freeze out on the ground (CO2
frost caps), band-by-band radiation from real absorption data, a flowing ocean, sea glaciers,
and a generator of planet terrain.

*Magyarul: [README.hu.md](README.hu.md).*

## Contents

- [What it is, and what it is not](#what-it-is-and-what-it-is-not)
- [Will it run on my computer?](#will-it-run-on-my-computer)
- [Install](#install)
- [Your first run, step by step](#your-first-run-step-by-step)
- [The optional data](#the-optional-data)
- [The presets](#the-presets)
- [Building your own planet](#building-your-own-planet)
- [Looking at the results](#looking-at-the-results)
- [How long does a run take?](#how-long-does-a-run-take)
- [What is in the model](#what-is-in-the-model)
- [What is not in the model](#what-is-not-in-the-model)
- [Has it been checked?](#has-it-been-checked)
- [When something goes wrong](#when-something-goes-wrong)
- [Where your files are](#where-your-files-are)
- [Reporting problems](#reporting-problems)
- [For developers](#for-developers)
- [Credits and license](#credits-and-license)

## What it is, and what it is not

**It is** a general circulation model (GCM): it solves the equations of a moving atmosphere on
the whole sphere, with sunlight, heat radiation, clouds, rain and snow, soil, sea ice and an
ocean. The planet is cut into a grid of 2 048 to 32 768 columns of air, each with 10 or more
layers, and stepped forward in time for years.

**It is not**

- a weather forecast, and not a model of the Earth's climate change: it is far too coarse and
  too simple for that;
- validated against other models beyond two first cases (see
  [Has it been checked?](#has-it-been-checked));
- a model of gas giants, of atmospheres thicker than a few tens of bar, or of planets without
  a solid or liquid surface;
- a chemistry model: the gas mixture you set stays what it is, except for the one gas that
  may freeze out, and water.

## Will it run on my computer?

| Your computer | Does it run? | How |
|---|---|---|
| **Windows 10/11 PC with an NVIDIA card** (RTX 2000 series or newer) | **Yes, at full speed.** Tested on an RTX 4070 (12 GB) and an RTX 3060. | [Road A: Docker](#road-a-windows-or-linux-pc-with-an-nvidia-card-docker) |
| **Linux PC with an NVIDIA card** | Yes, at full speed. Tested only inside Docker and WSL2. | [Road A](#road-a-windows-or-linux-pc-with-an-nvidia-card-docker) or [Road C](#road-c-linux-with-an-nvidia-card-without-docker) |
| **Mac with Apple Silicon** (M1 or newer) | **Yes, on the processor.** Tested on an M1. The simple (gray) radiation is comfortable at the lowest resolution; band radiation is far slower than on a graphics card. | [Road B: Python](#road-b-any-computer-python-only-no-graphics-card-needed) |
| Windows or Linux PC **without** an NVIDIA card | Should run on the processor like the Mac. **Not tested.** | [Road B](#road-b-any-computer-python-only-no-graphics-card-needed) |
| Mac with an Intel processor | **Not tested.** Recent JAX versions may not install there. | [Road B](#road-b-any-computer-python-only-no-graphics-card-needed) |
| AMD or Intel graphics cards | The card is **not used** (JAX has no support for them): the model runs on the processor. | [Road B](#road-b-any-computer-python-only-no-graphics-card-needed) |
| The graphics chip of a Mac (Metal) | **Not used.** JAX's Metal backend lacks what the model needs (complex numbers, double precision). | – |
| NVIDIA card on Windows **without** Docker or WSL2 | **No.** JAX's graphics card version exists for Linux only; Docker Desktop provides that Linux for you. | [Road A](#road-a-windows-or-linux-pc-with-an-nvidia-card-docker) |

What you need besides:

- **Disk:** 0.5 GB for the Python road, about 10 GB for the Docker image (most of it NVIDIA's
  libraries); 0 to 2.2 GB of optional data ([what for](#the-optional-data)).
- **Memory:** 8 GB of RAM is enough. On the graphics card, the two lower resolutions (T21,
  T42) need little memory; the highest (T85) with band radiation was run on a 12 GB card.
  Smaller cards were not tried.
- **Python 3.11 or newer** for the Python road (tested with 3.12). Docker brings its own.
- A browser. Nothing is sent anywhere: the page is served by a program on your own computer.

## Install

> **A simpler start is on the way.** We are working on a one-click starter (download,
> double-click, no terminal) for Windows and Mac. Until it is ready, Docker (Road A) is the
> way to use an NVIDIA card, and Road B runs the model on any processor.

### Road A: Windows or Linux PC with an NVIDIA card (Docker)

This is the road to take with a gaming PC. Docker runs a small Linux inside which the
graphics card version of JAX works; you do not have to install Python.

1. **Update the NVIDIA driver** (the NVIDIA app, or nvidia.com).
2. **Install [Docker Desktop](https://www.docker.com/products/docker-desktop/).** On Windows,
   keep the default "Use WSL 2" setting; restart when it asks. Start Docker Desktop and wait
   until it says it is running.
3. **Check that Docker sees the card.** Open a terminal (Windows: PowerShell) and run

   ```
   docker run --rm --gpus all ubuntu nvidia-smi
   ```

   You should get a table with the name of your card. If you get an error instead, see
   [When something goes wrong](#when-something-goes-wrong).
4. **Get ExoGCM.** With [Git](https://git-scm.com/downloads):

   ```
   git clone https://github.com/gaberun24/exogcm.git
   cd exogcm
   ```

   Without Git: on the GitHub page press **Code → Download ZIP**, unpack it, and open a
   terminal in the unpacked folder.
5. **Build and start it:**

   ```
   docker compose up -d --build
   ```

   The first time this downloads several GB and takes 5 to 15 minutes. Later starts take
   seconds.
6. **Open <http://localhost:8050> in your browser.**

Day to day:

| | |
|---|---|
| stop it | `docker compose down` |
| start it again | `docker compose up -d` |
| see what the server says | `docker compose logs -f` |
| update to the newest version | `git pull`, then `docker compose restart` |
| use another port | Windows PowerShell: `$env:EXOGCM_PORT=8060; docker compose up -d` · Linux: `EXOGCM_PORT=8060 docker compose up -d` |

Your runs, the downloaded data and your own presets are ordinary folders (`runs`, `data`)
inside the `exogcm` folder; they survive updates and rebuilds.

### Road B: any computer, Python only (no graphics card needed)

1. **Install Python 3.11 or newer** if you do not have it
   ([python.org](https://www.python.org/downloads/); on a Mac also `brew install python@3.12`).
   Check with `python3 --version` (Windows: `py --version`).
2. **Get ExoGCM** as in step 4 of Road A, and open a terminal in its folder.
3. **Give it a place of its own and install** (a "virtual environment" keeps it apart from
   your other Python programs):

   macOS and Linux:

   ```
   python3 -m venv .venv
   .venv/bin/pip install -e .
   ```

   Windows (PowerShell):

   ```
   py -m venv .venv
   .venv\Scripts\pip install -e .
   ```

   This downloads about 0.4 GB and takes a minute.
4. **Start it:**

   ```
   .venv/bin/exogcm
   ```

   (Windows: `.venv\Scripts\exogcm`.) The terminal prints the address, the data folder,
   and whether it found a graphics card; your browser opens <http://localhost:8050> by
   itself. Leave the terminal open while you work; stop the program with Ctrl+C.

Update later with `git pull` (the install follows the folder, nothing to reinstall).

### Road C: Linux with an NVIDIA card, without Docker

As Road B, but install the graphics card version of JAX:

```
python3 -m venv .venv
.venv/bin/pip install -e ".[gpu]"
.venv/bin/exogcm
```

The start-up lines must say `computing on: GPU`. This also works inside WSL2 on Windows
(Ubuntu from the Microsoft Store), which is how the model was first developed.

## Your first run, step by step

Nothing needs to be downloaded for this one.

1. On the **Setup** tab, in *Start from a preset*, choose **Earth-like aquaplanet (water
   cycle)** and press **Load preset**. Every field below is filled in.
2. Look at the panel **What to expect** on the right: how much light the planet gets, how
   warm it would be without air, and an estimate of what this air does. This is computed in a
   few seconds, before any run.
3. Press **Start run** (bottom of the right column). The page switches to **Run monitor**.
4. The first thing you see is *compiling*: the model is being translated for your processor
   or graphics card. This takes 10 to 60 seconds, once per kind of planet.
5. Then the curves start to move: mean surface temperature, the energy the planet gains and
   loses, winds, clouds, rain. The 60 days of this preset take about two minutes on a laptop
   processor and well under a minute on a graphics card.
6. Open the **Results** tab: maps of every quantity at every saved time, a slider and a play
   button, and the **Flow** view, where streaks follow the wind and the ocean currents (also
   on a globe you can turn).

Then try **Earth with continents** (it needs the first, 4 MB data set: see below), or go to
the **Planet** tab and make a world of your own.

## The optional data

The model itself is in the box. A few kinds of files are fetched once, when you want what
they are for:

| Data set | Size | What it is for | What happens without it |
|---|---|---|---|
| Earth's continents and mountains | 4 MB | the preset *Earth with continents* | that preset does not start |
| Absorption tables of CO2 and of water vapour | 2 × 389 MB | **band radiation**: the real absorption of the gases, band by band | band radiation does not start for mixtures with these gases; **gray radiation works** |
| Collision-induced absorption | 29 MB | band radiation (dense air also absorbs while molecules collide) | as above |
| Water vapour continuum | 0.1 MB | band radiation with the water cycle | as above |
| Tables of CH4, NH3, CO | 3 × 389 MB | band radiation with these gases in the air | only these gases are affected |
| Hydrogen and helium pairs | 172 MB | band radiation in H2 / He atmospheres | only such atmospheres are affected |

**The easy way:** on the Setup tab, the **Data** card lists every set with a Download button,
and one button fetches everything the built-in presets need (0.8 GB). Progress is shown on
the card; you can keep working meanwhile.

**From the terminal** (Docker: put `docker compose exec exogcm` in front; Road B: use
`.venv/bin/python`):

```
python -m exogcm.fetch            what is there and what is missing
python -m exogcm.fetch basic      everything the built-in presets need (0.8 GB)
python -m exogcm.fetch all        every set (2.2 GB)
```

If something a run needs is missing, the page says exactly which set, and the Start button
stays off until it is there. (A band-radiation run without the table of its gas would
silently compute a transparent atmosphere; the page does not let that happen.)

*Gray or band radiation?* **Gray** treats the air as one absorber of a strength you set by
hand ("longwave optical depth"): fast, good for learning how a circulation works, but the
greenhouse effect is whatever you typed. **Band** computes the absorption of your actual gas
mixture from laboratory and line-list data, band by band: this is what tells you how warm a
given atmosphere really keeps a planet. It costs several times more computing.

## The presets

| Preset | Needs data? | What it shows |
|---|---|---|
| Mars (CO2 freeze-out) | no | A thin CO2 atmosphere that freezes onto the winter pole and comes back in spring: the air pressure of the whole planet breathes with the seasons. Gray radiation. |
| Earth-like, dry | no | The simplest whole planet: jet streams and storms without water. |
| Tidally locked CO2 world (collapse test) | no | One side always faces the star. Does the atmosphere freeze out on the night side? |
| Earth-like aquaplanet (water cycle) | no | A planet covered by ocean: evaporation, clouds, rain belts, sea ice at the poles. |
| Earth with continents | 4 MB | The same with Earth's land, mountains, soil, snow and a simple ocean. |
| Mars with band radiation | CO2 table, CIA | Mars with the real absorption of CO2 instead of a hand-set one. |
| TRAPPIST-1e, THAI Ben 1 | CO2 table, CIA | A dry, tidally locked planet of a red dwarf, set up by the rules of the THAI model comparison (Fauchez et al. 2020). |
| TRAPPIST-1e, THAI Hab 1 | CO2 and H2O tables, CIA, continuum | The same planet covered by ocean: an "eyeball" with open water under the star and ice elsewhere. |
| Held-Suarez (dynamics test) | no | A standard set-up for testing the flow solver alone. |

Presets fill in the form; change anything before you start. **Save as my preset** keeps your
own settings under a name (they appear with a ★); **Load the settings of this run** brings
back the settings of any earlier run.

## Building your own planet

![Terrain following the sliders](docs/img/terrain.gif)

![The Planet tab](docs/img/planet.jpg)

**The Planet tab** makes the body:

- *The body*: choose a mass and how much of it is iron core; the radius, the gravity and the
  escape speed follow for an ordinary rocky planet.
- *Heat from the inside*: from the planet's age (radioactive decay) and, on a tidally locked
  eccentric orbit, from tides. One button sends it to Setup as the geothermal heat flux.
- *Terrain*: sliders for the number of plates, the share of ocean floor, plate speed, worn or
  young mountains, shield volcanoes, craters, river erosion. The heights follow the gravity
  (lower gravity, higher mountains). The map redraws in a few seconds as you move a slider;
  **Save as a surface map**, then **Use in Setup**.

![The Setup tab](docs/img/setup.jpg)

**The Setup tab** makes the rest, top to bottom:

- *Star*: presets (Sun, red and orange dwarfs, TRAPPIST-1) or temperature, size and mass by
  slider. The distance slider sets the light the planet gets and, by Kepler's law, the length
  of its year. A tidally locked planet turns once per year by itself.
- *Atmosphere*: surface pressure, and the gases by sliders that always add up to 100 %.
  A gas can be set to freeze out. Switching on the **water cycle**, or raising a sea on the
  map, brings everything water needs with it (evaporating sea, sea ice, clouds, soil that
  holds water) and tells you so.
- *Surface map*: any saved or imported map with a sea-level slider and a preview on the
  model's grid. You can import a height map of your own (PNG, NPY).
- *Ocean*: a still layer of water, a two-layer ocean moved by the wind, or a flowing ocean
  with currents.
- *What to expect* (right column) is recomputed as you type: light, temperature without air,
  what the air adds, whether the gas you chose can freeze out, whether liquid water is
  possible, and warnings in plain words when settings contradict each other.
- *Resolution*: T21 (64 × 32 columns, about 600 km on an Earth-sized planet), T42, T63, T85
  (256 × 128, about 150 km). Start low: each step up costs about ten times more.

## Looking at the results

![A year of surface temperature](docs/img/seasons.gif)

![The Results tab](docs/img/results.jpg)

![The Flow view: winds and ocean currents](docs/img/flow.jpg)

- **Run monitor**: the running run, its progress and expected end, and curves of the global
  means. A planet is in balance when *net energy at the top* stays near zero and the mean
  temperature stops drifting; with a deep ocean that takes decades of model time.
- **Results**: every run that was ever made. Maps (surface temperature, pressure, winds,
  clouds, rain, snow, ice, ocean currents and more) at every saved time, as a flat map or as
  cross-sections; values under the mouse; K or °C.
- **Flow**: animated streaks of the wind at two heights and of the ocean currents, over any
  map as background, on a flat map or on a globe you can turn.
- **Download** gives the whole run as a zip: `config.json` (the settings), `progress.log`
  (the global means), and `snapshots/*.npz` (the fields as NumPy arrays, readable with
  `numpy.load`).
- **Continue from run** (on Setup) goes on from the saved state of an earlier run, also at a
  higher resolution.

## How long does a run take?

Measured, with everything switched on that the preset has, at the lowest resolution (T21).
The compile step (10 to 60 s) comes on top, once per kind of planet.

| Run | NVIDIA RTX 4070 | Apple M1 (processor) |
|---|---|---|
| Earth-like aquaplanet, 60 days | 40 s | 1.5 min |
| Earth with continents, one year | 1 min | 7 min |
| Mars, one Mars year, gray radiation | 1 min | 6 min |
| Mars, one Mars year, band radiation | 13 min | hours (not measured) |
| TRAPPIST-1e THAI Ben 1, 150 orbits, band radiation | 5.5 min | not measured |
| TRAPPIST-1e THAI Hab 1, 300 orbits, band radiation (to equilibrium: 1500 orbits) | about 15 min (70 min) | not measured |

One step up in resolution (T42) costs roughly ten times more. Two runs at the same time on
one graphics card slow each other down badly: start them one after the other.

## What is in the model

- **Flow**: the primitive equations on the sphere, solved spectrally (as in PlaSim), 10 or
  more layers; resolutions T21 to T85.
- **Air of any composition**: N2, O2, CO2, H2O, CH4, Ar, H2, He, NH3, CO in any mixture; the
  gas constant and heat capacity follow the mixture. One gas may condense and freeze out on
  the ground, taking part of the atmosphere with it (CO2 on Mars).
- **Radiation**: gray (one hand-set absorber), or correlated-k band radiation with ExoMolOP
  absorption tables, HITRAN collision-induced absorption, the MT_CKD water vapour continuum,
  Rayleigh scattering and clouds; the star is a blackbody of the temperature you set.
- **Water cycle**: vapour carried by the wind, evaporation, convective and large-scale rain
  and snow, clouds of droplets and ice crystals that reflect light and trap heat.
- **Surface**: soil in layers, snow, soil water, glaciers; a boundary layer; sea ice; sea
  glaciers (flowing floating ice sheets) for frozen worlds; geothermal heat.
- **Ocean**: a still slab, a two-layer ocean with wind-driven heat transport, or a
  multi-layer shallow-water ocean with currents on its own grid.
- **Maps**: Earth's, imported height maps, or generated terrain (plates, mountain belts,
  volcanoes, craters, rivers).
- **Orbit**: seasons from tilt and eccentricity, or rotation locked to the star.

## What is not in the model

Things a climate scientist would look for and not find. If one of them matters for your
planet, the result is unreliable in that respect.

- The star is a blackbody, not a real stellar spectrum. For red dwarfs this changes how much
  light the air and the ice absorb.
- Clouds are recomputed every step from the humidity; cloud water is not carried by the
  wind, so clouds have no lifetime of their own.
- Ice and snow have one albedo for all colours of light.
- Only one gas can condense besides water, with a fixed share of the air; atmospheres whose
  composition changes strongly from place to place are not modelled.
- No rivers and lakes: rain that the soil cannot hold disappears from the model.
- No vegetation, no chemistry, no dust, no aerosols.
- No absorption data below 100 K, and none for atmospheres above a few tens of bar.
- Terrain: the plates are a snapshot (continents do not drift), there is no isostasy, and
  whether a planet has plate tectonics at all is your choice, not a prediction.
- The quick estimate under *What to expect* is one column of air without clouds, day and
  night or poles: a guide for setting up, not a result.

## Has it been checked?

What has been done:

- **More than 200 automatic tests** of the parts against known answers: conservation of
  mass, water and energy, exact solutions of the flow solver, the port of the ocean against
  the program it was ported from, a restart that continues exactly, and more.
- **Two whole climates against published models**, the THAI cases for TRAPPIST-1e (1 bar of
  N2 with 400 ppm CO2). *Ben 1, the dry planet:* After 150 orbits, in balance, ExoGCM gives a global mean surface temperature of
  214 K, 160 W/m² of outgoing heat radiation and a planetary albedo of 0.28 (with 2 W/m² of
  unexplained imbalance at the top of the atmosphere). The four models of the THAI comparison
  (Turbet et al. 2022, table 4) give 213 to 220 K, 160 to 164 W/m² and 0.27 to 0.30.
  *Hab 1, the ocean planet:* after 1500 orbits from the prescribed 300 K start, with the mean
  temperature changing by less than 0.1 K per hundred orbits, ExoGCM gives 241 K and a
  planetary albedo of 0.25, with open water on 14 % of the globe under the star; the four
  models give 232 to 246 K and 0.22 to 0.28 (Sergeev et al. 2022, table 4).
- Earth with continents gives the right patterns (trade winds, jet streams, rain belts, snow
  and sea ice in the right places), but with gray radiation it is about 13 K too cold and has
  too much sea ice.
- Mars reproduces the seasonal breathing of the CO2 atmosphere.

What has **not** been done: more than these global means (maps, day and night sides, clouds,
circulation), the CO2-dominated THAI cases (Ben 2, Hab 2), the Earth with band radiation
against observations, of whole climates with ExoPlaSim, or of the flow solver
with published Held-Suarez statistics. Until then, numbers from this model are estimates.

## When something goes wrong

**"Cannot listen on port 8050"** – another copy is running, or another program uses the
port. Start with `exogcm --port 8060` (Docker: see the table in Road A).

**The page says "server not reachable"** – the program in the terminal has stopped. Start it
again; your runs are on disk and still there. A run that was in progress can be taken up from
its last saved state with *Continue from run*.

**Nothing moves for a minute after Start** – that is the compile step (the monitor says
*compiling* and counts the seconds). Above three minutes something is wrong: report it.

**The start-up lines say "computing on: CPU" although I have an NVIDIA card** – on Windows
the card is reached only through Docker (Road A) or WSL2 (Road C). In Docker, run the check of
step 3; if that fails, update the NVIDIA driver and Docker Desktop, and make sure Docker
Desktop uses the WSL 2 engine (Settings → General).

**"could not select device driver … with capabilities: [[gpu]]"** (Linux) – install the
[NVIDIA container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
and restart Docker.

**A run fails at once with "out of memory"** – lower the resolution, or close other programs
that use the graphics card (games, image generators). Band radiation at T85 needs about
12 GB.

**A run fails with NaN after a while** – the model blew up: winds or temperatures left the
range it can handle. This happens with extreme settings (very thin or very thick air, very
strong light). Try more *steps per day* (Run → Advanced), and tell us the settings.

**The Start button is grey** – the list next to it says why: a setting is impossible, or a
data set is missing (the Data card has the button for it).

**The first build in Docker stops with an error about space or memory** – the image needs
about 10 GB of disk, and Docker Desktop a few GB of memory (Settings → Resources).

**My planet does something strange** – look at *What to expect* first: most surprises are
there in words (no sea to evaporate from, a gas that freezes out, water without sea ice).

## Where your files are

In the `exogcm` folder you cloned (if you installed the package without cloning: in a
folder `exogcm` in your home directory; the environment variable `EXOGCM_HOME` moves
it):

```
data/ktables, data/cia, data/mtckd     the downloaded absorption data
data/maps                              Earth's maps, imported and generated maps (*.npz)
data/presets                           your own presets (*.json, plain text)
runs/<date-time>_<name>/               one folder per run: config.json, progress.log, snapshots/
cache/                                 compiled programs (Docker; safe to delete)
```

To move everything to another computer, copy `data` and `runs`. To start clean, delete them.

## Reporting problems

Open an issue at <https://github.com/gaberun24/exogcm/issues> and include:

1. what you did and what you expected;
2. your computer (operating system, graphics card or processor) and which road you installed
   by;
3. the run's **`config.json`** and the end of its **`progress.log`** (both are in the run's
   folder, and in the zip of the Download button). With these two files the run can be
   repeated exactly.

Results that look physically wrong are as welcome as crashes: say what you expected and why.

## For developers

```
.venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest -q
```

The whole suite takes about 7 minutes on a graphics card and longer on a processor; tests
that need the downloaded data or a graphics card skip themselves when it is not there. The
layout of the code and the lessons learned on the way (graphics card compile traps, the
humidity transport at the poles) are in [docs/developer-notes.md](docs/developer-notes.md).
`tools/` holds small scripts used during development (figures, timing, importing a map from
the command line, and `remote.sh` for driving a Docker PC from another computer over SSH).

Without the browser, a run is a few lines of Python:

```python
import jax
jax.config.update("jax_enable_x64", True)       # the model's default precision

from exogcm.io.output import simulate
from exogcm.planets.builder import build, preset

cfg = preset("Earth-like aquaplanet (water cycle)")
cfg["run"]["duration_days"] = 10
dycore, physics, state, steps_per_output, n_outputs = build(cfg)
dt = dycore.settings.timestep
simulate(dycore, state, physics, duration=n_outputs * steps_per_output * dt,
         output_every=steps_per_output * dt, out_dir="runs/my_first_run")
```

## Credits and license

ExoGCM is a derivative work of these models, and follows their dynamical core, grid
conventions and many of their physical parameterizations:

- **ExoPlaSim** – Adiv Paradise and contributors. <https://github.com/alphaparrot/ExoPlaSim>.
  Paradise, A., Macdonald, E., Menou, K., Lee, C., Fan, B. (2022): *ExoPlaSim: Extending the
  Planet Simulator for exoplanets.* MNRAS 511, 3272.
- **PlaSim (Planet Simulator)** – Frank Lunkeit, Edilbert Kirk, Klaus Fraedrich and
  colleagues, Meteorological Institute, University of Hamburg. Fraedrich, K., Jansen, H.,
  Kirk, E., Luksch, U., Lunkeit, F. (2005): *The Planet Simulator: Towards a user friendly
  model.* Meteorologische Zeitschrift 14, 299–304.

Data that the model downloads, and what to cite when you publish results made with them:

- **ExoMolOP** absorption tables: Chubb et al. (2021), A&A 646, A21; CC BY-SA 4.0.
- **HITRAN** collision-induced absorption: Karman et al. (2019), Icarus 328, 160, and updates.
- **MT_CKD** water vapour continuum: Mlawer et al. (2012), Phil. Trans. R. Soc. A 370, 2520;
  free for scientific and research use (AER).
- **THAI** protocol and results for the TRAPPIST-1e presets: Fauchez et al. (2020), Geosci.
  Model Dev. 13, 707; Turbet et al. (2022) and Sergeev et al. (2022), Planet. Sci. J. 3.
- Terrain: the plate method follows Cortial et al. (2019), *Procedural Tectonic Planets*;
  river erosion Braun and Willett (2013); the radius of a rocky planet Zeng, Sasselov and
  Jacobsen (2016); star types from E. Mamajek's table of mean dwarf stars.

Written by Gábor Hájas with Claude (Anthropic) as coding assistant. The multi-layer ocean and
the terrain library are his earlier programs, ported or included here.

**License: GPL-2.0**, as a derivative of PlaSim / ExoPlaSim. See [LICENSE](LICENSE).
