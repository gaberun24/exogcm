"""Where ExoGCM keeps what is not code: downloaded data, surface maps, your own presets,
and the outputs of the runs.

``home()`` is, in this order: the folder named by the environment variable EXOGCM_HOME;
the repository checkout, when the package runs from one (``pip install -e .``, Docker);
otherwise the folder ``exogcm`` in the user's home directory.

    <home>/data/ktables     absorption tables of the gases        (python -m exogcm.fetch)
    <home>/data/cia         collision-induced absorption
    <home>/data/mtckd       water vapour continuum
    <home>/data/maps        surface maps (Earth's from PlaSim, imported and generated ones)
    <home>/data/presets     your own presets (*.json), saved from the GUI
    <home>/runs             run outputs of the GUI

EXOGCM_DATA and EXOGCM_RUNS name the two folders separately.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]      # the folder that holds exogcm/


def home() -> Path:
    env = os.environ.get("EXOGCM_HOME")
    if env:
        return Path(env).expanduser()
    if (PACKAGE_ROOT / "pyproject.toml").exists():        # a checkout of the repository
        return PACKAGE_ROOT
    return Path.home() / "exogcm"


def data_dir() -> Path:
    env = os.environ.get("EXOGCM_DATA")
    return Path(env).expanduser() if env else home() / "data"


def runs_dir() -> Path:
    env = os.environ.get("EXOGCM_RUNS")
    return Path(env).expanduser() if env else home() / "runs"
