"""ExoGCM: GPU-capable climate model for rocky exoplanets.

Package layout follows docs/developer-notes.md Only the parts that exist are
imported here; the rest of the model is built milestone by milestone.
"""
import os as _os


def _xla_defaults():
    """XLA compiler settings the model needs, added to XLA_FLAGS before JAX starts its
    backend (so import exogcm before the first JAX computation).

    ``multi_output_fusion`` is switched off: on the GPU that pass merges a reduction (a
    sum over longitudes, say) with a deep element-wise computation that shares its inputs
    (the Kuo scheme: 3000 instructions, 56 outputs) into one reduction kernel, whose code
    generator then expands the shared sub-expressions over and over. Measured on an RTX
    4070 (2026-11-28, docs/developer-notes.md): a tidally locked ocean planet with band
    radiation took 11.9 s per step instead of 25 ms, the Earth at T42 15.1 s instead of 10 ms. Set EXOGCM_NO_XLA_FLAGS=1 to leave
    XLA_FLAGS alone."""
    if _os.environ.get("EXOGCM_NO_XLA_FLAGS"):
        return
    flags = _os.environ.get("XLA_FLAGS", "")
    if "xla_disable_hlo_passes" not in flags:
        _os.environ["XLA_FLAGS"] = (flags + " --xla_disable_hlo_passes=multi_output_fusion").strip()


_xla_defaults()

from exogcm.config import Config, enable_x64  # noqa: E402
from exogcm.params import Params  # noqa: E402
from exogcm.state import State  # noqa: E402

__all__ = ["Config", "Params", "State", "enable_x64"]
__version__ = "0.0.1"
