"""Physics kernel: Z function, hot dielectric tensor, dispersion relation, roots.

Pure numpy/scipy — no deep-learning dependencies. This package is the audit
oracle for the whole project (docs/03 §4, gates G0–G2).
"""

from . import benchmarks, dielectric, dispersion, roots, zfunc
from .dielectric import Species, dielectric as dielectric_tensor, susceptibility
from .dispersion import detD, eps_L, wave_matrix
from .roots import muller, newton, solve
from .zfunc import Z, dZ

__all__ = [
    "Species",
    "Z",
    "dZ",
    "susceptibility",
    "dielectric_tensor",
    "wave_matrix",
    "detD",
    "eps_L",
    "newton",
    "muller",
    "solve",
    "zfunc",
    "dielectric",
    "dispersion",
    "roots",
    "benchmarks",
]
