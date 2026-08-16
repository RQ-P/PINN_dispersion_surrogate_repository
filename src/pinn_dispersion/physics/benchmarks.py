"""Benchmark dispersion functions and reference tables — audit gates G1/G2.

All functions work in *normalized* units (ω in units of ω_p, k in units of
k λ_D or k ρ as documented) for the electrostatic benchmarks, and in SI for
the tensor benchmarks.
"""

from __future__ import annotations

import numpy as np

from .zfunc import Z


def landau_D(omega, k_lamd):
    """Unmagnetized electrostatic dispersion function, normalized units.

    D_L(ω) = 1 + (k²λ_D²)^{-1} [1 + ζ Z(ζ)],  ζ = ω/(√2 k λ_D),
    with ω in units of ω_p (docs/01 §4.1).
    """
    k_lamd = float(k_lamd)
    omega = complex(omega)
    zeta = omega / (np.sqrt(2.0) * k_lamd)
    A = 1.0 / (k_lamd**2)
    return 1.0 + A * (1.0 + zeta * Z(zeta))


def landau_initial_guess(k_lamd):
    """Cold-limit + weak-damping asymptotic initial guess (docs/01 §4.1)."""
    k_lamd = float(k_lamd)
    wr = 1.0 + 1.5 * k_lamd**2
    g = -np.sqrt(np.pi / 8.0) / k_lamd**3 * np.exp(-1.0 / (2.0 * k_lamd**2) - 1.5)
    return wr + 1j * g


# Classical Fried–Conte anchor values (literature precision ~2-3 digits);
# used only as a coarse cross-check in G2, never as ground truth.
LITERATURE_LANDAU_ROOTS = {
    0.3: (1.1598, -0.01262),
    0.5: (1.4156, -0.15336),
}


def cold_electrostatic_root(k_lamd):
    """Cold (fluid) electrostatic root ω = sqrt(1 + 3 k²λ_D²) ω_p."""
    return np.sqrt(1.0 + 3.0 * float(k_lamd) ** 2)


def cold_em_root(k_c_over_wp):
    """Cold unmagnetized EM root ω = sqrt(ω_p² + c²k²), ω in units ω_p."""
    return np.sqrt(1.0 + float(k_c_over_wp) ** 2)
