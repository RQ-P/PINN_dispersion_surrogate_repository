"""Fried–Conte plasma dispersion function Z(ζ) — audit gate G0.

Convention (docs/01_数学推导.md §3):

    Z(ζ) = π^{-1/2} ∫_C e^{-t²}/(t−ζ) dt = i√π · w(ζ)

where w is the Faddeeva function and C is the Landau contour
(pole passed *below* for Im ζ ≤ 0 under the e^{i(k·x−ωt)} convention).

Numerics: scipy.special.wofz (SciPy ≥ 1.15). Fallback to the erfc route.
"""

from __future__ import annotations

import numpy as np

_SQRT_PI = float(np.sqrt(np.pi))

try:
    from scipy.special import wofz as _wofz  # type: ignore[attr-defined]
    _HAVE_WOFZ = True
except ImportError:  # pragma: no cover - very old scipy
    from scipy.special import erfc as _erfc
    _HAVE_WOFZ = False


def Z(zeta):
    """Plasma dispersion function for real or complex ``zeta`` (array-safe)."""
    z = np.asarray(zeta)
    if not np.iscomplexobj(z):
        z = z.astype(np.complex128)
    if _HAVE_WOFZ:
        with np.errstate(over="ignore", invalid="ignore"):
            w = np.nan_to_num(_wofz(z), nan=0.0, posinf=1e100, neginf=-1e100)
        # guard: 1j·inf would give NaN (0·inf) in the real part
        return 1j * _SQRT_PI * w
    # Fallback: w(z) = exp(-z²) erfc(-i z); loses accuracy for Im z << 0.
    with np.errstate(over="ignore", invalid="ignore"):
        w = np.nan_to_num(np.exp(-z * z) * _erfc(-1j * z),
                          nan=0.0, posinf=1e100, neginf=-1e100)
    return 1j * _SQRT_PI * w


def dZ(zeta):
    """dZ/dζ = −2[1 + ζ Z(ζ)] (Fried & Conte)."""
    z = np.asarray(zeta, dtype=np.complex128)
    return -2.0 * (1.0 + z * Z(z))


def Z_asymptotic(zeta, n_terms=4):
    """Algebraic asymptotic part of Z for |ζ| → ∞ (Im ζ ≥ 0 sense).

    Z(ζ) ~ −1/ζ − 1/(2ζ³) − 3/(4ζ⁵) − 15/(8ζ⁷) − …
    plus 2i√π e^{−ζ²} when Im ζ < 0 (the Landau term), which the caller
    must add separately when non-negligible.
    """
    z = np.asarray(zeta, dtype=np.complex128)
    inv = 1.0 / z
    inv2 = inv * inv
    s = np.zeros_like(z)
    # coefficients of the asymptotic series: −(2k−1)!!/2^k · ζ^{-(2k+1)}?  Use explicit recursion:
    # term_k = −a_k ζ^{−(2k+1)}, a_0=1, a_1=1/2, a_2=3/4, a_3=15/8
    p = inv
    coef = 1.0
    for k in range(n_terms):
        s -= coef * p
        p = p * inv2
        coef = coef * (2 * k + 1) / 2.0
    return s
