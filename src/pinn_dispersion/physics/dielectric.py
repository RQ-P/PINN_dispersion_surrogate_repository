"""Hot magnetized Maxwellian dielectric tensor — audit gate G1.

Implements *exactly* the single convention derived in docs/01_数学推导.md §5.1
(SI units):

    Fourier e^{i(k·x−ωt)},  B0 = B0 ẑ (B0 ≥ 0),  Ω_s = q_s B0/m_s (signed),
    v_ts² = 2 k_B T_s/m_s,  λ_s = k⊥² v_ts²/(2 Ω_s²),  ζ_ns = (ω−nΩ_s)/(k∥ v_ts),
    G_n(λ) ≡ e^{−λ} I_n(λ) = scipy.special.ive(n, λ),
    G'_n(λ) = (G_{n−1} + G_{n+1})/2 − G_n.

Components (verified against cold / unmagnetized / Bernstein limits,
Onsager symmetry and Hermiticity in tests/test_g1_dielectric.py):

    ε_xx = 1 + Σ_s (ω_ps²/ω²) Σ_n (n² G_n/λ) ζ_0 Z(ζ_n)
    ε_xy = i Σ_s (ω_ps²/ω²) Σ_n n G'_n ζ_0 Z(ζ_n)
    ε_xz = Σ_s (2ω_ps²/ω²) Σ_n (nΩ_s/(k⊥ v_ts)) G_n · ζ_0[1+ζ_n Z(ζ_n)]
    ε_yz = −i Σ_s (ω_ps²/ω) (k⊥/(Ω_s k∥)) Σ_n G'_n [1+ζ_n Z(ζ_n)]
    ε_zz = 1 + Σ_s (2ω_ps²/ω²) Σ_n G_n · ζ_0 ζ_n [1+ζ_n Z(ζ_n)]
    ε_yy = ε_xx, ε_yx = −ε_xy, ε_zx = ε_xz, ε_zy = ε_yz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import constants as _const
from scipy.special import ive

from .zfunc import Z

EPS0 = float(_const.epsilon_0)
KB = float(_const.Boltzmann)
C_LIGHT = float(_const.c)

# asymptotic threshold for |ζ|; beyond it the algebraic series is used
# (with the Landau exponential term added when it matters).
ZETA_ASYM = 30.0
_ASYM_REL_TOL = 1e-13


@dataclass(frozen=True)
class Species:
    """A plasma species in SI units."""

    q: float  # signed charge [C]
    m: float  # mass [kg]
    n: float  # number density [m^-3]
    T: float  # temperature in energy units k_B T [J]


def _n_max(lam: float) -> int:
    """Bessel-sum truncation (docs/01 §5.2)."""
    return int(np.ceil(lam + 4.0 * np.sqrt(lam + 1.0) + 10.0))


def _zeta_combos(zeta_n, zeta0):
    """Per-harmonic combos appearing in the tensor.

    Returns (Z_n, one_plus, z0_one_plus, z0_zn_one_plus) where
        Z_n        = Z(ζ_n)
        one_plus   = 1 + ζ_n Z(ζ_n)
        z0_one_plus= ζ_0 (1 + ζ_n Z(ζ_n))
        z0_zn_one_plus = ζ_0 ζ_n (1 + ζ_n Z(ζ_n))
    Uses the algebraic asymptotic for |ζ_n| ≥ ZETA_ASYM including the
    Landau term 2i√π e^{−ζ²} for Im ζ < 0 when it is non-negligible.
    """
    z = np.asarray(zeta_n, dtype=np.complex128)
    big = np.abs(z) >= ZETA_ASYM

    Z_n = np.empty_like(z)
    one_plus = np.empty_like(z)

    if np.any(~big):
        Zv = Z(z[~big])
        Z_n[~big] = Zv
        one_plus[~big] = 1.0 + z[~big] * Zv
    if np.any(big):
        zb = z[big]
        inv = 1.0 / zb
        inv2 = inv * inv
        inv4 = inv2 * inv2
        inv6 = inv4 * inv2
        alg = -inv - 0.5 * inv2 * inv - 0.75 * inv4 * inv - 1.875 * inv6 * inv
        Z_n[big] = alg
        one_plus[big] = -0.5 * inv2 - 0.75 * inv4 - 1.875 * inv6
        # Landau exponential term for Im ζ < 0: Z += 2 i √π e^{−ζ²}
        im_neg = zb.imag < 0
        if np.any(im_neg):
            with np.errstate(over="ignore", invalid="ignore"):
                expo = 2j * np.sqrt(np.pi) * np.exp(-(zb[im_neg] ** 2))
            if np.max(np.abs(expo)) > _ASYM_REL_TOL * np.max(np.abs(alg[im_neg]) + 1e-300):
                # exponential matters: recompute those points with the full wofz
                Zv = Z(zb[im_neg])
                Z_n[big][im_neg] = Zv
                one_plus[big][im_neg] = 1.0 + zb[im_neg] * Zv

    z0 = np.asarray(zeta0, dtype=np.complex128)
    return Z_n, one_plus, z0 * one_plus, z0 * z * one_plus


def _unmagnetized_chi(omega, k_perp, k_par, wp2, vt2):
    """Exact susceptibility for B0 = 0 (isotropic Maxwellian), SI.

    ε = ε_T (δ_ij − k̂k̂) + ε_L k̂k̂, with
        ε_T = 1 + (ω_p²/ω²) ζ Z(ζ),
        ε_L = 1 + (1/(k²λ_D²))[1 + ζ Z(ζ)],   ζ = ω/(k v_t).
    """
    k2 = k_perp**2 + k_par**2
    if k2 <= 0.0:
        raise ValueError("k must be nonzero")
    vt = np.sqrt(vt2)
    zeta = omega / (np.sqrt(k2) * vt)
    zz = zeta * Z(zeta)
    chi_T = (wp2 / omega**2) * zz
    chi_L = (2.0 * wp2 / (k2 * vt2)) * (1.0 + zz)
    kx = k_perp / np.sqrt(k2)
    kz = k_par / np.sqrt(k2)
    chi = chi_T * np.eye(3, dtype=np.complex128)
    kk = np.array([[kx * kx, 0.0, kx * kz], [0.0, 0.0, 0.0], [kz * kx, 0.0, kz * kz]])
    return chi + (chi_L - chi_T) * kk


def chi_species(omega, k_perp, k_par, sp: Species, B0: float, n_max=None):
    """Susceptibility χ of one Maxwellian species (3×3 complex ndarray)."""
    wp2 = sp.q**2 * sp.n / (EPS0 * sp.m)
    vt2 = 2.0 * sp.T / sp.m  # T already in energy units (k_B T)
    Om = sp.q * B0 / sp.m  # signed

    if Om == 0.0:
        return _unmagnetized_chi(omega, k_perp, k_par, wp2, vt2)

    lam = (k_perp**2 * vt2) / (2.0 * Om**2)
    nmax = _n_max(lam) if n_max is None else int(n_max)
    ns = np.arange(-nmax, nmax + 1, dtype=np.float64)

    G = ive(ns, lam)  # e^{-λ} I_n(λ)
    Gp = 0.5 * (ive(ns - 1, lam) + ive(ns + 1, lam)) - G  # G'_n(λ)

    if lam == 0.0:
        n2G_over_lam = np.where(np.abs(ns) == 1, 0.5, 0.0)
    else:
        n2G_over_lam = ns * ns * G / lam

    vt = np.sqrt(vt2)
    zeta0 = omega / (k_par * vt) if k_par != 0.0 else np.inf

    if k_par == 0.0:
        # limits ζ_n → ∞:  ζ0 Z(ζ_n) → −ω/(ω−nΩ),
        # ζ0 ζ_n[1+ζ_n Z] → −ω/(2(ω−nΩ)),  ζ0[1+ζ_n Z] → 0
        denom = omega - ns * Om
        zA = -omega / denom
        zB = -0.5 * omega / denom
        zC = np.zeros_like(ns, dtype=np.complex128)
        one_plus = np.zeros_like(ns, dtype=np.complex128)
    else:
        zeta_n = (omega - ns * Om) / (k_par * vt)
        Z_n, one_plus, zC, zB = _zeta_combos(zeta_n, zeta0)
        zA = zeta0 * Z_n

    chi = np.zeros((3, 3), dtype=np.complex128)
    chi[0, 0] = (wp2 / omega**2) * np.sum(n2G_over_lam * zA)
    chi[0, 1] = 1j * (wp2 / omega**2) * np.sum(ns * Gp * zA)
    chi[1, 1] = chi[0, 0]
    chi[1, 0] = -chi[0, 1]

    if k_perp != 0.0 and k_par != 0.0:
        xz = (2.0 * wp2 / omega**2) * np.sum((ns * Om / (k_perp * vt)) * G * zC)
        yz = -1j * (wp2 / omega) * (k_perp / (Om * k_par)) * np.sum(Gp * one_plus)
    else:
        xz = 0.0 + 0.0j
        yz = 0.0 + 0.0j
    chi[0, 2] = xz
    chi[2, 0] = xz
    chi[1, 2] = yz
    chi[2, 1] = -yz

    zz = (2.0 * wp2 / omega**2) * np.sum(G * zB)
    chi[2, 2] = zz
    return chi


def susceptibility(omega, k_perp, k_par, species, B0, n_max=None):
    """Total susceptibility χ = Σ_s χ_s (3×3 complex ndarray)."""
    chi = np.zeros((3, 3), dtype=np.complex128)
    for sp in species:
        chi += chi_species(omega, k_perp, k_par, sp, B0, n_max=n_max)
    return chi


def dielectric(omega, k_perp, k_par, species, B0, n_max=None):
    """Dielectric tensor ε = I + χ."""
    return np.eye(3, dtype=np.complex128) + susceptibility(
        omega, k_perp, k_par, species, B0, n_max=n_max
    )
