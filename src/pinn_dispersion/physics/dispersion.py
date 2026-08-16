"""Dispersion function det D(ω,k) and electrostatic reduction — audit gate G1.

D_ij = n_i n_j − n² δ_ij + ε_ij,  n = c k/ω,  k = (k⊥, 0, k∥).
Electrostatic reduction: ε_L = k̂·ε·k̂.
"""

from __future__ import annotations

import numpy as np

from .dielectric import C_LIGHT, dielectric


def wave_matrix(omega, k_perp, k_par, species, B0, c=C_LIGHT, n_max=None):
    """The 3×3 dispersion matrix D(ω,k) (docs/01 §6)."""
    eps = dielectric(omega, k_perp, k_par, species, B0, n_max=n_max)
    n_perp = c * k_perp / omega
    n_par = c * k_par / omega
    n2 = n_perp**2 + n_par**2
    D = np.empty((3, 3), dtype=np.complex128)
    D[0, 0] = eps[0, 0] - n_par**2
    D[0, 1] = eps[0, 1]
    D[0, 2] = eps[0, 2] + n_perp * n_par
    D[1, 0] = eps[1, 0]
    D[1, 1] = eps[1, 1] - n2
    D[1, 2] = eps[1, 2]
    D[2, 0] = eps[2, 0] + n_perp * n_par
    D[2, 1] = eps[2, 1]
    D[2, 2] = eps[2, 2] - n_perp**2
    return D


def detD(omega, k_perp, k_par, species, B0, c=C_LIGHT, n_max=None):
    """det D(ω,k) — the full hot-plasma dispersion function."""
    D = wave_matrix(omega, k_perp, k_par, species, B0, c=c, n_max=n_max)
    return (
        D[0, 0] * (D[1, 1] * D[2, 2] - D[1, 2] * D[2, 1])
        - D[0, 1] * (D[1, 0] * D[2, 2] - D[1, 2] * D[2, 0])
        + D[0, 2] * (D[1, 0] * D[2, 1] - D[1, 1] * D[2, 0])
    )


def eps_L(omega, k_perp, k_par, species, B0, n_max=None):
    """Electrostatic reduction k̂·ε·k̂ (docs/01 §6)."""
    eps = dielectric(omega, k_perp, k_par, species, B0, n_max=n_max)
    k2 = k_perp**2 + k_par**2
    if k2 <= 0.0:
        raise ValueError("k must be nonzero")
    kx = k_perp / np.sqrt(k2)
    kz = k_par / np.sqrt(k2)
    return kx * kx * eps[0, 0] + 2.0 * kx * kz * eps[0, 2] + kz * kz * eps[2, 2]
