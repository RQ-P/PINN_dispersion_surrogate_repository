"""Direct numerical cross-check of the dielectric tensor (Gate G1).

Computes the susceptibility by *direct quadrature of the raw orbit integral*
— no Bessel expansion, no Z function — for Im ω > 0 (growing mode; the
Landau contour then equals the plain real-axis velocity integrals).

    f1 = (2q/(m vt²)) f0 ∫_{−∞}^0 dτ (E·v'(τ)) e^{i(k·(x'−x) − ωτ)}
    J_i = q n ∫ v_i f1 d³v ,   χ_ij = J_i / (−i ω ε0 E_j)

Quadrature: Gauss–Legendre in (v⊥, φ) and in s (chunked), Gauss–Hermite
in v∥. Used only in tests; accuracy target ~1e-4.
"""

from __future__ import annotations

import numpy as np
from scipy import constants as const

from .dielectric import EPS0, KB, Species


def direct_chi(omega, k_perp, k_par, sp: Species, B0: float,
               n_vperp=18, n_phi=32, n_vpar=22, n_s=400, n_chunks=10,
               vperp_max=5.0, s_fac=8.0):
    """Raw-orbit-integral susceptibility χ (3×3 complex) for one species."""
    omega = complex(omega)
    if omega.imag <= 0.0:
        raise ValueError("direct_chi requires Im ω > 0 (plain real-axis contour)")
    q, m, n0, T = sp.q, sp.m, sp.n, sp.T
    vt2 = 2.0 * T / m  # T already in energy units (k_B T)
    vt = np.sqrt(vt2)
    Om = q * B0 / m  # signed

    # ---- quadrature nodes ----
    xl, wl = np.polynomial.legendre.leggauss(n_vperp)
    vperp = 0.5 * vperp_max * vt * (xl + 1.0)          # (0, vperp_max*vt)
    wperp = wl * (0.5 * vperp_max * vt)

    xp, wp = np.polynomial.legendre.leggauss(n_phi)
    phi = np.pi * (xp + 1.0)                           # (0, 2π)
    wphi = wp * np.pi

    xh, wh = np.polynomial.hermite.hermgauss(n_vpar)
    vpar = vt * xh
    wpar = wh / np.sqrt(np.pi)                         # f0∥ measure

    # 3D grid (v⊥, φ, v∥)
    VP, PH, VZ = np.meshgrid(vperp, phi, vpar, indexing="ij")
    VP = VP.ravel(); PH = PH.ravel(); VZ = VZ.ravel()
    W = (wperp[:, None, None] * wphi[None, :, None] * wpar[None, None, :]).ravel()
    # f0⊥ = 1/(π vt²) e^{−v⊥²/vt²}; Hermite weights already absorb f0∥
    # (the 1/vt of f0∥ cancels against dv∥ = vt du). Jacobian d³v adds VP.
    Wtot = W * (1.0 / (np.pi * vt2)) * np.exp(-(VP**2) / vt2) * VP

    # current weights at τ = 0: v = (v⊥cosφ, −v⊥sinφ, v∥)
    vx0 = VP * np.cos(PH)
    vy0 = -VP * np.sin(PH)
    sin_ph = np.sin(PH)

    s_max = s_fac / omega.imag
    xs, ws = np.polynomial.legendre.leggauss(n_s)

    acc = {ij: 0.0j for ij in ["xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz"]}
    for c in range(n_chunks):
        a, b = c * s_max / n_chunks, (c + 1) * s_max / n_chunks
        s = 0.5 * (b - a) * (xs + 1.0) + a
        ws_c = ws * (0.5 * (b - a))
        # per-chunk grid: (points, n_s)
        SS = s[None, :]
        OmS = Om * SS
        cos_om_s = np.cos(OmS - PH[:, None])   # vx'(τ)
        sin_om_s = np.sin(OmS - PH[:, None])   # vy'(τ)
        phase = np.exp(
            -1j * (k_par * VZ[:, None] - omega) * SS
            + 1j * (k_perp * VP[:, None] / Om) * (np.sin(PH[:, None] - OmS) - sin_ph[:, None])
        )
        pre = (2.0 * q * q * n0 / (m * vt2)) * (Wtot[:, None] * ws_c[None, :])
        F = {"x": VP[:, None] * cos_om_s,
             "y": VP[:, None] * sin_om_s,
             "z": np.broadcast_to(VZ[:, None], VP[:, None].shape)}
        V = {"x": vx0[:, None], "y": vy0[:, None], "z": VZ[:, None]}
        for i in "xyz":
            for j in "xyz":
                acc[i + j] += np.sum(pre * V[i] * F[j] * phase)

    chi = np.empty((3, 3), dtype=np.complex128)
    idx = {"x": 0, "y": 1, "z": 2}
    for i in "xyz":
        for j in "xyz":
            chi[idx[i], idx[j]] = acc[i + j] / (-1j * omega * EPS0)
    return chi
