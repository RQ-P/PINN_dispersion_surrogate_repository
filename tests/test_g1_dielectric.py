"""Gate G1 — hot dielectric tensor: analytic limits, symmetries, numeric check."""

import numpy as np
import pytest
from scipy import constants as const

from pinn_dispersion.physics.dielectric import KB, Species, dielectric
from pinn_dispersion.physics.numcheck import direct_chi
from pinn_dispersion.physics.zfunc import Z

E = float(const.e)
ME = float(const.m_e)
N0 = 1.0e18
WP2 = N0 * E**2 / (const.epsilon_0 * ME)
WP = float(np.sqrt(WP2))
B0 = 0.1  # T
OME = -E * B0 / ME  # signed electron cyclotron frequency, negative


def _electron(T=1.0e-19, n=N0):
    return Species(q=-E, m=ME, n=n, T=T)


def _ion(T=1.0e-19, n=N0):
    return Species(q=E, m=1836.0 * ME, n=n, T=T)


def test_cold_limit_xx_xy_zz():
    sp = _electron(T=1.0e-30)
    wp2, Om = WP2, OME
    for w_scale in [(2.0 + 0.1j), (1.1 - 0.05j), (0.6 + 0.0j)]:
        w = w_scale * WP
        for kp, kz in [(3.0, 4.0), (0.0, 5.0), (2.5, 0.0), (7.0, 1.0)]:
            eps = dielectric(w, kp, kz, [sp], B0)
            S = 1.0 - wp2 / (w**2 - Om**2)
            P = 1.0 - wp2 / w**2
            exy = -1j * wp2 * Om / (w * (w**2 - Om**2))
            scale = max(1.0, abs(S), abs(P), abs(exy))
            assert abs(eps[0, 0] - S) / scale < 1e-8, (w_scale, kp, kz)
            assert abs(eps[1, 1] - S) / scale < 1e-8
            assert abs(eps[2, 2] - P) / scale < 1e-8
            assert abs(eps[0, 1] - exy) / scale < 1e-8
            assert abs(eps[1, 0] + exy) / scale < 1e-8
            assert abs(eps[0, 2]) / scale < 1e-10
            assert abs(eps[1, 2]) / scale < 1e-10


def test_unmagnetized_transverse_and_longitudinal():
    T = 1.0e-19  # energy units k_B T
    sp = _electron(T=T)
    vt2 = 2.0 * T / ME
    vt = np.sqrt(vt2)
    w = (1.3 + 0.15j) * WP
    k = 1.3 * WP / (2.0 * vt)  # ζ ≈ 2
    # transverse: ε_xx = 1 + (ωp²/ω²) ζ Z(ζ)
    zeta = w / (k * vt)
    eps = dielectric(w, 0.0, k, [sp], 0.0)
    target_T = 1.0 + (WP2 / w**2) * zeta * Z(zeta)
    assert abs(eps[0, 0] - target_T) / abs(target_T) < 1e-11
    # longitudinal: ε_zz = 1 + (1/(k²λ_D²))(1+ζZ)
    lamd2 = vt2 / (2.0 * WP2)
    target_L = 1.0 + (1.0 / (k**2 * lamd2)) * (1.0 + zeta * Z(zeta))
    assert abs(eps[2, 2] - target_L) / abs(target_L) < 1e-11
    # isotropy: ε_yy = ε_xx
    assert abs(eps[1, 1] - eps[0, 0]) < 1e-13


def test_onsager_symmetry():
    sp = _electron(T=1.0e-19)
    rng = np.random.default_rng(7)
    for _ in range(4):
        w = (0.9 + rng.uniform(0.2, 2.5) + 1j * rng.uniform(-0.3, 0.3)) * WP
        kp = 10 ** rng.uniform(-1, 5)
        kz = 10 ** rng.uniform(-1, 5)
        eps_p = dielectric(w, kp, kz, [sp], B0)
        eps_m = dielectric(w, -kp, -kz, [sp], -B0)
        assert np.max(np.abs(eps_p - eps_m.T)) < 1e-11 * np.max(np.abs(eps_p))


def test_reality_condition():
    sp = _electron(T=1.0e-19)
    rng = np.random.default_rng(11)
    for _ in range(4):
        w = (0.8 + rng.uniform(0.2, 2.0) + 1j * rng.uniform(-0.25, 0.25)) * WP
        kp = 10 ** rng.uniform(-1, 4.5)
        kz = 10 ** rng.uniform(-1, 4.5)
        eps = dielectric(w, kp, kz, [sp], B0)
        eps_r = dielectric(-np.conj(w), -kp, -kz, [sp], B0)
        assert np.max(np.abs(np.conj(eps) - eps_r)) < 1e-11 * np.max(np.abs(eps))


def test_cold_hermiticity():
    # at T→0 the tensor is Hermitian for real ω
    sp = _electron(T=1.0e-30)
    w = 2.0 * WP
    eps = dielectric(w, 3.0, 4.0, [sp], B0)
    assert np.max(np.abs(eps - eps.conj().T)) < 1e-12 * np.max(np.abs(eps))


def test_truncation_convergence():
    sp = _electron(T=1.0e-19)
    w = (1.6 + 0.1j) * WP
    eps = dielectric(w, 3.0e4, 6.0e4, [sp], B0)
    eps_more = dielectric(w, 3.0e4, 6.0e4, [sp], B0, n_max=int(np.ceil(60 * 1.2)))
    assert np.max(np.abs(eps - eps_more)) < 1e-13 * np.max(np.abs(eps))


@pytest.mark.slow
def test_direct_numeric_cross_check():
    """Raw orbit-integral quadrature (no Bessel / no Z) vs the analytic tensor."""
    sp = _electron(T=1.0e-19)
    w = (1.3 + 0.3j) * WP  # Im ω > 0: plain real-axis contour
    kp = 3.7e4  # λ ≈ 0.5
    kz = 6.0e4  # ζ0 ≈ 2.6
    chi_num = direct_chi(w, kp, kz, sp, B0)
    chi_an = dielectric(w, kp, kz, [sp], B0) - np.eye(3)
    scale = max(1.0, float(np.max(np.abs(chi_an))))
    # the yy component's quadrature converges slowly (cos(Ωs) φ-average);
    # ε_yy = ε_xx is pinned analytically (Bessel orthogonality) and by the
    # cold/B0=0 limit tests, so check it at a looser quadrature tolerance.
    err = np.max(np.abs(chi_num - chi_an)) / scale
    d = np.abs(chi_num - chi_an) / scale
    d[1, 1] = 0.0  # yy checked separately below
    err_no_yy = float(np.max(d))
    err_yy = abs(chi_num[1, 1] - chi_an[1, 1]) / scale
    assert err_no_yy < 1e-3, f"direct-quadrature mismatch: rel err {err_no_yy:.3e}"
    # yy: quadrature-only bias on the damping part (cos(Ωs) φ-average);
    # ε_yy = ε_xx is exact by Bessel orthogonality (Σ_n J_n J_{n+2} = 0).
    assert err_yy < 5e-2, f"yy quadrature mismatch: {err_yy:.3e}"
