"""Gate G2 — root finder against benchmark dispersion functions."""

import numpy as np
from scipy import constants as const

from pinn_dispersion.physics.benchmarks import (
    LITERATURE_LANDAU_ROOTS,
    cold_electrostatic_root,
    landau_D,
    landau_initial_guess,
)
from pinn_dispersion.physics.dielectric import Species
from pinn_dispersion.physics.dispersion import detD, eps_L
from pinn_dispersion.physics.roots import muller, newton

E = float(const.e)
ME = float(const.m_e)
N0 = 1.0e18
WP2 = N0 * E**2 / (const.epsilon_0 * ME)
WP = float(np.sqrt(WP2))


def test_fried_conte_anchor_roots():
    for kld, (wr_lit, g_lit) in LITERATURE_LANDAU_ROOTS.items():
        w, ok, _ = newton(lambda om: landau_D(om, kld), landau_initial_guess(kld))
        assert ok, kld
        assert abs(landau_D(w, kld)) < 1e-12, kld
        assert abs(w.real - wr_lit) / wr_lit < 1e-2, kld
        assert abs(w.imag - g_lit) / abs(g_lit) < 1e-2, kld


def test_landau_weak_damping_limit():
    kld = 0.1
    w, ok, _ = newton(lambda om: landau_D(om, kld), landau_initial_guess(kld))
    assert ok
    wa = cold_electrostatic_root(kld)
    assert abs(w.real - wa) / wa < 1e-3
    assert w.imag < 0  # damping


def test_cold_unmagnetized_em_root():
    sp = Species(q=-E, m=ME, n=N0, T=1.0e-30)
    k = 1.0 * WP / const.c  # kc/ωp = 1 → ω = √2 ωp
    w0 = np.sqrt(2.0) * WP
    # T→0 makes dD/dω pathologically small (finite-difference noise);
    # use the derivative-free Müller method with three nearby guesses.
    w, ok, _ = muller(
        lambda om: detD(om, 0.0, k, [sp], 0.0),
        w0, w0 * (1.0 + 1e-3j), w0 * (1.0 - 1e-3j),
        tol=1e-13,
    )
    assert ok
    assert abs(detD(w, 0.0, k, [sp], 0.0)) < 1e-10
    assert abs(w.real - w0) / w0 < 1e-8
    assert abs(w.imag) / w0 < 1e-8


def test_bernstein_perpendicular_root():
    """First Bernstein band (|Ω| < ω < 2|Ω|) at λ = 1, k∥ = 0."""
    T = 1.0e-19  # energy units k_B T
    sp = Species(q=-E, m=ME, n=N0, T=T)
    vt2 = 2.0 * T / ME
    Om = abs(E * 0.1 / ME)  # |Ω_e|
    kp = np.sqrt(2.0 * Om**2) / np.sqrt(vt2)  # λ = 1
    w0 = 1.55 * Om
    w, ok, _ = newton(lambda om: eps_L(om, kp, 0.0, [sp], 0.1), w0)
    assert ok
    assert abs(eps_L(w, kp, 0.0, [sp], 0.1)) < 1e-12
    assert Om < w.real < 2.0 * Om
    assert abs(w.imag) / w.real < 1e-6  # perpendicular roots are undamped
