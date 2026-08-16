"""Diagnose the magnetized electrostatic root structure vs k_perp for fixed k_par."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from scipy import constants as const

from pinn_dispersion.physics.benchmarks import landau_D
from pinn_dispersion.physics.dielectric import Species
from pinn_dispersion.physics.dispersion import eps_L
from pinn_dispersion.physics.roots import newton

E = float(const.e)
ME = float(const.m_e)
MI = 1836.0 * ME
N0 = 1.0e18
TE = 1.0e-19
WP2 = N0 * E**2 / (const.epsilon_0 * ME)
WP = float(np.sqrt(WP2))
WCE = WP / 3.0
B0 = ME * WCE / E
RHO_E = np.sqrt(TE / ME) / WCE
SP = [Species(q=-E, m=ME, n=N0, T=TE), Species(q=E, m=MI, n=N0, T=TE)]

kz_t = 0.6
kld = kz_t * (WP / WCE)
w_um, _, _ = newton(lambda w: landau_D(w, kld), 1.0 + 1.5 * kld**2 - 0.05j)
print(f"k_par rho_e = {kz_t}  (k lam_De = {kld:.2f}): unmagnetized Langmuir root = {w_um}")

w_prev = w_um * WP
for kp_t in [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5]:
    kp, kz = kp_t / RHO_E, kz_t / RHO_E
    w, ok, _ = newton(lambda w: eps_L(w, kp, kz, SP, B0), w_prev)
    print(f"  k_perp rho_e={kp_t:5.2f}: continuation root w/w_pe = {w/WP:.4f} {w.imag/WP:+.4f}i  ok={ok}")
    w_prev = w

# also probe the upper-hybrid root explicitly
for kp_t in [0.1, 0.3, 0.5]:
    kp, kz = kp_t / RHO_E, kz_t / RHO_E
    w, ok, _ = newton(lambda w: eps_L(w, kp, kz, SP, B0), 1.06 * WP * (1 - 1e-3j))
    print(f"  k_perp rho_e={kp_t:5.2f}: UH-root w/w_pe = {w/WP:.4f} {w.imag/WP:+.4f}i  ok={ok}")
