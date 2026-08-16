"""Probe complex whistler roots at high kc (finite-T thermal broadening)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from scipy import constants as const

from pinn_dispersion.physics.dielectric import Species
from pinn_dispersion.physics.dispersion import dielectric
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
C = float(const.c)
SP = [Species(q=-E, m=ME, n=N0, T=TE), Species(q=E, m=MI, n=N0, T=TE)]


def DR(w, k):
    eps = dielectric(w, 0.0, k, SP, B0)
    return eps[0, 0] + 1j * eps[0, 1] - (C * k / w) ** 2


for kc in [10.0, 30.0, 100.0, 200.0, 400.0]:
    k = kc * WP / C
    # complex guesses near the cold root ω = ω_ce(1 − 1/kc²)
    w_cold = WCE * (1.0 - 1.0 / kc**2)
    found = None
    for g0 in [w_cold * (1 - 0.05j), w_cold * (1 - 0.2j), WCE * 0.9 * (1 - 0.3j)]:
        w, ok, _ = newton(lambda w: DR(w, k), g0, maxiter=200, max_step=0.5 * WCE)
        if ok and w.real > 0:
            found = w
            break
    if found is not None:
        print(f"kc={kc:6.1f}: root w/w_pe = {found.real/WP:+.5f} {found.imag/WP:+.5f}i "
              f"(w/w_ce = {found.real/WCE:.5f}, g/w_ce = {found.imag/WCE:+.4f})  |D|={abs(DR(found,k)):.2e}")
    else:
        print(f"kc={kc:6.1f}: NO complex root found near w_ce")
