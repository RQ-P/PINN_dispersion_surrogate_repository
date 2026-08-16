"""Scan Re D_R signs at the whistler bracket endpoints across the kc grid."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from scipy import constants as const

from pinn_dispersion.physics.dielectric import Species
from pinn_dispersion.physics.dispersion import dielectric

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
WR_LO, WR_HI = 0.05, (1.0 - 1e-10) * WCE / WP


def DR(w, k):
    eps = dielectric(w, 0.0, k, SP, B0)
    return eps[0, 0] + 1j * eps[0, 1] - (C * k / w) ** 2


for kc in [100.0, 200.0, 400.0]:
    k = kc * WP / C
    print(f"\nkc={kc}:")
    for wfrac in [0.98, 0.99, 0.999, 1.0, 1.001, 1.005, 1.01, 1.02, 1.05, 1.1]:
        f = DR(wfrac * WCE, k).real
        print(f"  w/w_ce={wfrac:6.3f}: Re D_R = {f:+.3e}")
