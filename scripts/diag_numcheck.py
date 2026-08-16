"""Quick diagnostic: compare analytic tensor vs direct orbit-integral quadrature."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from scipy import constants as const

from pinn_dispersion.physics.dielectric import Species, dielectric
from pinn_dispersion.physics.numcheck import direct_chi

E = float(const.e)
ME = float(const.m_e)
N0 = 1.0e18
WP2 = N0 * E**2 / (const.epsilon_0 * ME)
WP = float(np.sqrt(WP2))
B0 = 0.1

sp = Species(q=-E, m=ME, n=N0, T=1.0e-19)
w = (1.3 + 0.3j) * WP
kp = 3.7e4
kz = 6.0e4

chi_num = direct_chi(w, kp, kz, sp, B0)
chi_an = dielectric(w, kp, kz, [sp], B0) - np.eye(3)

np.set_printoptions(precision=4, suppress=False, linewidth=200)
print("chi_numeric:")
print(chi_num)
print("chi_analytic:")
print(chi_an)
print("relative diff per component:")
scale = max(1.0, float(np.max(np.abs(chi_an))))
print(np.abs(chi_num - chi_an) / scale)
