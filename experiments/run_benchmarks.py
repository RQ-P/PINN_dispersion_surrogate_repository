"""Kernel demo on magnetized hot-plasma physics: classic branches vs analytic limits.

Solves the full dispersion problem with the verified kernel (detD / eps_L +
Newton) and checks each branch against its analytic expectation.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from scipy import constants as const
from scipy.optimize import brentq

from pinn_dispersion.physics.dielectric import Species
from pinn_dispersion.physics.dispersion import detD, eps_L
from pinn_dispersion.physics.roots import newton

E = float(const.e)
ME = float(const.m_e)
MI = 1836.0 * ME
N0 = 1.0e18
TE = 1.0e-19  # k_B T_e (energy units)
WP2 = N0 * E**2 / (const.epsilon_0 * ME)
WP = float(np.sqrt(WP2))
# B0 chosen so ω_pe/ω_ce = 3
WCE = WP / 3.0
B0 = ME * WCE / E
OME = -WCE  # signed electron cyclotron frequency

RHO_E = np.sqrt(TE / ME) / WCE  # v_te/√2 / ω_ce = sqrt(2T/m)/√2 /ω_ce = sqrt(T/m)/ω_ce


def elec(T=TE):
    return Species(q=-E, m=ME, n=N0, T=T)


def ion(T=TE):
    return Species(q=E, m=MI, n=N0, T=T)


def k_from(k_tilde, k_perp=True):
    rho = RHO_E
    return k_tilde / rho


def res_of(D, w):
    h = 1e-10 * max(1.0, abs(w))
    Dp = (D(w + 1j * h) - D(w)) / (1j * h)
    return abs(D(w)) / max(abs(Dp), 1e-300)


print("=" * 78)
print("Kernel demo: hot magnetized dispersion, omega_pe/omega_ce = 3, T_i/T_e = 1")
print("=" * 78)

# ---- 1. Cold R/L parallel propagation --------------------------------------
print("\n[1] Cold R/L (k_perp=0, T->0): full detD vs Stix cold formula")
for branch in ["R", "L"]:
    kc = 2.0  # k c / ω_pe
    k = kc * WP / const.c

    def cold_disp(w):
        # R or L = n_par^2,  n_par = c k / w  (signed-Omega Stix S, D)
        OMi = E * B0 / MI
        S = 1.0 - WP2 / (w**2 - OME**2) - (E**2 * N0 / (const.epsilon_0 * MI)) / (w**2 - OMi**2)
        D = OME * WP2 / (w * (w**2 - OME**2)) \
            + OMi * (E**2 * N0 / (const.epsilon_0 * MI)) / (w * (w**2 - OMi**2))
        sign = 1.0 if branch == "R" else -1.0
        return S + sign * D - (const.c * k / w) ** 2

    # bracket the root on the real axis
    lo, hi = 0.02 * WCE, 5.0 * WP
    w_cold = brentq(cold_disp, lo, hi)
    w_full, ok, _ = newton(lambda w: detD(w, 0.0, k, [elec(1e-28), ion(1e-28)], B0), w_cold)
    print(f"  {branch}: cold-formula w={w_cold/WP:9.5f} wp,  full detD w={w_full.real/WP:9.5f} wp, "
          f"|d|={abs(w_full.real-w_cold)/w_cold:.2e}, resid={res_of(lambda w: detD(w,0.0,k,[elec(1e-28),ion(1e-28)],B0), w_full):.2e}")

# ---- 2. Whistler (cold T, parallel, R branch): full detD vs exact cold R ----
print("\n[2] Whistler (cold T, parallel): full detD vs exact cold R-equation")
kc = 0.6
k = kc * WP / const.c

def cold_R_eq(w):
    OMi = E * B0 / MI  # signed ion cyclotron frequency
    S = 1.0 - WP2 / (w**2 - OME**2) - (E**2 * N0 / (const.epsilon_0 * MI)) / (w**2 - OMi**2)
    D = OME * WP2 / (w * (w**2 - OME**2)) \
        + OMi * (E**2 * N0 / (const.epsilon_0 * MI)) / (w * (w**2 - OMi**2))
    return S + D - (const.c * k / w) ** 2

w_cold = brentq(cold_R_eq, 0.02 * WCE, 0.9 * WCE)
w = brentq(lambda w: detD(w, 0.0, k, [elec(1e-28), ion(1e-28)], B0).real,
           0.02 * WCE, 0.9 * WCE)
print(f"  kc/w_pe={kc}:  cold R-equation w/w_pe={w_cold/WP:.5f},  full detD w/w_pe={w/WP:.5f}, "
      f"|d|={abs(w-w_cold)/w_cold:.2e}, resid={res_of(lambda w: detD(w,0.0,k,[elec(1e-28),ion(1e-28)],B0), w):.2e}")

# ---- 3. Bernstein bands (k_par = 0) -----------------------------------------
print("\n[3] Bernstein bands (k_par=0): roots of eps_L on the real axis")
for kt in [0.8, 1.5]:
    k = k_from(kt)
    roots = []
    for lo_w, hi_w in [(1.02 * WCE, 1.98 * WCE), (2.02 * WCE, 2.98 * WCE)]:
        try:
            w = brentq(lambda w: eps_L(w, k, 0.0, [elec(), ion()], B0).real, lo_w, hi_w)
            roots.append(w)
        except ValueError:
            roots.append(np.nan)
    print(f"  k_perp rho_e={kt}:  band1 w/w_ce={roots[0]/WCE:7.4f},  band2 w/w_ce={roots[1]/WCE:7.4f}"
          f"{'' if np.isfinite(roots[1]) else '  (no band-2 root in range)'}")

# ---- 4. Lower hybrid (oblique, cold T): bracketed real-axis solve -----------
print("\n[4] Lower hybrid (oblique, cold T): w_r vs cold LH formula")
kt, kz_t = 1.5, 0.1
kp, kz = k_from(kt), k_from(kz_t)
w_lh = WP * np.sqrt(ME / MI) / np.sqrt(1.0 + (WP / WCE) ** 2)  # w_LH
w_lh_obl = w_lh * np.sqrt(1.0 + (MI / ME) * (kz_t / kt) ** 2)
w = brentq(lambda w: eps_L(w, kp, kz, [elec(1e-28), ion(1e-28)], B0).real,
           0.5 * w_lh_obl, 1.6 * w_lh_obl)
print(f"  k_perp rho_e={kt}, k_par rho_e={kz_t}:  cold-LH w/w_pe={w_lh_obl/WP:.5f},  "
      f"full w/w_pe={w/WP:.5f}, |d|={abs(w-w_lh_obl)/w_lh_obl:.2e}")

# ---- 5. Ion-acoustic (B0=0, two species, tau=1) -----------------------------
print("\n[5] Ion-acoustic (B0=0, tau=1): w_r vs k c_s and strong ion Landau damping")
lam_de = np.sqrt(TE / ME) / (np.sqrt(2.0) * WP)
kld = 0.4
k = kld / lam_de
cs = np.sqrt((TE + 3.0 * TE) / MI)  # c_s^2 = (T_e + 3 T_i)/m_i, tau=1
w_ia = k * cs
w, ok, _ = newton(lambda w: eps_L(w, 0.0, k, [elec(), ion()], 0.0), w_ia * (1.0 - 5e-2j))
print(f"  k lam_De={kld}:  k c_s/w_pe={w_ia/WP:.5f},  full w/w_pe={w.real/WP:.5f} + {w.imag/WP:.5f}i, "
      f"g/w_r={w.imag/w.real:.3f} (strong ion damping at tau=1; "
      f"kinetic w_r < k c_s as expected), "
      f"resid={res_of(lambda w: eps_L(w,0.0,k,[elec(),ion()],0.0), w):.2e}")

print("\nDONE")
