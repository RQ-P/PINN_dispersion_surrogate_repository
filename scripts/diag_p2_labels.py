"""Dump the P2 label surfaces for the train and test grids."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from experiments.p2_electrostatic_surrogate import make_labels  # noqa: E402

lo_kp, hi_kp, lo_kz, hi_kz = 0.3, 1.2, 0.3, 0.6
kp_tr = np.geomspace(lo_kp, hi_kp, 7)
kz_tr = np.geomspace(lo_kz, hi_kz, 7)
labels = make_labels(kp_tr, kz_tr)
print("train labels (wr, wg) in w_pe units:")
print("       k_perp ->")
hdr = "k_par  " + "".join(f"{a:10.2f}" for a in kp_tr)
print(hdr)
for b in kz_tr:
    row = f"{b:6.3f} " + "".join(f"{labels[(a, b)][0]:9.3f}+{labels[(a, b)][1]:.2f}i" for a in kp_tr)
    print(row)

kp_te = np.geomspace(lo_kp * 1.05, hi_kp * 0.95, 8)
kz_te = np.geomspace(lo_kz * 1.05, hi_kz * 0.95, 8)
labels_te = make_labels(kp_te, kz_te, seed_labels=labels)
print("\ntest labels:")
for b in kz_te:
    row = f"{b:6.3f} " + "".join(f"{labels_te[(a, b)][0]:9.3f}+{labels_te[(a, b)][1]:.2f}i" for a in kp_te)
    print(row)
