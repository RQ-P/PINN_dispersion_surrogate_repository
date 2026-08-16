"""Post-refinement P1 residuals and metrics from the npz caches."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

import numpy as np
import torch

import p1_landau_surrogate as P1

R = os.path.join(os.path.dirname(__file__), "..", "runs", "p1")

for m in ("physics", "curriculum", "supervised"):
    for s in (0, 1, 2):
        p = os.path.join(R, f"p1_{m}_pred_seed{s}.npz")
        if not os.path.exists(p):
            print(f"{m} {s}: (no cache)")
            continue
        d = np.load(p)
        if not np.isfinite(d["pred"]).all():
            print(f"{m} {s}: NaN (diverged)")
            continue
        with torch.no_grad():
            ReD, ImD, ReDp, ImDp = P1.landau_D_torch(
                torch.as_tensor(d["pred"][:, 0]),
                torch.as_tensor(d["pred"][:, 1]),
                torch.as_tensor(d["grid"]))
        res = (ReD.numpy()**2 + ImD.numpy()**2) / (ReDp.numpy()**2 + ImDp.numpy()**2 + 1e-12)
        err_r = np.abs(d["pred"][:, 0] - d["truth"][:, 0]) / d["truth"][:, 0]
        err_g = np.abs(d["pred"][:, 1] - d["truth"][:, 1])
        print(f"{m} {s}: wr_p95={np.percentile(err_r, 95):.3e} "
              f"g_p95={np.percentile(err_g, 95):.3e} resid_p50={np.median(res):.3e}")
