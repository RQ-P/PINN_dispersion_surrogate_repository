"""G6 minimal out-of-domain (OOD) scan.

Preliminary OOD audit for two settings:
  P1: Landau branch trained on k lambda_D in [0.25, 0.8];
      OOD = [0.1, 0.25) and (0.8, 1.0] (inside the input normalization).
  P3: whistler branch trained on kc in [0.5, 3];
      OOD = (3.0, 6.0] (labels by forward complex-root continuation).

Detector: normalized dispersion residual r = |D(omega_hat)|^2 / (scale^2 + eta^2)
with the branch's fixed training scale. Threshold = 95th percentile of
in-domain residuals (false-positive rate <= 5% by construction). Recall is
reported on OOD points whose omega_r error exceeds 10x the in-domain p95.
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch

from pinn_dispersion.physics.benchmarks import landau_D, landau_initial_guess
from pinn_dispersion.physics.roots import newton

import p1_landau_surrogate as P1
import p3_parallel_em as P3
import g7_speed_ledger as G7

OUT = os.path.join(os.path.dirname(__file__), "..", "runs", "g6")
ETA = 1e-6


def solve_landau_robust(kld):
    """Landau root with a small ladder of initial guesses."""
    guesses = [landau_initial_guess(kld),
               1.0 + 1.5 * kld**2 - 0.5j * kld,
               1.25 - 0.6j]
    for g in guesses:
        try:
            w, ok, _ = newton(lambda om: landau_D(om, kld), g, maxiter=100)
            if ok and abs(w.imag) < 2.0:
                return w
        except (OverflowError, FloatingPointError):
            continue
    return None


def p1_ood():
    torch.manual_seed(0)
    np.random.seed(0)
    model, t_train = G7.train_p1("physics", seed=0, epochs=8000)
    kld_in = np.geomspace(0.25, 0.8, 100)
    kld_lo = np.geomspace(0.1, 0.25, 41)[:-1]
    kld_hi = np.geomspace(0.8, 1.0, 41)[1:]
    kld_ood = np.concatenate([kld_lo, kld_hi])

    def predict_and_residual(klds):
        u = P1.normalize_u(torch.as_tensor(klds, dtype=torch.float64))
        with torch.no_grad():
            om_r, om_g = model(u)
            ReD, ImD, ReDp, ImDp = P1.landau_D_torch(
                om_r, om_g, torch.as_tensor(klds, dtype=torch.float64))
        num = (ReD**2 + ImD**2).numpy()
        den = (ReDp**2 + ImDp**2 + ETA**2).numpy()
        pred = np.stack([om_r.numpy(), om_g.numpy()], axis=1)
        return pred, num / den

    truth_in = np.array([(w.real, w.imag) for w in (solve_landau_robust(k) for k in kld_in)])
    truth_ood = np.array([(w.real, w.imag) for w in (solve_landau_robust(k) for k in kld_ood)])
    pred_in, res_in = predict_and_residual(kld_in)
    pred_ood, res_ood = predict_and_residual(kld_ood)
    err_in = np.abs(pred_in[:, 0] - truth_in[:, 0]) / truth_in[:, 0]
    err_ood = np.abs(pred_ood[:, 0] - truth_ood[:, 0]) / truth_ood[:, 0]
    p95_in = np.percentile(err_in, 95)
    thr = np.percentile(res_in, 95)
    bad = err_ood > 10.0 * p95_in
    flagged = res_ood > thr
    fpr_in = float(np.mean(res_in > thr))
    recall = float(bad.sum() and flagged[bad].mean())
    report = {
        "setting": "P1 Landau, OOD kld in [0.1,0.25) U (0.8,1.0]",
        "t_train_s": t_train,
        "err_p95_in": float(p95_in),
        "err_p95_ood": float(np.percentile(err_ood, 95)),
        "err_p50_ood": float(np.median(err_ood)),
        "n_ood": int(len(kld_ood)),
        "n_bad_10x": int(bad.sum()),
        "n_flagged_ood": int(flagged.sum()),
        "detector_threshold": float(thr),
        "fpr_in": fpr_in,
        "recall_ood": recall,
    }
    print(f"[P1-OOD] err p95 in {p95_in:.2e} -> OOD {np.percentile(err_ood, 95):.2e} "
          f"(p50 {np.median(err_ood):.2e}); bad {bad.sum()}/{len(kld_ood)}; "
          f"flagged {flagged.sum()}/{len(kld_ood)}; "
          f"FPR {fpr_in:.3f}, recall {recall:.2f}", flush=True)
    return report


def p3_ood():
    torch.manual_seed(0)
    np.random.seed(0)
    model, t_train = G7.train_p3("physics_anchor", seed=0, lgamma=1.0)
    grid_tr = np.geomspace(0.5, 3.0, 20)
    d_med = P3.compute_d_med(grid_tr, P3.make_labels(grid_tr))
    d_w = d_med["whistler"]

    # in-domain evaluation grid
    kc_in = np.geomspace(0.5, 3.0, 50)
    labels_in = {b: P3.make_labels(kc_in)[b] for b in P3.BRANCHES}
    # OOD labels by forward continuation from the kc = 3 root
    kc_ood = np.geomspace(3.0, 6.0, 31)[1:]
    w0 = labels_in["whistler"][-1]
    truth_ood = []
    w_prev = complex(w0[0], w0[1]) * P3.WP
    for kc in kc_ood:
        k = kc * P3.WP / P3.C
        w, ok, _ = newton(lambda w: P3.D_RL_np(w, k, +1), w_prev,
                          maxiter=100, max_step=0.3 * P3.WP)
        assert ok, kc
        truth_ood.append((float(w.real / P3.WP), float(w.imag / P3.WP)))
        w_prev = w
    truth_ood = np.array(truth_ood)

    def predict_whistler(kcs):
        u = torch.as_tensor(2.0 * (np.log10(kcs) - np.log10(0.5)) /
                            (np.log10(3.0) - np.log10(0.5)) - 1.0, dtype=torch.float64)
        with torch.no_grad():
            outs = model(u)
        om_r, om_g = outs["whistler"]
        D = P3.disp_RL_torch(om_r * P3.WP, om_g * P3.WP,
                             torch.as_tensor(kcs * P3.WP / P3.C, dtype=torch.float64),
                             P3.SP, P3.B0, P3.C, +1)
        num = (torch.real(D) ** 2 + torch.imag(D) ** 2).numpy()
        return om_r.numpy(), num / (d_w**2 + ETA**2)

    pred_in, res_in = predict_whistler(kc_in)
    pred_ood, res_ood = predict_whistler(kc_ood)
    truth_in = np.array(labels_in["whistler"])
    err_in = np.abs(pred_in - truth_in[:, 0]) / truth_in[:, 0]
    err_ood = np.abs(pred_ood - truth_ood[:, 0]) / truth_ood[:, 0]
    p95_in = np.percentile(err_in, 95)
    thr = np.percentile(res_in, 95)
    bad = err_ood > 10.0 * p95_in
    flagged = res_ood > thr
    fpr_in = float(np.mean(res_in > thr))
    recall = float(bad.sum() and flagged[bad].mean())
    # head-bound saturation: true roots above the training head bound
    bound = P3.BRANCHES["whistler"]["wr_hi"]
    n_sat = int(np.sum(truth_ood[:, 0] > bound))
    report = {
        "setting": "P3 whistler, OOD kc in (3.0, 6.0]",
        "t_train_s": t_train,
        "err_p95_in": float(p95_in),
        "err_p95_ood": float(np.percentile(err_ood, 95)),
        "err_p50_ood": float(np.median(err_ood)),
        "n_ood": int(len(kc_ood)),
        "n_bad_10x": int(bad.sum()),
        "n_flagged_ood": int(flagged.sum()),
        "detector_threshold": float(thr),
        "fpr_in": fpr_in,
        "recall_ood": recall,
        "n_truth_above_head_bound": n_sat,
        "truth_ood_lo_hi": [float(truth_ood[:, 0].min()), float(truth_ood[:, 0].max())],
    }
    print(f"[P3-OOD] err p95 in {p95_in:.2e} -> OOD {np.percentile(err_ood, 95):.2e} "
          f"(p50 {np.median(err_ood):.2e}); bad {bad.sum()}/{len(kc_ood)}; "
          f"flagged {flagged.sum()}/{len(kc_ood)}; "
          f"FPR {fpr_in:.3f}, recall {recall:.2f}; "
          f"truth range {report['truth_ood_lo_hi'][0]:.3f}-{report['truth_ood_lo_hi'][1]:.3f}, "
          f"{n_sat} roots above head bound {bound:.3f}", flush=True)
    return report


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    r1 = p1_ood()
    r3 = p3_ood()
    with open(os.path.join(OUT, "g6_ood_p1.json"), "w", encoding="utf-8") as f:
        json.dump(r1, f, indent=2)
    with open(os.path.join(OUT, "g6_ood_p3.json"), "w", encoding="utf-8") as f:
        json.dump(r3, f, indent=2)
    print(f"[g6] DONE in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
