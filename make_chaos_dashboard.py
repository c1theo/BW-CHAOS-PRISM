"""
Publication-Grade 300-DPI 4-Panel Dashboard for BW-CHAOS-PRISM:
  Panel A: 3D Lorenz-63 Chaotic Attractor Autonomous Rollout at 1% Observation Noise
  Panel B: Exact Governing-Equation Support Recovery (%) & F1 Across All 4 Noise Levels
  Panel C: Valid Prediction Time (VPT in Lyapunov Times) Across All 8 Methods
  Panel D: Controlled Component Ablations & Attractor Climate Wasserstein-1 Distance

Reads strictly verbatim from results/chaos_prism_summary.json and results/trace_lorenz63_n001.npz.
Author: Theo Coleman, BespokeWorks AI Ltd
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SUM_PATH = os.path.join(ROOT, "results", "chaos_prism_summary.json")
TRACE_PATH = os.path.join(ROOT, "results", "trace_lorenz63_n001.npz")
OUT_PNG = os.path.join(ROOT, "results", "chaos_prism_dashboard.png")


def main() -> None:
    summ = json.load(open(SUM_PATH, "r", encoding="utf-8"))
    tr = np.load(TRACE_PATH)

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(15.8, 10.8), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "BW-CHAOS-PRISM: 25-System Chaotic & Nonlinear Dynamical Systems Benchmark (2,400 Runs, 4 Noise Levels x 3 Seeds)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: 3D Lorenz-63 Autonomous Rollout at 1% Observation Noise
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    Xt = tr["X_te_clean"]
    Xp = tr["X_pred_prism"]
    Xs = tr["X_pred_stlsq"]
    n_plot = min(750, len(Xt))
    ax1.plot(Xt[:n_plot, 0], Xt[:n_plot, 1], Xt[:n_plot, 2], color="#222222", linewidth=1.3, alpha=0.85, label="Ground Truth (Locked Future)")
    ok_p = np.all(np.isfinite(Xp[:n_plot]), axis=1)
    ax1.plot(Xp[:n_plot][ok_p, 0], Xp[:n_plot][ok_p, 1], Xp[:n_plot][ok_p, 2], color="#0B5ED7", linewidth=1.15, alpha=0.9, linestyle="--", label="BW-CHAOS-PRISM (1% Noise)")
    ok_s = np.all(np.isfinite(Xs[:n_plot]), axis=1)
    if np.sum(ok_s) > 10:
        ax1.plot(Xs[:n_plot][ok_s, 0], Xs[:n_plot][ok_s, 1], Xs[:n_plot][ok_s, 2], color="#D9534F", linewidth=0.9, alpha=0.55, linestyle=":", label="STLSQ-SINDy (1% Noise)")
    ax1.set_xlabel("x", labelpad=4)
    ax1.set_ylabel("y", labelpad=4)
    ax1.set_zlabel("z", labelpad=4)
    ax1.set_title("A. 3D Lorenz-63 Locked Future Rollout (1% Obs. Noise)", pad=8)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.9)
    ax1.view_init(elev=22, azim=-58)

    # Panel B: Support F1 Across All 4 Official Noise Levels
    ax2 = fig.add_subplot(2, 2, 2)
    noises = ["0.0", "0.001", "0.01", "0.05"]
    x = np.arange(len(noises))
    series = [
        ("BW_CHAOS_PRISM", "BW-CHAOS-PRISM (Ours)", "#0B5ED7", "o", "-", 2.8),
        ("Abl_NoSpectralDenoise", "Abl: No Spectral Denoise", "#198754", "D", ":", 1.9),
        ("Abl_NoWeakForm", "Abl: No Weak Form", "#FD7E14", "s", "-.", 1.9),
        ("STLSQ_SINDy", "STLSQ-SINDy (Brunton16)", "#D9534F", "^", "--", 2.0),
        ("SR3_SINDy", "SR3-SINDy (Zheng19)", "#7B2CBF", "v", "--", 1.8),
        ("Ensemble_SINDy", "Ensemble-SINDy (Fasel22)", "#6C757D", "x", ":", 1.7),
    ]
    for mkey, lbl, col, mk, ls, lw in series:
        ys = [summ["by_noise_level"][nl][mkey]["support_f1_mean"] for nl in noises]
        es = [summ["by_noise_level"][nl][mkey]["support_f1_std"] for nl in noises]
        if mkey == "BW_CHAOS_PRISM":
            ax2.errorbar(x, ys, yerr=es, marker=mk, color=col, linestyle=ls, linewidth=lw, markersize=7, capsize=4, label=lbl, zorder=5)
            for xi, yi, si in zip(x, ys, es):
                ax2.annotate(f"{yi:.3f}", (xi, yi + si), xytext=(0, 6), textcoords="offset points", ha="center", fontweight="bold", color=col, fontsize=8.3)
        else:
            ax2.plot(x, ys, marker=mk, color=col, linestyle=ls, linewidth=lw, markersize=5.5, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"sigma={nl}" for nl in noises])
    ax2.set_ylabel("Governing-Equation Support F1 (Mean +/- Std)")
    ax2.set_ylim(0.0, 1.15)
    ax2.set_title("B. Governing-Equation Support F1 vs Observation Noise (25 Systems)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel C: Valid Prediction Time (VPT in Lyapunov Times) Across All 8 Methods (Pooled 300 Runs)
    ax3 = fig.add_subplot(2, 2, 3)
    m_order = [
        ("BW_CHAOS_PRISM", "BW-CHAOS-PRISM", "#0B5ED7"),
        ("Abl_NoSpectralDenoise", "No SpectralDen", "#20C997"),
        ("Abl_NoWeakForm", "No WeakForm", "#FD7E14"),
        ("STLSQ_SINDy", "STLSQ-SINDy", "#D9534F"),
        ("SR3_SINDy", "SR3-SINDy", "#7B2CBF"),
        ("Ensemble_SINDy", "Ensemble-SINDy", "#6C757D"),
        ("ESN_Reservoir", "ESN-Reservoir", "#0DCAF0"),
        ("MLP_Stepper", "MLP-Stepper", "#ADB5BD"),
    ]
    vpts = [summ["pooled_300_runs"][m]["vpt_lyap_mean"] for m, _, _ in m_order]
    lbls = [l for _, l, _ in m_order]
    cols = [c for _, _, c in m_order]
    xc = np.arange(len(m_order))
    bars = ax3.bar(xc, vpts, color=cols, edgecolor="#222222", linewidth=0.6, width=0.62)
    for b in bars:
        h = b.get_height()
        ax3.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(lbls, rotation=22, ha="right")
    ax3.set_ylabel("Mean Valid Prediction Time (Lyapunov Times)")
    ax3.set_ylim(0, max(vpts) * 1.22 + 0.2)
    ax3.set_title("C. Valid Prediction Time (Lyapunov Times, All 300 Trajectories)")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Panel D: Exact Support Rate (%) & Attractor Climate Wasserstein-1 Distance (Pooled 300 Runs)
    ax4 = fig.add_subplot(2, 2, 4)
    w_vals = [summ["pooled_300_runs"][m]["wasserstein_mean"] for m, _, _ in m_order]
    ex_vals = [summ["pooled_300_runs"][m]["exact_support_pct"] for m, _, _ in m_order]
    w_bar = 0.36
    b1 = ax4.bar(xc - w_bar / 2, ex_vals, width=w_bar, color="#0B5ED7", label="100% Exact Support Rate (%) [Higher Better]")
    ax4_r = ax4.twinx()
    b2 = ax4_r.bar(xc + w_bar / 2, w_vals, width=w_bar, color="#E85D04", alpha=0.85, label="Climate Wasserstein-1 Dist [Lower Better]")
    for b in b1:
        h = b.get_height()
        if h > 0:
            ax4.annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.0, color="#0B5ED7", fontweight="bold")
    for b in b2:
        h = b.get_height()
        ax4_r.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.0, color="#B23A00")
    ax4.set_xticks(xc)
    ax4.set_xticklabels(lbls, rotation=22, ha="right")
    ax4.set_ylabel("Exact Governing-Equation Recovery (%)", color="#0B5ED7")
    ax4_r.set_ylabel("Attractor Climate Wasserstein-1 Distance", color="#B23A00")
    ax4.set_ylim(0, max(ex_vals) * 1.28 + 5)
    ax4_r.set_ylim(0, max(w_vals) * 1.28 + 0.3)
    ax4.set_title("D. Exact Support Recovery (%) vs Attractor Climate Error")
    ax4.grid(True, axis="y", linestyle="--", alpha=0.3)
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.4, frameon=True, framealpha=0.92)

    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.95])
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard -> {OUT_PNG}")


if __name__ == "__main__":
    main()
