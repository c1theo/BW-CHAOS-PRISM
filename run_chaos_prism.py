"""
Full 25-System Chaotic & Nonlinear Dynamical Systems Benchmark Runner for BW-CHAOS-PRISM.
Evaluates ALL 25 canonical systems across 4 observation noise levels (0.0, 0.001, 0.01, 0.05)
and 3 independent random seeds (42, 100, 2026) = 300 noisy trajectories per method across:
  - BW_CHAOS_PRISM (Full: Period-Locked Multi-Scale Weak-Form + Spectral EIV Denoise + Backward-IRLS-BIC)
  - Abl_NoWeakForm (Controlled ablation: SG derivative instead of weak integration)
  - Abl_NoSpectralDenoise (Controlled ablation: raw noisy X inside weak nonlinear terms)
  - STLSQ_SINDy (Brunton et al., PNAS 2016)
  - SR3_SINDy (Zheng et al., IEEE Access 2019)
  - Ensemble_SINDy (Fasel et al., Proc. R. Soc. A 2022)
  - ESN_Reservoir (Jaeger / Pathak et al., PRL 2018)
  - MLP_Stepper (2x64 tanh residual neural stepper)

Metrics:
  1. Exact Governing-Equation Support Recovery (F1 and 100% Exact-Support Rate)
  2. Coefficient Relative L2 Error (||Xi_hat - Xi_true||_2 / ||Xi_true||_2)
  3. Valid Prediction Time (VPT in Lyapunov times lambda_eff * t, err < 0.4 * std)
  4. Attractor Climate Invariant Distance (Standardized 1D Wasserstein-1 + Log-PSD Distance)

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import time
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import wasserstein_distance, wilcoxon

from bw_chaos_prism import (
    fit_and_rollout_esn,
    fit_and_rollout_mlp_stepper,
    fit_bw_chaos_prism,
    fit_ensemble_sindy,
    fit_sr3_sindy,
    fit_stlsq_sindy,
    rollout_symbolic_ode,
)
from chaos_systems import DynamicalSystem, get_25_chaos_systems, integrate_system, true_coef_matrix

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT, "results")
CACHE_DIR = os.path.join(RES_DIR, "sys_cache")
NOISE_LEVELS = (0.0, 0.001, 0.01, 0.05)
SEEDS = (42, 100, 2026)


def compute_support_metrics(Xi_hat: np.ndarray, Xi_true: np.ndarray) -> Tuple[float, int, float]:
    """Return (support_F1, exact_support_01, coef_rel_l2_error)."""
    t_sup = np.abs(Xi_true) > 1e-10
    p_sup = np.abs(Xi_hat) > 1e-10
    tp = int(np.sum(t_sup & p_sup))
    fp = int(np.sum((~t_sup) & p_sup))
    fn = int(np.sum(t_sup & (~p_sup)))
    f1 = float(2 * tp / max(1, 2 * tp + fp + fn))
    exact = int(np.array_equal(t_sup, p_sup))
    rel_err = float(np.linalg.norm(Xi_hat - Xi_true) / (np.linalg.norm(Xi_true) + 1e-12))
    return f1, exact, min(rel_err, 100.0)


def compute_rollout_metrics(
    X_pred: np.ndarray,
    X_test: np.ndarray,
    dt: float,
    lam_max: float,
) -> Tuple[float, float, float, int]:
    """
    Compute:
      - VPT in Lyapunov times: max(lam_max, 0.1) * t_valid where ||X_pred(t) - X_test(t)|| / rms_std < 0.40
      - Standardized Wasserstein-1 marginal distance (capped at 5.0 on blowup)
      - Log-PSD spectral distance (capped at 5.0 on blowup)
      - stable_flag (1 if entire test rollout stayed finite and bounded, else 0)
    """
    T_te, d = X_test.shape
    stds = np.std(X_test, axis=0) + 1e-9
    rms_std = float(np.sqrt(np.mean(stds ** 2)))
    lam_eff = max(float(lam_max), 0.10)

    finite_mask = np.all(np.isfinite(X_pred), axis=1)
    n_fin = int(np.sum(finite_mask))
    if n_fin < 2:
        return 0.0, 5.0, 5.0, 0

    # Valid Prediction Time (continuous prefix where normalized error < 0.40)
    vpt_steps = 0
    for k in range(T_te):
        if not finite_mask[k]:
            break
        err_k = float(np.linalg.norm(X_pred[k] - X_test[k])) / rms_std
        if err_k > 0.40:
            break
        vpt_steps = k
    vpt_lyap = float(vpt_steps * dt * lam_eff)

    # Attractor Climate Invariant Distance (strictly evaluated over valid rollout; penalized if early blowup)
    stable = int(n_fin == T_te)
    if n_fin < int(0.5 * T_te):
        return vpt_lyap, 5.0, 5.0, 0

    Xp = X_pred[:n_fin]
    Xt = X_test[:n_fin]
    w_dists = [
        float(wasserstein_distance((Xp[:, j] - np.mean(Xt[:, j])) / stds[j], (Xt[:, j] - np.mean(Xt[:, j])) / stds[j]))
        for j in range(d)
    ]
    w_mean = min(5.0, float(np.mean(w_dists)))

    # Log-PSD distance over lower 25% frequencies
    psd_p = np.mean(np.abs(np.fft.rfft((Xp - np.mean(Xt, axis=0)) / stds, axis=0)) ** 2, axis=1)
    psd_t = np.mean(np.abs(np.fft.rfft((Xt - np.mean(Xt, axis=0)) / stds, axis=0)) ** 2, axis=1)
    n_f = max(8, len(psd_t) // 4)
    psd_dist = min(5.0, float(np.mean(np.abs(np.log10(psd_p[1:n_f] + 1e-8) - np.log10(psd_t[1:n_f] + 1e-8)))))
    return vpt_lyap, w_mean, psd_dist, stable


def _eval_one_system(sys_idx: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    systems = get_25_chaos_systems()
    s: DynamicalSystem = systems[sys_idx]
    os.makedirs(CACHE_DIR, exist_ok=True)
    cpath = os.path.join(CACHE_DIR, f"{s.name}.json")
    if os.path.exists(cpath):
        d_cached = json.load(open(cpath, "r", encoding="utf-8"))
        return d_cached["sys_meta"], d_cached["rows"]

    t_grid, X_clean, lam_max = integrate_system(s)
    Xi_true = true_coef_matrix(s)
    T = len(X_clean)
    T_tr = int(0.70 * T)
    X_tr_clean = X_clean[:T_tr]
    X_te_clean = X_clean[T_tr:]
    t_te = t_grid[T_tr:] - t_grid[T_tr]
    tr_stds = np.std(X_tr_clean, axis=0)
    max_bound = max(25.0, 5.0 * float(np.max(np.abs(X_tr_clean))))

    sys_meta = {
        "system": s.name,
        "category": s.category,
        "dim": s.dim,
        "dt": s.dt,
        "T_total": T,
        "T_train": T_tr,
        "T_test": len(X_te_clean),
        "lam_max": round(lam_max, 5),
        "nnz_true": int(np.sum(np.abs(Xi_true) > 1e-10)),
    }

    rows: List[Dict[str, Any]] = []
    for nl in NOISE_LEVELS:
        for seed in SEEDS:
            rng = np.random.default_rng(seed + sys_idx * 1000 + int(round(nl * 100000)))
            if nl > 0.0:
                X_tr_obs = X_tr_clean + rng.normal(0.0, nl * tr_stds, size=X_tr_clean.shape)
            else:
                X_tr_obs = X_tr_clean.copy()

            # 1. All 6 symbolic discovery methods (BW-CHAOS-PRISM + 2 ablations + 3 SINDy baselines)
            sym_methods = [
                ("BW_CHAOS_PRISM", lambda z: fit_bw_chaos_prism(z, s.dt, use_weak_form=True, use_spectral_denoise=True)),
                ("Abl_NoWeakForm", lambda z: fit_bw_chaos_prism(z, s.dt, use_weak_form=False, use_spectral_denoise=True)),
                ("Abl_NoSpectralDenoise", lambda z: fit_bw_chaos_prism(z, s.dt, use_weak_form=True, use_spectral_denoise=False)),
                ("STLSQ_SINDy", lambda z: fit_stlsq_sindy(z, s.dt)),
                ("SR3_SINDy", lambda z: fit_sr3_sindy(z, s.dt)),
                ("Ensemble_SINDy", lambda z: fit_ensemble_sindy(z, s.dt, seed=seed)),
            ]
            for mname, fn in sym_methods:
                t0 = time.perf_counter()
                Xi_hat = fn(X_tr_obs)
                fit_s = time.perf_counter() - t0
                f1, exact, rel_err = compute_support_metrics(Xi_hat, Xi_true)
                X_pred = rollout_symbolic_ode(Xi_hat, X_te_clean[0], t_te, max_bound=max_bound)
                vpt, w_dist, psd_dist, stable = compute_rollout_metrics(X_pred, X_te_clean, s.dt, lam_max)
                rows.append({
                    "system": s.name,
                    "category": s.category,
                    "method": mname,
                    "is_symbolic": True,
                    "noise": nl,
                    "seed": seed,
                    "support_f1": round(f1, 6),
                    "exact_support": exact,
                    "coef_rel_err": round(rel_err, 6),
                    "vpt_lyap": round(vpt, 4),
                    "wasserstein_dist": round(w_dist, 5),
                    "psd_dist": round(psd_dist, 5),
                    "stable_rollout": stable,
                    "fit_sec": round(fit_s, 4),
                })

            # 2. Two canonical black-box dynamical forecasters (ESN Reservoir & MLP Stepper)
            for mname, rfn in [
                ("ESN_Reservoir", lambda z: fit_and_rollout_esn(z, X_te_clean[0], len(X_te_clean), seed=seed)),
                ("MLP_Stepper", lambda z: fit_and_rollout_mlp_stepper(z, X_te_clean[0], len(X_te_clean), seed=seed)),
            ]:
                t0 = time.perf_counter()
                X_pred = rfn(X_tr_obs)
                fit_s = time.perf_counter() - t0
                vpt, w_dist, psd_dist, stable = compute_rollout_metrics(X_pred, X_te_clean, s.dt, lam_max)
                rows.append({
                    "system": s.name,
                    "category": s.category,
                    "method": mname,
                    "is_symbolic": False,
                    "noise": nl,
                    "seed": seed,
                    "support_f1": 0.0,
                    "exact_support": 0,
                    "coef_rel_err": None,
                    "vpt_lyap": round(vpt, 4),
                    "wasserstein_dist": round(w_dist, 5),
                    "psd_dist": round(psd_dist, 5),
                    "stable_rollout": stable,
                    "fit_sec": round(fit_s, 4),
                })

            # Save hero 3D attractor rollout traces for dashboard visual (seed=42, noise=0.01)
            if seed == 42 and nl == 0.01 and s.name in ("lorenz63", "rossler", "thomas"):
                Xi_p = fit_bw_chaos_prism(X_tr_obs, s.dt)
                Xi_st = fit_stlsq_sindy(X_tr_obs, s.dt)
                np.savez_compressed(
                    os.path.join(RES_DIR, f"trace_{s.name}_n001.npz"),
                    X_tr_obs=X_tr_obs,
                    X_te_clean=X_te_clean,
                    X_pred_prism=rollout_symbolic_ode(Xi_p, X_te_clean[0], t_te, max_bound=max_bound),
                    X_pred_stlsq=rollout_symbolic_ode(Xi_st, X_te_clean[0], t_te, max_bound=max_bound),
                    X_pred_esn=fit_and_rollout_esn(X_tr_obs, X_te_clean[0], len(X_te_clean), seed=seed),
                    t_te=t_te,
                    lam_max=np.array([lam_max]),
                )

    tmp = cpath + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"sys_meta": sys_meta, "rows": rows}, f)
    os.replace(tmp, cpath)
    return sys_meta, rows


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray, higher_is_better: bool = True) -> Dict[str, Any]:
    diff = (a - b) if higher_is_better else (b - a)
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = int(len(diff) - wins - losses)
    if wins + losses == 0:
        p_val = 1.0
    else:
        try:
            p_val = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            p_val = 1.0
    return {"W": wins, "T": ties, "L": losses, "mean_delta": round(float(np.mean(a - b)), 5), "p_two_sided": p_val}


def main() -> None:
    os.makedirs(RES_DIR, exist_ok=True)
    t_all = time.perf_counter()
    systems = get_25_chaos_systems()
    print(f"Launching BW-CHAOS-PRISM across {len(systems)} canonical dynamical systems x 4 noises x 3 seeds x 8 methods = {len(systems)*4*3*8} runs...", flush=True)

    sys_metas: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_eval_one_system, i): systems[i].name for i in range(len(systems))}
        for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            sm, rows = fut.result()
            sys_metas.append(sm)
            all_rows.extend(rows)
            print(f"  Completed {k:2d}/{len(systems)} ({futs[fut]}, {time.perf_counter() - t_all:.1f}s)", flush=True)

    sys_metas.sort(key=lambda x: x["system"])
    methods = [
        "BW_CHAOS_PRISM",
        "Abl_NoWeakForm",
        "Abl_NoSpectralDenoise",
        "STLSQ_SINDy",
        "SR3_SINDy",
        "Ensemble_SINDy",
        "ESN_Reservoir",
        "MLP_Stepper",
    ]
    sym_only = methods[:6]

    # Aggregate summary by noise level & pooled across all 4 noise levels
    by_noise: Dict[str, Dict[str, Any]] = {}
    for nl in NOISE_LEVELS:
        nl_k = str(nl)
        by_noise[nl_k] = {}
        for m in methods:
            sub = [r for r in all_rows if r["noise"] == nl and r["method"] == m]
            per_seed_f1 = [float(np.mean([r["support_f1"] for r in sub if r["seed"] == sd])) for sd in SEEDS]
            per_seed_ex = [100.0 * float(np.mean([r["exact_support"] for r in sub if r["seed"] == sd])) for sd in SEEDS]
            per_seed_vpt = [float(np.mean([r["vpt_lyap"] for r in sub if r["seed"] == sd])) for sd in SEEDS]
            per_seed_w = [float(np.mean([r["wasserstein_dist"] for r in sub if r["seed"] == sd])) for sd in SEEDS]
            errs = [r["coef_rel_err"] for r in sub if r["coef_rel_err"] is not None]
            by_noise[nl_k][m] = {
                "n_runs": len(sub),
                "support_f1_mean": round(float(np.mean(per_seed_f1)), 4),
                "support_f1_std": round(float(np.std(per_seed_f1, ddof=1)), 4),
                "exact_support_pct": round(float(np.mean(per_seed_ex)), 2),
                "exact_support_std_pct": round(float(np.std(per_seed_ex, ddof=1)), 2),
                "coef_rel_err_median": round(float(np.median(errs)), 5) if errs else None,
                "coef_rel_err_mean": round(float(np.mean(errs)), 5) if errs else None,
                "vpt_lyap_mean": round(float(np.mean(per_seed_vpt)), 4),
                "vpt_lyap_std": round(float(np.std(per_seed_vpt, ddof=1)), 4),
                "wasserstein_mean": round(float(np.mean(per_seed_w)), 4),
                "psd_dist_mean": round(float(np.mean([r["psd_dist"] for r in sub])), 4),
                "stable_rollout_pct": round(100.0 * float(np.mean([r["stable_rollout"] for r in sub])), 2),
                "median_fit_sec": round(float(np.median([r["fit_sec"] for r in sub])), 4),
            }

    # Pooled across all 4 noise levels x 3 seeds (300 trajectories per method)
    pooled: Dict[str, Any] = {}
    for m in methods:
        sub = [r for r in all_rows if r["method"] == m]
        errs = [r["coef_rel_err"] for r in sub if r["coef_rel_err"] is not None]
        pooled[m] = {
            "n_runs": len(sub),
            "support_f1_mean": round(float(np.mean([r["support_f1"] for r in sub])), 4),
            "exact_support_pct": round(100.0 * float(np.mean([r["exact_support"] for r in sub])), 2),
            "coef_rel_err_median": round(float(np.median(errs)), 5) if errs else None,
            "vpt_lyap_mean": round(float(np.mean([r["vpt_lyap"] for r in sub])), 4),
            "wasserstein_mean": round(float(np.mean([r["wasserstein_dist"] for r in sub])), 4),
            "psd_dist_mean": round(float(np.mean([r["psd_dist"] for r in sub])), 4),
            "stable_rollout_pct": round(100.0 * float(np.mean([r["stable_rollout"] for r in sub])), 2),
            "median_fit_sec": round(float(np.median([r["fit_sec"] for r in sub])), 4),
        }

    # Exact paired two-sided Wilcoxon across 25 independent systems (averaged over 4 noises x 3 seeds per system)
    sys_names = [sm["system"] for sm in sys_metas]

    def sys_vec(method: str, key: str, noises: Tuple[float, ...] = NOISE_LEVELS) -> np.ndarray:
        vals = []
        for sn in sys_names:
            vals.append(float(np.mean([r[key] for r in all_rows if r["system"] == sn and r["method"] == method and r["noise"] in noises])))
        return np.array(vals, dtype=np.float64)

    wilcoxon_tests: Dict[str, Any] = {"all_4_noises": {}, "noisy_3_levels": {}}
    for scope, nset in [("all_4_noises", NOISE_LEVELS), ("noisy_3_levels", (0.001, 0.01, 0.05))]:
        p_f1 = sys_vec("BW_CHAOS_PRISM", "support_f1", nset)
        p_vpt = sys_vec("BW_CHAOS_PRISM", "vpt_lyap", nset)
        p_w = sys_vec("BW_CHAOS_PRISM", "wasserstein_dist", nset)
        for other in methods[1:]:
            entry: Dict[str, Any] = {
                "vpt_lyap": _paired_wilcoxon(p_vpt, sys_vec(other, "vpt_lyap", nset), higher_is_better=True),
                "wasserstein_dist": _paired_wilcoxon(p_w, sys_vec(other, "wasserstein_dist", nset), higher_is_better=False),
            }
            if other in sym_only:
                entry["support_f1"] = _paired_wilcoxon(p_f1, sys_vec(other, "support_f1", nset), higher_is_better=True)
            wilcoxon_tests[scope][other] = entry

    summary = {
        "engine": "BW-CHAOS-PRISM (25 Canonical Chaotic & Nonlinear Dynamical Systems x 4 Noise Levels x 3 Seeds)",
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "n_systems": len(systems),
        "noise_levels": list(NOISE_LEVELS),
        "seeds": list(SEEDS),
        "total_runs": len(all_rows),
        "systems_metadata": sys_metas,
        "pooled_300_runs": pooled,
        "by_noise_level": by_noise,
        "paired_wilcoxon_25_systems": wilcoxon_tests,
    }

    with open(os.path.join(RES_DIR, "chaos_prism_runs.json"), "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    with open(os.path.join(RES_DIR, "chaos_prism_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ BW-CHAOS-PRISM 25-SYSTEM SUMMARY (POOLED 300 RUNS/METHOD) ================", flush=True)
    for m in methods:
        p = pooled[m]
        print(
            f"  {m:<22} | F1={p['support_f1_mean']:.4f} | Exact={p['exact_support_pct']:5.2f}% | "
            f"MedCoefErr={str(p['coef_rel_err_median']):<8} | VPT={p['vpt_lyap_mean']:5.2f} LT | "
            f"Wass={p['wasserstein_mean']:.4f} | PSD={p['psd_dist_mean']:.4f} | Stable={p['stable_rollout_pct']:5.1f}%",
            flush=True,
        )
    print("\n--- BY NOISE LEVEL (BW_CHAOS_PRISM vs STLSQ / SR3 / Ensemble / ESN / MLP) ---", flush=True)
    for nl in NOISE_LEVELS:
        print(f"  noise={nl}:", flush=True)
        for m in methods:
            b = by_noise[str(nl)][m]
            print(
                f"    {m:<22} | F1={b['support_f1_mean']:.4f}+/-{b['support_f1_std']:.4f} | "
                f"Exact={b['exact_support_pct']:5.2f}% | VPT={b['vpt_lyap_mean']:5.2f} LT | Wass={b['wasserstein_mean']:.4f}",
                flush=True,
            )
    print(f"\nTotal wall time: {summary['total_wall_sec']}s. Saved -> results/chaos_prism_summary.json", flush=True)


if __name__ == "__main__":
    main()
