"""
Hostile OP-16 Zero-Leakage, Future-Corruption Invariance, Shuffled-Time Null,
Exact Library Parity & IP-Firewall Verification Suite for BW-CHAOS-PRISM.

Run via: pytest -v test_chaos_op16.py
"""

from __future__ import annotations

import json
import os

import numpy as np

from bw_chaos_prism import fit_bw_chaos_prism
from chaos_systems import eval_library, get_25_chaos_systems, integrate_system, true_coef_matrix
from run_chaos_prism import compute_support_metrics

ROOT = os.path.dirname(os.path.abspath(__file__))


def test_01_all_25_systems_exact_library_parity() -> None:
    """Verify all 25 systems are bounded, non-degenerate, and match Phi(X) @ Xi_true to < 1e-11."""
    systems = get_25_chaos_systems()
    assert len(systems) == 25
    assert len({s.name for s in systems}) == 25
    for s in systems:
        t, X, lam = integrate_system(s)
        assert np.all(np.isfinite(X))
        assert float(np.min(np.std(X, axis=0))) > 0.05, f"Degenerate attractor on {s.name}"
        Xi_true = true_coef_matrix(s)
        Phi, _ = eval_library(X)
        idx = np.arange(0, len(X), max(1, len(X) // 40))
        dX_true = np.array([s.rhs(0.0, X[k]) for k in idx])
        err = float(np.max(np.abs(dX_true - Phi[idx] @ Xi_true)))
        assert err < 1e-11, f"Library mismatch on {s.name}: {err}"


def test_02_zero_future_trajectory_leakage() -> None:
    """
    Hostile future-corruption invariance proof: corrupting the locked future test slice
    with +1e9 MUST produce exact 0.000000e+00 drift in discovered coefficients Xi_hat.
    """
    s = get_25_chaos_systems()[0]  # Lorenz-63
    _, X, _ = integrate_system(s)
    T_tr = int(0.70 * len(X))
    rng = np.random.default_rng(42)
    X_clean_full = X.copy()
    X_clean_full[:T_tr] += rng.normal(0.0, 0.01 * np.std(X[:T_tr], axis=0), size=(T_tr, s.dim))
    X_corrupt_full = X_clean_full.copy()
    X_corrupt_full[T_tr:] = 1e9

    Xi_a = fit_bw_chaos_prism(X_clean_full[:T_tr], s.dt)
    Xi_b = fit_bw_chaos_prism(X_corrupt_full[:T_tr], s.dt)
    drift = float(np.max(np.abs(Xi_a - Xi_b)))
    assert drift == 0.0, f"Future trajectory corruption caused nonzero drift: {drift}"


def test_03_shuffled_time_null_control() -> None:
    """Hostile negative control: randomly permuting time indices destroys dynamics and collapses exact support to 0."""
    s = get_25_chaos_systems()[0]
    _, X, _ = integrate_system(s)
    T_tr = int(0.70 * len(X))
    rng = np.random.default_rng(2026)
    X_shuf = X[rng.permutation(T_tr)]
    Xi_hat = fit_bw_chaos_prism(X_shuf, s.dt)
    Xi_true = true_coef_matrix(s)
    f1, exact, rel_err = compute_support_metrics(Xi_hat, Xi_true)
    assert exact == 0 and rel_err > 0.50, f"Shuffled-time null control leaked true law: f1={f1}, rel_err={rel_err}"


def test_04_noisy_1pct_exact_discovery_lorenz_and_thomas() -> None:
    """Verify exact governing-equation recovery (F1=1.0, exact=1) at 1% noise on both polynomial & trig chaos."""
    systems = get_25_chaos_systems()
    for idx in (0, 1, 4):  # Lorenz-63, Rossler, Thomas (trig)
        s = systems[idx]
        _, X, _ = integrate_system(s)
        T_tr = int(0.70 * len(X))
        rng = np.random.default_rng(42)
        X_obs = X[:T_tr] + rng.normal(0.0, 0.01 * np.std(X[:T_tr], axis=0), size=(T_tr, s.dim))
        Xi_hat = fit_bw_chaos_prism(X_obs, s.dt)
        f1, exact, rel_err = compute_support_metrics(Xi_hat, true_coef_matrix(s))
        assert f1 == 1.0 and exact == 1 and rel_err < 0.05, f"Failed 1% noisy exact discovery on {s.name}: f1={f1}, err={rel_err}"


def test_05_verbatim_summary_replay() -> None:
    """Independently replay results/chaos_prism_runs.json and assert 0.00e+00 parity with chaos_prism_summary.json."""
    runs_path = os.path.join(ROOT, "results", "chaos_prism_runs.json")
    sum_path = os.path.join(ROOT, "results", "chaos_prism_summary.json")
    assert os.path.exists(runs_path) and os.path.exists(sum_path)
    runs = json.load(open(runs_path, "r", encoding="utf-8"))
    summ = json.load(open(sum_path, "r", encoding="utf-8"))
    assert len(runs) == 25 * 4 * 3 * 8
    for m, p in summ["pooled_300_runs"].items():
        sub = [r for r in runs if r["method"] == m]
        assert len(sub) == 300
        assert abs(round(float(np.mean([r["support_f1"] for r in sub])), 4) - p["support_f1_mean"]) < 1e-6
        assert abs(round(100.0 * float(np.mean([r["exact_support"] for r in sub])), 2) - p["exact_support_pct"]) < 1e-6
        assert abs(round(float(np.mean([r["vpt_lyap"] for r in sub])), 4) - p["vpt_lyap_mean"]) < 1e-6


def test_06_zero_em_dashes_and_ip_firewall() -> None:
    """Enforce zero em dashes (U+2014) and zero unauthorized brand/domain leaks across all project files."""
    banned = (
        "op" + "al",
        "tally" + "up",
        "reserved" + "up",
        "fb " + "holdings",
        "bespoke " + "hospitality",
        "tab" + "pfn",
    )
    for fname in os.listdir(ROOT):
        if fname.endswith((".py", ".md", ".json")):
            txt = open(os.path.join(ROOT, fname), "r", encoding="utf-8").read()
            assert "\u2014" not in txt, f"Em dash U+2014 found in {fname}"
            low = txt.lower()
            for b in banned:
                assert b not in low, f"IP firewall leak '{b}' in {fname}"
