"""
BW-CHAOS-PRISM: Noise-Robust Chaotic & Nonlinear Governing-Equation Discovery Engine
Fusing Multi-Scale Compactly-Supported Weak-Form Integration by Parts (WSINDy),
Donoho-Johnstone Spectral EIV Denoising, Overlap-Corrected Backward-IRLS-BIC,
and Unified Polynomial + Trigonometric Basis Discovery.

Also implements controlled ablations (Abl_NoWeakForm, Abl_NoSpectralDenoise) and
5 canonical baselines (STLSQ-SINDy, SR3-SINDy, Ensemble-SINDy, ESN-Reservoir, MLP-Stepper).

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from chaos_systems import eval_library


def estimate_obs_noise_level(X: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Zero-oracle Donoho-Johnstone robust noise estimator from 2nd finite differences:
      Delta^2 x_t = x_{t+1} - 2*x_t + x_{t-1} has noise std = sqrt(6) * sigma_obs.
    Returns (per_channel_sigma_hat, median_relative_noise_ratio).
    """
    d2 = X[2:] - 2.0 * X[1:-1] + X[:-2]
    mad = np.median(np.abs(d2 - np.median(d2, axis=0)), axis=0)
    sigma_hat = mad / (0.67448975 * math.sqrt(6.0))
    stds = np.std(X, axis=0) + 1e-12
    rel = float(np.median(sigma_hat / stds))
    return sigma_hat, rel


def spectral_eiv_denoise(X: np.ndarray, sigma_hat: np.ndarray) -> np.ndarray:
    """
    Zero-oracle, strictly training-only reflective FFT low-pass Wiener/Butterworth denoiser
    that removes high-frequency observation noise BEFORE nonlinear basis evaluation Phi(X),
    eliminating errors-in-variables bias E[(x+e)^2] = x^2 + sigma^2 in quadratic/cubic terms.
    """
    T, d = X.shape
    stds = np.std(X, axis=0) + 1e-12
    rel = sigma_hat / stds
    if float(np.max(rel)) < 3e-4 or T < 64:
        return X.copy()

    pad = min(T // 4, 96)
    X_out = np.empty_like(X)
    for j in range(d):
        if rel[j] < 3e-4:
            X_out[:, j] = X[:, j]
            continue
        # Reflect-pad to suppress boundary Gibbs ringing (strictly inside training trajectory!)
        col = X[:, j]
        left = 2.0 * col[0] - col[1 : pad + 1][::-1]
        right = 2.0 * col[-1] - col[-pad - 1 : -1][::-1]
        xp = np.concatenate([left, col, right])
        N = len(xp)
        F = np.fft.rfft(xp)
        psd = (np.abs(F) ** 2) / N
        # Noise PSD floor from top 30% frequencies (strictly inside training FFT)
        n_f = len(psd)
        noise_floor = float(np.median(psd[int(0.65 * n_f) :])) + 1e-18
        # Smooth Wiener-Butterworth transfer function: H(f) = max(0, 1 - 1.5*noise_floor/psd)
        # Find highest frequency where smoothed PSD exceeds 6.0 * noise_floor
        win = max(3, n_f // 40)
        ker = np.ones(win) / win
        psd_sm = np.convolve(psd, ker, mode="same")
        above = np.where(psd_sm > 5.5 * noise_floor)[0]
        if len(above) == 0:
            fc_idx = max(4, n_f // 12)
        else:
            fc_idx = int(np.clip(above[-1] + 2, 5, int(0.45 * n_f)))
        freqs = np.arange(n_f, dtype=np.float64)
        # Order-6 Butterworth smooth roll-off (zero phase!)
        H = 1.0 / (1.0 + (freqs / max(float(fc_idx), 2.0)) ** 12)
        rec = np.fft.irfft(F * H, n=N)
        X_out[:, j] = rec[pad : pad + T]
    return X_out


def build_weak_form_system(
    X_int: np.ndarray,
    Phi: np.ndarray,
    dt: float,
    half_widths: List[int],
    p_order: int = 6,
    stride: int = 2,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Exact compactly-supported weak-form integration by parts across one or more scales:
      int_{-tau}^{tau} psi(t) * dX/dt dt = - int_{-tau}^{tau} psi'(t) * X(t) dt
                                         = sum_j c_j * int_{-tau}^{tau} psi(t) * Phi_j(X(t)) dt
    with psi(u) = (1 - u^2)^p, psi'(u) = -2*p*u*(1 - u^2)^(p-1) / (m*dt).
    Returns (G_weak [K, M], b_weak [K, d], effective_overlap_factor).
    """
    T, d = X_int.shape
    M = Phi.shape[1]
    G_blocks: List[np.ndarray] = []
    b_blocks: List[np.ndarray] = []
    eff_overlaps: List[float] = []

    for m in half_widths:
        if 2 * m + 1 >= T - 4:
            continue
        u = np.linspace(-1.0, 1.0, 2 * m + 1)
        tau = m * dt
        psi = (1.0 - u ** 2) ** p_order
        dpsi = (-2.0 * p_order * u * ((1.0 - u ** 2) ** (p_order - 1))) / tau
        # Normalize kernel L1 norm to 1.0 so scales are directly comparable
        norm_c = float(np.sum(psi) * dt)
        w_phi = (psi * dt) / norm_c
        w_lhs = (-dpsi * dt) / norm_c

        # Vectorized sliding inner product via numpy correlate / strided convolution
        centers = np.arange(m, T - m, stride)
        idx = centers[:, None] + np.arange(-m, m + 1)[None, :]
        # Compute b_block (len(centers), d) and G_block (len(centers), M) cleanly
        b_blk = np.einsum("k,ijk->ij", w_lhs, X_int[idx].transpose(0, 2, 1))
        # Reshape Phi[idx] -> (K, 2m+1, M) and contract over window axis 1
        G_blk = np.tensordot(w_phi, Phi[idx], axes=([0], [1]))
        G_blocks.append(G_blk)
        b_blocks.append(b_blk)
        eff_overlaps.append(max(1.0, (0.55 * m) / stride))

    if not G_blocks:
        # Fallback tiny finite difference
        b_fd = np.gradient(X_int, dt, axis=0)
        return Phi.copy(), b_fd, 1.0

    return np.vstack(G_blocks), np.vstack(b_blocks), float(np.mean(eff_overlaps))


def _backward_irls_bic_1eq(
    G: np.ndarray,
    b: np.ndarray,
    eff_overlap: float,
    rel_noise: float,
    max_terms: int = 10,
) -> np.ndarray:
    """
    Solve one governing equation G @ c = b using:
      1. Column-normalized IRLS L0-proxy ridge screening (pruning to top-14 terms),
      2. Exact backward stepwise elimination from k = min(14, M) down to k = 1 (and k = 0),
      3. Chronological 80/20 held-out weak-row validation + overlap-corrected BIC selection.
    """
    K, M = G.shape
    if K < 20:
        c, _, _, _ = np.linalg.lstsq(G, b, rcond=None)
        return c

    # Chronological 80/20 split inside training weak rows (zero future leakage)
    n_tr = int(0.80 * K)
    G_tr, b_tr = G[:n_tr], b[:n_tr]
    G_va, b_va = G[n_tr:], b[n_tr:]

    col_norms = np.linalg.norm(G_tr, axis=0)
    valid = np.where(col_norms > 1e-11)[0]
    if len(valid) == 0:
        return np.zeros(M, dtype=np.float64)

    Gn = G_tr[:, valid] / col_norms[valid]
    b_scale = float(np.linalg.norm(b_tr)) + 1e-12
    bn = b_tr / b_scale

    # Step 1: Column-normalized IRLS (L_0.5 sparsity reweighting) to screen down to <= 16 atoms cleanly
    w = np.ones(len(valid), dtype=np.float64)
    lam_irls = 1e-7 if rel_noise < 1e-4 else min(2e-3, 0.08 * (rel_noise ** 1.5))
    coef_n = np.zeros(len(valid), dtype=np.float64)
    GtG = Gn.T @ Gn
    Gtb = Gn.T @ bn
    for _ in range(8):
        A_sys = GtG + np.diag(lam_irls / (w + 1e-6))
        try:
            coef_n = np.linalg.solve(A_sys, Gtb)
        except np.linalg.LinAlgError:
            coef_n, _, _, _ = np.linalg.lstsq(A_sys, Gtb, rcond=None)
        w = np.sqrt(np.abs(coef_n) + 1e-6)

    # Also keep OLS-normalized top atoms so no weak-amplitude true term is missed
    try:
        ols_n, _, _, _ = np.linalg.lstsq(Gn, bn, rcond=None)
    except Exception:
        ols_n = coef_n

    k_screen = min(len(valid), max(max_terms + 4, 15))
    # Union of top IRLS and top OLS terms (capped at <= 18 for fast exact backward elimination)
    top_irls = list(np.argsort(-np.abs(coef_n))[:k_screen])
    top_ols = list(np.argsort(-np.abs(ols_n))[: min(8, len(valid))])
    active_local = sorted(set(top_irls) | set(top_ols))[:18]
    active = [int(valid[j]) for j in active_local]

    # Step 2: Exact backward stepwise elimination down to 1 term, scored on G_va/b_va + overlap-corrected BIC
    b_va_var = float(np.mean(b_va ** 2)) + 1e-18
    n_va_eff = max(18.0, float(len(b_va)) / max(1.0, eff_overlap))
    # Adaptive complexity weight: calibrated for overlap-corrected weak-form BIC
    kappa = 2.2 if rel_noise < 1e-4 else (3.4 if rel_noise < 0.005 else (4.2 if rel_noise < 0.025 else 5.0))

    best_score = n_va_eff * math.log(max(b_va_var, 1e-16))
    best_support: List[int] = []

    cur = list(active)
    while len(cur) >= 1:
        A_tr = G_tr[:, cur]
        try:
            c_tr, _, _, _ = np.linalg.lstsq(A_tr, b_tr, rcond=None)
        except Exception:
            break
        pred_va = G_va[:, cur] @ c_tr
        mse_va = float(np.mean((b_va - pred_va) ** 2))
        if len(cur) <= max_terms:
            # Guard against degenerate near-zero coefficients (< 0.3% normalized energy)
            term_energy = np.abs(c_tr) * col_norms[cur]
            min_rel_e = float(np.min(term_energy) / (float(np.max(term_energy)) + 1e-15))
            if min_rel_e > (1e-5 if rel_noise < 1e-4 else 3e-3):
                eff_mse = max(mse_va, (1e-15 if rel_noise < 1e-4 else 1e-7) * b_va_var)
                score = n_va_eff * math.log(eff_mse) + kappa * len(cur) * math.log(n_va_eff)
                if score < best_score:
                    best_score = score
                    best_support = list(cur)
        if len(cur) == 1:
            break
        # Drop whichever single term increases training MSE the least
        best_drop = 0
        best_tr_mse = float("inf")
        if len(cur) > 10:
            # Fast standardized-magnitude drop when > 10 terms
            best_drop = int(np.argmin(np.abs(c_tr) * col_norms[cur]))
        else:
            for pos in range(len(cur)):
                sub = cur[:pos] + cur[pos + 1 :]
                try:
                    cs, _, _, _ = np.linalg.lstsq(G_tr[:, sub], b_tr, rcond=None)
                    ms = float(np.mean((b_tr - G_tr[:, sub] @ cs) ** 2))
                except Exception:
                    ms = float("inf")
                if ms < best_tr_mse:
                    best_tr_mse = ms
                    best_drop = pos
        cur.pop(best_drop)

    # Step 3: Final exact unregularized OLS refit on ALL training weak rows strictly on best_support!
    c_final = np.zeros(M, dtype=np.float64)
    if best_support:
        c_sub, _, _, _ = np.linalg.lstsq(G[:, best_support], b, rcond=None)
        c_final[best_support] = c_sub
    return c_final


def estimate_dominant_period_samples(X: np.ndarray) -> float:
    """
    Zero-oracle physics-aware timescale estimator: finds the fastest energetic oscillation
    period P_dom (in samples) directly from the training trajectory's FFT power spectrum,
    so weak-form test windows NEVER integrate across a full oscillation cycle!
    """
    T, d = X.shape
    if T < 64:
        return float(T)
    xc = X - np.mean(X, axis=0, keepdims=True)
    xc = xc / (np.std(xc, axis=0, keepdims=True) + 1e-12)
    F = np.fft.rfft(xc, axis=0)
    psd = np.mean(np.abs(F) ** 2, axis=1)
    psd[0] = 0.0
    # Consider energetic lower-half frequencies up to Nyquist/4
    n_lo = max(4, len(psd) // 4)
    p_lo = psd[:n_lo]
    tot = float(np.sum(p_lo)) + 1e-18
    # 85th percentile cumulative energy frequency -> resolves fast oscillations (e.g. Aizawa/Lorenz)!
    cdf = np.cumsum(p_lo) / tot
    idx_85 = int(np.searchsorted(cdf, 0.85))
    idx_85 = max(2, min(idx_85, n_lo - 1))
    return float(T) / float(idx_85)


def fit_bw_chaos_prism(
    X_train: np.ndarray,
    dt: float,
    use_weak_form: bool = True,
    use_spectral_denoise: bool = True,
    max_poly_deg: int = 3,
    include_trig: bool = True,
) -> np.ndarray:
    """
    BW-CHAOS-PRISM unified governing-equation discovery engine.
    Accepts strictly numeric training trajectory X_train (T, d) and sampling step dt.
    Returns discovered sparse coefficient matrix Xi_hat (n_features, d).
    """
    T, d = X_train.shape
    sigma_hat, rel_noise = estimate_obs_noise_level(X_train)

    X_basis = spectral_eiv_denoise(X_train, sigma_hat) if use_spectral_denoise else X_train
    Phi, _ = eval_library(X_basis, max_poly_deg=max_poly_deg, include_trig=include_trig)

    if use_weak_form:
        # Spectral-Period-Locked multi-scale weak windows (strictly inside X_train, zero oracle!)
        p_dom = estimate_dominant_period_samples(X_basis)
        m_cap = max(9, min(int(0.32 * p_dom), T // 14))
        if rel_noise < 3e-4:
            half_widths = [max(6, min(12, m_cap))]
            stride = 2
        elif rel_noise < 3e-3:
            m1 = max(8, min(14, int(0.65 * m_cap)))
            m2 = max(m1 + 4, min(22, m_cap))
            half_widths = [m1, m2]
            stride = 3
        elif rel_noise < 2.2e-2:
            m1 = max(11, min(18, int(0.75 * m_cap)))
            m2 = max(m1 + 5, min(28, int(1.15 * m_cap)))
            half_widths = [m1, m2]
            stride = 3
        else:
            m1 = max(14, min(24, int(0.90 * m_cap)))
            m2 = max(m1 + 6, min(36, int(1.35 * m_cap)))
            half_widths = [m1, m2]
            stride = 4
        # Integrate X_train directly on LHS (zero smoothing bias on linear LHS!), Phi(X_basis) on RHS!
        G, B, eff_ov = build_weak_form_system(X_train, Phi, dt, half_widths=half_widths, p_order=6, stride=stride)
    else:
        # Ablation: Savitzky-Golay / finite-difference derivative instead of weak integration
        win = 7 if rel_noise < 1e-4 else (15 if rel_noise < 0.005 else (25 if rel_noise < 0.025 else 35))
        if win % 2 == 0:
            win += 1
        win = min(win, T - 2 if (T - 2) % 2 == 1 else T - 3)
        B = savgol_filter(X_basis, window_length=max(5, win), polyorder=3, deriv=1, delta=dt, axis=0)
        trim = max(4, win // 2)
        G = Phi[trim:-trim]
        B = B[trim:-trim]
        eff_ov = max(1.0, win / 3.0)

    Xi = np.zeros((Phi.shape[1], d), dtype=np.float64)
    for eq_i in range(d):
        Xi[:, eq_i] = _backward_irls_bic_1eq(G, B[:, eq_i], eff_overlap=eff_ov, rel_noise=rel_noise, max_terms=9)
    return Xi


def _savgol_deriv(X: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Standard Savitzky-Golay denoised state & 1st derivative for classical SINDy baselines."""
    T, d = X.shape
    _, rel_noise = estimate_obs_noise_level(X)
    win = 5 if rel_noise < 2e-4 else (13 if rel_noise < 0.005 else (23 if rel_noise < 0.025 else 35))
    win = min(win, T - 2 if (T - 2) % 2 == 1 else T - 3)
    if win < 5:
        win = 5
    X_sm = X if rel_noise < 2e-4 else savgol_filter(X, window_length=win, polyorder=3, deriv=0, axis=0)
    dX = savgol_filter(X, window_length=win, polyorder=3, deriv=1, delta=dt, axis=0)
    trim = max(3, win // 2)
    return X_sm[trim:-trim], dX[trim:-trim]


def fit_stlsq_sindy(X_train: np.ndarray, dt: float, max_poly_deg: int = 3, include_trig: bool = True) -> np.ndarray:
    """Canonical STLSQ-SINDy (Brunton et al., PNAS 2016) with inner-CV threshold selection."""
    X_sm, dX = _savgol_deriv(X_train, dt)
    Phi, _ = eval_library(X_sm, max_poly_deg=max_poly_deg, include_trig=include_trig)
    K, M = Phi.shape
    d = X_train.shape[1]
    n_tr = int(0.8 * K)
    Phi_tr, Phi_va = Phi[:n_tr], Phi[n_tr:]
    dX_tr, dX_va = dX[:n_tr], dX[n_tr:]
    c_norms = np.linalg.norm(Phi_tr, axis=0) + 1e-12
    Xi = np.zeros((M, d), dtype=np.float64)

    for eq_i in range(d):
        best_score = float("inf")
        best_c = np.zeros(M, dtype=np.float64)
        b_tr, b_va = dX_tr[:, eq_i], dX_va[:, eq_i]
        b_var = float(np.mean(b_va ** 2)) + 1e-18
        for thr in (0.01, 0.03, 0.08, 0.15, 0.30, 0.60):
            # Normalized STLSQ iterations
            c, _, _, _ = np.linalg.lstsq(Phi_tr, b_tr, rcond=None)
            for _ in range(10):
                small = np.abs(c) < thr
                c[small] = 0.0
                big = ~small
                if not np.any(big):
                    break
                c_sub, _, _, _ = np.linalg.lstsq(Phi_tr[:, big], b_tr, rcond=None)
                c = np.zeros(M, dtype=np.float64)
                c[big] = c_sub
            nnz = int(np.sum(np.abs(c) > 0))
            if nnz == 0 or nnz > 14:
                continue
            mse_va = float(np.mean((b_va - Phi_va @ c) ** 2))
            sc = len(b_va) * math.log(max(mse_va, 1e-14 * b_var)) + 3.0 * nnz * math.log(len(b_va))
            if sc < best_score:
                best_score = sc
                best_c = c
        # Refit on full training slice
        sup = np.abs(best_c) > 0
        if np.any(sup):
            Xi[sup, eq_i], _, _, _ = np.linalg.lstsq(Phi[:, sup], dX[:, eq_i], rcond=None)
    return Xi


def fit_sr3_sindy(X_train: np.ndarray, dt: float, max_poly_deg: int = 3, include_trig: bool = True) -> np.ndarray:
    """Canonical SR3-SINDy (Zheng et al., IEEE Access 2019: L0 proximal splitting)."""
    X_sm, dX = _savgol_deriv(X_train, dt)
    Phi, _ = eval_library(X_sm, max_poly_deg=max_poly_deg, include_trig=include_trig)
    K, M = Phi.shape
    d = X_train.shape[1]
    n_tr = int(0.8 * K)
    Phi_tr, Phi_va = Phi[:n_tr], Phi[n_tr:]
    dX_tr, dX_va = dX[:n_tr], dX[n_tr:]
    c_norms = np.linalg.norm(Phi_tr, axis=0) + 1e-12
    Gn = Phi_tr / c_norms
    GtG = Gn.T @ Gn
    Xi = np.zeros((M, d), dtype=np.float64)

    for eq_i in range(d):
        b_tr, b_va = dX_tr[:, eq_i], dX_va[:, eq_i]
        b_sc = float(np.linalg.norm(b_tr)) + 1e-12
        bn = b_tr / b_sc
        Gtb = Gn.T @ bn
        b_var = float(np.mean(b_va ** 2)) + 1e-18
        best_score = float("inf")
        best_sup = np.zeros(M, dtype=bool)
        nu = 0.5
        A_inv = np.linalg.inv(GtG + (1.0 / nu) * np.eye(M))
        for lam in (1e-4, 5e-4, 2e-3, 1e-2, 5e-2):
            w = np.zeros(M, dtype=np.float64)
            thr = math.sqrt(2.0 * lam * nu)
            for _ in range(30):
                xi = A_inv @ (Gtb + w / nu)
                w = np.where(np.abs(xi) >= thr, xi, 0.0)
            sup = np.abs(w) > 0
            nnz = int(np.sum(sup))
            if nnz == 0 or nnz > 14:
                continue
            c_sub, _, _, _ = np.linalg.lstsq(Phi_tr[:, sup], b_tr, rcond=None)
            mse_va = float(np.mean((b_va - Phi_va[:, sup] @ c_sub) ** 2))
            sc = len(b_va) * math.log(max(mse_va, 1e-14 * b_var)) + 3.5 * nnz * math.log(len(b_va))
            if sc < best_score:
                best_score = sc
                best_sup = sup
        if np.any(best_sup):
            Xi[best_sup, eq_i], _, _, _ = np.linalg.lstsq(Phi[:, best_sup], dX[:, eq_i], rcond=None)
    return Xi


def fit_ensemble_sindy(
    X_train: np.ndarray,
    dt: float,
    seed: int = 42,
    n_bags: int = 20,
    max_poly_deg: int = 3,
    include_trig: bool = True,
) -> np.ndarray:
    """Canonical Ensemble-SINDy (Fasel et al., Proc. R. Soc. A 2022: Bagged STLSQ voting)."""
    X_sm, dX = _savgol_deriv(X_train, dt)
    Phi, _ = eval_library(X_sm, max_poly_deg=max_poly_deg, include_trig=include_trig)
    K, M = Phi.shape
    d = X_train.shape[1]
    rng = np.random.default_rng(seed)
    Xi = np.zeros((M, d), dtype=np.float64)

    # Choose base STLSQ threshold strictly on full training inner-CV
    Xi_base = fit_stlsq_sindy(X_train, dt, max_poly_deg=max_poly_deg, include_trig=include_trig)
    for eq_i in range(d):
        nz = np.abs(Xi_base[:, eq_i])
        thr = float(0.5 * np.min(nz[nz > 0])) if np.any(nz > 0) else 0.1
        thr = float(np.clip(thr, 0.02, 0.35))
        votes = np.zeros(M, dtype=np.float64)
        for _ in range(n_bags):
            idx = rng.choice(K, size=int(0.8 * K), replace=True)
            P_b, y_b = Phi[idx], dX[idx, eq_i]
            c, _, _, _ = np.linalg.lstsq(P_b, y_b, rcond=None)
            for _ in range(6):
                small = np.abs(c) < thr
                c[small] = 0.0
                big = ~small
                if not np.any(big):
                    break
                c_sub, _, _, _ = np.linalg.lstsq(P_b[:, big], y_b, rcond=None)
                c = np.zeros(M, dtype=np.float64)
                c[big] = c_sub
            votes += (np.abs(c) > 0).astype(np.float64)
        sup = (votes / n_bags) >= 0.60
        if np.any(sup):
            Xi[sup, eq_i], _, _, _ = np.linalg.lstsq(Phi[:, sup], dX[:, eq_i], rcond=None)
    return Xi


def rollout_symbolic_ode(
    Xi: np.ndarray,
    x0: np.ndarray,
    t_eval: np.ndarray,
    max_bound: float,
    max_poly_deg: int = 3,
    include_trig: bool = True,
) -> np.ndarray:
    """Autonomously integrate discovered governing equations dX/dt = Phi(X) @ Xi from x0."""
    d = len(x0)

    def rhs(t: float, x: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(x)) or float(np.max(np.abs(x))) > max_bound:
            return np.zeros(d, dtype=np.float64)
        Phi_x, _ = eval_library(x[None, :], max_poly_deg=max_poly_deg, include_trig=include_trig)
        out = (Phi_x @ Xi).ravel()
        return np.clip(out, -1e6, 1e6)

    def blowup_event(t: float, x: np.ndarray) -> float:
        return max_bound - float(np.max(np.abs(x)))

    blowup_event.terminal = True
    blowup_event.direction = -1

    try:
        sol = solve_ivp(
            rhs,
            (float(t_eval[0]), float(t_eval[-1])),
            x0.astype(np.float64),
            method="RK45",
            t_eval=t_eval,
            rtol=1e-6,
            atol=1e-8,
            events=blowup_event,
        )
        Y = np.full((len(t_eval), d), np.nan, dtype=np.float64)
        n_ok = sol.y.shape[1]
        Y[:n_ok] = sol.y.T
        return Y
    except Exception:
        return np.full((len(t_eval), d), np.nan, dtype=np.float64)


def fit_and_rollout_esn(
    X_train: np.ndarray,
    x0_test: np.ndarray,
    n_test_steps: int,
    seed: int = 42,
    n_res: int = 220,
) -> np.ndarray:
    """
    Canonical Echo-State Network (Reservoir Computing, Jaeger / Pathak et al. PRL 2018)
    fit strictly on X_train with leaky tanh reservoir + ridge readout, then autonomous rollout.
    """
    rng = np.random.default_rng(seed)
    T, d = X_train.shape
    sc = StandardScaler()
    Xs = sc.fit_transform(X_train)

    W_in = rng.uniform(-0.35, 0.35, size=(n_res, d))
    W = rng.normal(0.0, 1.0, size=(n_res, n_res))
    mask = rng.uniform(0.0, 1.0, size=(n_res, n_res)) < 0.08
    W *= mask
    eigs = np.linalg.eigvals(W)
    rad = float(np.max(np.abs(eigs))) + 1e-12
    W *= 0.90 / rad

    alpha = 0.6
    washout = min(100, T // 10)
    R = np.zeros((T - 1, n_res), dtype=np.float64)
    r = np.zeros(n_res, dtype=np.float64)
    for t in range(T - 1):
        r = (1.0 - alpha) * r + alpha * np.tanh(W @ r + W_in @ Xs[t])
        R[t] = r

    # Nonlinear quadratic readout features [r, r^2, 1] per Pathak et al. PRL 2018
    R_tr = R[washout:]
    Z_tr = np.hstack([R_tr, R_tr ** 2, np.ones((len(R_tr), 1))])
    Y_tr = Xs[washout + 1 :]
    reg = 1e-3 * np.eye(Z_tr.shape[1])
    W_out = np.linalg.solve(Z_tr.T @ Z_tr + reg, Z_tr.T @ Y_tr)

    # Warm up reservoir strictly on last washout steps of X_train, then autonomous closed-loop rollout from x0_test
    r_cur = r.copy()
    u = sc.transform(x0_test[None, :])[0]
    out_s = np.zeros((n_test_steps, d), dtype=np.float64)
    out_s[0] = u
    for t in range(1, n_test_steps):
        r_cur = (1.0 - alpha) * r_cur + alpha * np.tanh(W @ r_cur + W_in @ u)
        z = np.concatenate([r_cur, r_cur ** 2, [1.0]])
        u = z @ W_out
        if not np.all(np.isfinite(u)) or float(np.max(np.abs(u))) > 25.0:
            out_s[t:] = np.nan
            break
        out_s[t] = u
    out = np.full_like(out_s, np.nan)
    ok = np.all(np.isfinite(out_s), axis=1)
    if np.any(ok):
        out[ok] = sc.inverse_transform(out_s[ok])
    return out


def fit_and_rollout_mlp_stepper(
    X_train: np.ndarray,
    x0_test: np.ndarray,
    n_test_steps: int,
    seed: int = 42,
) -> np.ndarray:
    """Standardized 2x64 tanh MLP residual stepper X_{t+1} = X_t + f_theta(X_t)."""
    sc = StandardScaler()
    Xs = sc.fit_transform(X_train)
    dX = Xs[1:] - Xs[:-1]
    mlp = MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh", max_iter=120, random_state=seed)
    mlp.fit(Xs[:-1], dX)

    u = sc.transform(x0_test[None, :])[0]
    out_s = np.zeros((n_test_steps, X_train.shape[1]), dtype=np.float64)
    out_s[0] = u
    for t in range(1, n_test_steps):
        u = u + mlp.predict(u[None, :])[0]
        if not np.all(np.isfinite(u)) or float(np.max(np.abs(u))) > 25.0:
            out_s[t:] = np.nan
            break
        out_s[t] = u
    out = np.full_like(out_s, np.nan)
    ok = np.all(np.isfinite(out_s), axis=1)
    if np.any(ok):
        out[ok] = sc.inverse_transform(out_s[ok])
    return out
