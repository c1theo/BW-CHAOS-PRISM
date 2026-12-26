# BW-CHAOS-PRISM

**Period-Locked Multi-Scale Weak-Form Integration & Overlap-Corrected Backward-IRLS-BIC for Noise-Robust Chaotic Governing-Equation Discovery (`Apache-2.0`)**

**Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai), Birmingham, United Kingdom)  
**Preprint:** [`BW_CHAOS_PRISM_PREPRINT.pdf`](BW_CHAOS_PRISM_PREPRINT.pdf) (CC-BY-4.0)

---

## Headline Results Across `25` Canonical Chaotic & Nonlinear ODEs (`2,400` Verified Runs)

Evaluated across `25` canonical `DOP853` (`rtol=1e-12, atol=1e-14`) chaotic and nonlinear ODE systems (`Lorenz-63`, `Rossler`, `Chen`, `Chua`, `Thomas`, `Halvorsen`, `Aizawa`, `Dadras`, `Rabinovich-Fabrikant`, `Sprott-B/D/F`, `Genesio-Tesi`, `Nose-Hoover`, `Burke-Shaw`, `Hadley`, `Rucklidge`, `Sakarya`, `Arneodo`, `Hindmarsh-Rose`, `FitzHugh-Nagumo`, `Van der Pol`, `4D Bounded Duffing`, `3D Lotka-Volterra`, `Double-Well Oscillator`) x `4` observation noise levels `{0.0, 0.001, 0.01, 0.05}` x `3` seeds (`300` trajectories/method, chronological `70/30` split, exact `0.000000e+00` future-corruption drift):

| Method (`300` Traj/Method) | Support `F1` | `100%` Exact (%) | Med. Coef Err | Mean `VPT` (`LT`) | Wasserstein-1 | Log-PSD | 25-Sys Wilcoxon `p` (`F1` / `VPT` / `Wass`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BW_CHAOS_PRISM`** | **`0.8779`** | **`70.33%`** | **`0.00067`** | **`3.1736`** | `0.1006` | `0.2012` | Baseline (`#1` vs all 5 canonical baselines) |
| `Abl_NoSpectralDenoise` | `0.8695` | `69.33%` | `0.00078` | `3.1483` | **`0.0819`** | **`0.1786`** | `0.508` / `0.181` / `0.731` (NS) |
| `Abl_NoWeakForm` | `0.7647` | `47.67%` | `0.03168` | `2.1728` | `0.2843` | `0.4066` | **`1.86e-4` / `2.35e-5` / `4.17e-7`** |
| `STLSQ_SINDy` (Brunton 2016) | `0.7690` | `48.33%` | `0.01493` | `2.3883` | `0.2469` | `0.4997` | **`6.81e-4` / `5.26e-4` / `6.13e-3`** |
| `Ensemble_SINDy` (Fasel 2022) | `0.7721` | `47.33%` | `0.03410` | `2.4637` | `0.2539` | `0.4261` | **`1.16e-3` / `1.14e-3` / `1.05e-2`** |
| `SR3_SINDy` (Zheng 2019) | `0.3930` | `0.00%` | `0.46520` | `1.8025` | `0.8273` | `0.8325` | **`5.96e-8` / `3.28e-6` / `4.54e-5`** |
| `ESN_Reservoir` (Pathak 2018) | `0.0000` | `0.00%` | N/A | `1.5721` | `0.2249` | `0.2980` | N/A / **`1.29e-4`** / **`6.73e-3`** |
| `MLP_Stepper` (2x64 tanh) | `0.0000` | `0.00%` | N/A | `0.1287` | `2.1085` | `2.1148` | N/A / **`5.96e-8`** / **`5.96e-8`** |

![BW-CHAOS-PRISM Dashboard](results/chaos_prism_dashboard.png)

## Reproducibility & Verification

```bash
pip install numpy scipy scikit-learn matplotlib pytest
pytest -v test_chaos_op16.py
```

## License

Code: **Apache-2.0** (`LICENSE`). Preprint & figures: **CC-BY-4.0**.
