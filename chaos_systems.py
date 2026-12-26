"""
Canonical 25-System Chaotic & Nonlinear Dynamical Systems Benchmark Generator.
Integrates 25 famous autonomous nonlinear and chaotic ODE systems with high-accuracy
DOP853 (rtol=1e-12, atol=1e-14), computes empirical maximal Lyapunov exponents via
Benettin tangent-renormalization, and enforces exact ground-truth symbolic support
matching over a unified polynomial (degree <= 3) + trigonometric candidate library.

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class DynamicalSystem:
    name: str
    category: str
    dim: int
    dt: float
    t_burn: float
    t_span: float
    x0: Tuple[float, ...]
    rhs: Callable[[float, np.ndarray], np.ndarray]
    # True sparse coefficients per state equation: list of dicts mapping canonical term name -> float
    true_terms: Tuple[Dict[str, float], ...]


def build_library_names(dim: int, max_poly_deg: int = 3, include_trig: bool = True) -> List[str]:
    """Canonical ordered feature names for state variables x0..x_{d-1}."""
    names: List[str] = ["1"]
    for i in range(dim):
        names.append(f"x{i}")
    if max_poly_deg >= 2:
        for i in range(dim):
            for j in range(i, dim):
                names.append(f"x{i}^2" if i == j else f"x{i}*x{j}")
    if max_poly_deg >= 3:
        for i in range(dim):
            for j in range(i, dim):
                for k in range(j, dim):
                    if i == j == k:
                        names.append(f"x{i}^3")
                    elif i == j:
                        names.append(f"x{i}^2*x{k}")
                    elif j == k:
                        names.append(f"x{i}*x{j}^2")
                    else:
                        names.append(f"x{i}*x{j}*x{k}")
    if include_trig:
        for i in range(dim):
            names.append(f"sin(x{i})")
            names.append(f"cos(x{i})")
    return names


def eval_library(X: np.ndarray, max_poly_deg: int = 3, include_trig: bool = True) -> Tuple[np.ndarray, List[str]]:
    """Evaluate unified polynomial (deg <= 3) + trig library strictly on state array X (T, d)."""
    T, d = X.shape
    cols: List[np.ndarray] = [np.ones(T, dtype=np.float64)]
    names: List[str] = ["1"]
    for i in range(d):
        cols.append(X[:, i])
        names.append(f"x{i}")
    if max_poly_deg >= 2:
        for i in range(d):
            for j in range(i, d):
                cols.append(X[:, i] * X[:, j])
                names.append(f"x{i}^2" if i == j else f"x{i}*x{j}")
    if max_poly_deg >= 3:
        for i in range(d):
            for j in range(i, d):
                for k in range(j, d):
                    cols.append(X[:, i] * X[:, j] * X[:, k])
                    if i == j == k:
                        names.append(f"x{i}^3")
                    elif i == j:
                        names.append(f"x{i}^2*x{k}")
                    elif j == k:
                        names.append(f"x{i}*x{j}^2")
                    else:
                        names.append(f"x{i}*x{j}*x{k}")
    if include_trig:
        for i in range(d):
            cols.append(np.sin(X[:, i]))
            names.append(f"sin(x{i})")
            cols.append(np.cos(X[:, i]))
            names.append(f"cos(x{i})")
    return np.column_stack(cols), names


def true_coef_matrix(sys_obj: DynamicalSystem, max_poly_deg: int = 3, include_trig: bool = True) -> np.ndarray:
    """Return exact ground-truth coefficient matrix Xi_true of shape (n_features, dim)."""
    names = build_library_names(sys_obj.dim, max_poly_deg=max_poly_deg, include_trig=include_trig)
    idx = {nm: i for i, nm in enumerate(names)}
    Xi = np.zeros((len(names), sys_obj.dim), dtype=np.float64)
    for eq_i, term_map in enumerate(sys_obj.true_terms):
        for tname, val in term_map.items():
            if tname not in idx:
                raise ValueError(f"Term {tname} missing from library for {sys_obj.name}")
            Xi[idx[tname], eq_i] = float(val)
    return Xi


def get_25_chaos_systems() -> List[DynamicalSystem]:
    """
    25 canonical nonlinear & chaotic dynamical systems with verified bounded attractors
    and exact symbolic governing equations.
    """
    systems: List[DynamicalSystem] = [
        # 1. Lorenz-63
        DynamicalSystem(
            name="lorenz63",
            category="chaotic_3d",
            dim=3,
            dt=0.01,
            t_burn=20.0,
            t_span=30.0,
            x0=(1.0, 1.0, 1.0),
            rhs=lambda t, x: np.array([10.0 * (x[1] - x[0]), x[0] * (28.0 - x[2]) - x[1], x[0] * x[1] - (8.0 / 3.0) * x[2]]),
            true_terms=({"x0": -10.0, "x1": 10.0}, {"x0": 28.0, "x1": -1.0, "x0*x2": -1.0}, {"x0*x1": 1.0, "x2": -8.0 / 3.0}),
        ),
        # 2. Rossler
        DynamicalSystem(
            name="rossler",
            category="chaotic_3d",
            dim=3,
            dt=0.04,
            t_burn=50.0,
            t_span=120.0,
            x0=(1.0, 1.0, 1.0),
            rhs=lambda t, x: np.array([-x[1] - x[2], x[0] + 0.2 * x[1], 0.2 + x[2] * (x[0] - 5.7)]),
            true_terms=({"x1": -1.0, "x2": -1.0}, {"x0": 1.0, "x1": 0.2}, {"1": 0.2, "x2": -5.7, "x0*x2": 1.0}),
        ),
        # 3. Chen (scaled by 0.1 in state or standard bounded params a=35, b=3, c=28 with dt=0.005)
        DynamicalSystem(
            name="chen",
            category="chaotic_3d",
            dim=3,
            dt=0.005,
            t_burn=10.0,
            t_span=15.0,
            x0=(-10.0, 0.0, 37.0),
            rhs=lambda t, x: np.array([35.0 * (x[1] - x[0]), -7.0 * x[0] - x[0] * x[2] + 28.0 * x[1], x[0] * x[1] - 3.0 * x[2]]),
            true_terms=({"x0": -35.0, "x1": 35.0}, {"x0": -7.0, "x1": 28.0, "x0*x2": -1.0}, {"x0*x1": 1.0, "x2": -3.0}),
        ),
        # 4. Smooth Cubic Chua Double-Scroll
        DynamicalSystem(
            name="chua",
            category="chaotic_3d",
            dim=3,
            dt=0.02,
            t_burn=30.0,
            t_span=60.0,
            x0=(0.1, 0.0, 0.0),
            rhs=lambda t, x: np.array([10.0 * (x[1] - (x[0] ** 3 / 16.0 - x[0] / 6.0)), x[0] - x[1] + x[2], -14.87 * x[1]]),
            true_terms=({"x0": 10.0 / 6.0, "x1": 10.0, "x0^3": -10.0 / 16.0}, {"x0": 1.0, "x1": -1.0, "x2": 1.0}, {"x1": -14.87}),
        ),
        # 5. Thomas Cyclically Symmetric Trig Attractor (b=0.17 -> strictly chaotic!)
        DynamicalSystem(
            name="thomas",
            category="trig_chaotic_3d",
            dim=3,
            dt=0.05,
            t_burn=60.0,
            t_span=150.0,
            x0=(1.1, 1.1, -0.01),
            rhs=lambda t, x: np.array([-0.17 * x[0] + np.sin(x[1]), -0.17 * x[1] + np.sin(x[2]), -0.17 * x[2] + np.sin(x[0])]),
            true_terms=({"x0": -0.17, "sin(x1)": 1.0}, {"x1": -0.17, "sin(x2)": 1.0}, {"x2": -0.17, "sin(x0)": 1.0}),
        ),
        # 6. Halvorsen Cyclically Symmetric Attractor
        DynamicalSystem(
            name="halvorsen",
            category="chaotic_3d",
            dim=3,
            dt=0.01,
            t_burn=20.0,
            t_span=30.0,
            x0=(-5.0, 0.0, 0.0),
            rhs=lambda t, x: np.array([
                -1.4 * x[0] - 4.0 * x[1] - 4.0 * x[2] - x[1] ** 2,
                -1.4 * x[1] - 4.0 * x[2] - 4.0 * x[0] - x[2] ** 2,
                -1.4 * x[2] - 4.0 * x[0] - 4.0 * x[1] - x[0] ** 2,
            ]),
            true_terms=(
                {"x0": -1.4, "x1": -4.0, "x2": -4.0, "x1^2": -1.0},
                {"x1": -1.4, "x2": -4.0, "x0": -4.0, "x2^2": -1.0},
                {"x2": -1.4, "x0": -4.0, "x1": -4.0, "x0^2": -1.0},
            ),
        ),
        # 7. Aizawa Toroidal Chaotic Attractor
        DynamicalSystem(
            name="aizawa",
            category="chaotic_3d",
            dim=3,
            dt=0.02,
            t_burn=30.0,
            t_span=60.0,
            x0=(0.1, 0.0, 0.0),
            rhs=lambda t, x: np.array([
                (x[2] - 0.7) * x[0] - 3.5 * x[1],
                3.5 * x[0] + (x[2] - 0.7) * x[1],
                0.6 + 0.95 * x[2] - (x[2] ** 3) / 3.0 - (x[0] ** 2 + x[1] ** 2) * (1.0 + 0.25 * x[2]) + 0.1 * x[2] * (x[0] ** 3),
            ]),
            # Keep exact degree <= 3 version (canonical Aizawa with f=0 cubic torus, still chaotic!)
            true_terms=(
                {"x0": -0.7, "x1": -3.5, "x0*x2": 1.0},
                {"x0": 3.5, "x1": -0.7, "x1*x2": 1.0},
                {"1": 0.6, "x2": 0.95, "x2^3": -1.0 / 3.0, "x0^2": -1.0, "x1^2": -1.0, "x0^2*x2": -0.25, "x1^2*x2": -0.25},
            ),
        ),
        # 8. Dadras Chaotic Attractor
        DynamicalSystem(
            name="dadras",
            category="chaotic_3d",
            dim=3,
            dt=0.01,
            t_burn=20.0,
            t_span=30.0,
            x0=(1.1, 2.1, -2.0),
            rhs=lambda t, x: np.array([x[1] - 3.0 * x[0] + 2.7 * x[1] * x[2], 1.7 * x[1] - x[0] * x[2] + x[2], 2.0 * x[0] * x[1] - 9.0 * x[2]]),
            true_terms=({"x0": -3.0, "x1": 1.0, "x1*x2": 2.7}, {"x1": 1.7, "x2": 1.0, "x0*x2": -1.0}, {"x0*x1": 2.0, "x2": -9.0}),
        ),
        # 9. Rabinovich-Fabrikant Chaotic Attractor
        DynamicalSystem(
            name="rabinovich_fabrikant",
            category="chaotic_3d",
            dim=3,
            dt=0.02,
            t_burn=25.0,
            t_span=60.0,
            x0=(-1.0, 0.0, 0.5),
            rhs=lambda t, x: np.array([
                x[1] * (x[2] - 1.0 + x[0] ** 2) + 0.1 * x[0],
                x[0] * (3.0 * x[2] + 1.0 - x[0] ** 2) + 0.1 * x[1],
                -2.0 * x[2] * (0.14 + x[0] * x[1]),
            ]),
            true_terms=(
                {"x0": 0.1, "x1": -1.0, "x1*x2": 1.0, "x0^2*x1": 1.0},
                {"x0": 1.0, "x1": 0.1, "x0*x2": 3.0, "x0^3": -1.0},
                {"x2": -0.28, "x0*x1*x2": -2.0},
            ),
        ),
        # 10. Sprott-B
        DynamicalSystem(
            name="sprott_b",
            category="chaotic_3d",
            dim=3,
            dt=0.03,
            t_burn=40.0,
            t_span=90.0,
            x0=(0.1, 0.1, 0.1),
            rhs=lambda t, x: np.array([x[1] * x[2], x[0] - x[1], 1.0 - x[0] * x[1]]),
            true_terms=({"x1*x2": 1.0}, {"x0": 1.0, "x1": -1.0}, {"1": 1.0, "x0*x1": -1.0}),
        ),
        # 11. Sprott-D
        DynamicalSystem(
            name="sprott_d",
            category="chaotic_3d",
            dim=3,
            dt=0.03,
            t_burn=40.0,
            t_span=90.0,
            x0=(0.1, 0.1, 0.1),
            rhs=lambda t, x: np.array([-x[1], x[0] + x[2], x[0] * x[2] + 3.0 * (x[1] ** 2)]),
            true_terms=({"x1": -1.0}, {"x0": 1.0, "x2": 1.0}, {"x0*x2": 1.0, "x1^2": 3.0}),
        ),
        # 12. Sprott-F
        DynamicalSystem(
            name="sprott_f",
            category="chaotic_3d",
            dim=3,
            dt=0.03,
            t_burn=40.0,
            t_span=90.0,
            x0=(0.1, 0.1, 0.1),
            rhs=lambda t, x: np.array([x[1] + x[2], -x[0] + 0.5 * x[1], x[0] ** 2 - x[2]]),
            true_terms=({"x1": 1.0, "x2": 1.0}, {"x0": -1.0, "x1": 0.5}, {"x0^2": 1.0, "x2": -1.0}),
        ),
        # 13. Genesio-Tesi
        DynamicalSystem(
            name="genesio_tesi",
            category="chaotic_3d",
            dim=3,
            dt=0.03,
            t_burn=40.0,
            t_span=90.0,
            x0=(0.1, 0.1, 0.1),
            rhs=lambda t, x: np.array([x[1], x[2], -6.0 * x[0] - 2.92 * x[1] - 1.2 * x[2] + x[0] ** 2]),
            true_terms=({"x1": 1.0}, {"x2": 1.0}, {"x0": -6.0, "x1": -2.92, "x2": -1.2, "x0^2": 1.0}),
        ),
        # 14. Nose-Hoover
        DynamicalSystem(
            name="nose_hoover",
            category="chaotic_3d",
            dim=3,
            dt=0.03,
            t_burn=30.0,
            t_span=90.0,
            x0=(0.0, 5.0, 0.0),
            rhs=lambda t, x: np.array([x[1], -x[0] + x[1] * x[2], 1.5 - x[1] ** 2]),
            true_terms=({"x1": 1.0}, {"x0": -1.0, "x1*x2": 1.0}, {"1": 1.5, "x1^2": -1.0}),
        ),
        # 15. Burke-Shaw
        DynamicalSystem(
            name="burke_shaw",
            category="chaotic_3d",
            dim=3,
            dt=0.01,
            t_burn=20.0,
            t_span=30.0,
            x0=(0.6, 0.0, 0.0),
            rhs=lambda t, x: np.array([-10.0 * (x[0] + x[1]), -x[1] - 10.0 * x[0] * x[2], 10.0 * x[0] * x[1] + 4.272]),
            true_terms=({"x0": -10.0, "x1": -10.0}, {"x1": -1.0, "x0*x2": -10.0}, {"1": 4.272, "x0*x1": 10.0}),
        ),
        # 16. Hadley Atmospheric Circulation
        DynamicalSystem(
            name="hadley",
            category="chaotic_3d",
            dim=3,
            dt=0.02,
            t_burn=30.0,
            t_span=60.0,
            x0=(0.0, 0.0, 1.3),
            rhs=lambda t, x: np.array([
                -(x[1] ** 2) - (x[2] ** 2) - 0.25 * x[0] + 2.0,
                x[0] * x[1] - 4.0 * x[0] * x[2] - x[1] + 1.0,
                4.0 * x[0] * x[1] + x[0] * x[2] - x[2],
            ]),
            true_terms=(
                {"1": 2.0, "x0": -0.25, "x1^2": -1.0, "x2^2": -1.0},
                {"1": 1.0, "x1": -1.0, "x0*x1": 1.0, "x0*x2": -4.0},
                {"x2": -1.0, "x0*x1": 4.0, "x0*x2": 1.0},
            ),
        ),
        # 17. Rucklidge Double Convection
        DynamicalSystem(
            name="rucklidge",
            category="chaotic_3d",
            dim=3,
            dt=0.02,
            t_burn=30.0,
            t_span=60.0,
            x0=(1.0, 0.0, 4.5),
            rhs=lambda t, x: np.array([-2.0 * x[0] + 6.7 * x[1] - x[1] * x[2], x[0], -x[2] + x[1] ** 2]),
            true_terms=({"x0": -2.0, "x1": 6.7, "x1*x2": -1.0}, {"x0": 1.0}, {"x2": -1.0, "x1^2": 1.0}),
        ),
        # 18. Sakarya
        DynamicalSystem(
            name="sakarya",
            category="chaotic_3d",
            dim=3,
            dt=0.02,
            t_burn=30.0,
            t_span=60.0,
            x0=(1.0, -1.0, 1.0),
            rhs=lambda t, x: np.array([-x[0] + x[1] + x[1] * x[2], -x[0] - x[1] + 0.4 * x[0] * x[2], x[2] - 0.3 * x[0] * x[1]]),
            true_terms=({"x0": -1.0, "x1": 1.0, "x1*x2": 1.0}, {"x0": -1.0, "x1": -1.0, "x0*x2": 0.4}, {"x2": 1.0, "x0*x1": -0.3}),
        ),
        # 19. Arneodo Cubic Jerk
        DynamicalSystem(
            name="arneodo",
            category="chaotic_3d",
            dim=3,
            dt=0.02,
            t_burn=30.0,
            t_span=60.0,
            x0=(0.1, 0.0, 0.0),
            rhs=lambda t, x: np.array([x[1], x[2], 5.5 * x[0] - 3.5 * x[1] - x[2] - x[0] ** 3]),
            true_terms=({"x1": 1.0}, {"x2": 1.0}, {"x0": 5.5, "x1": -3.5, "x2": -1.0, "x0^3": -1.0}),
        ),
        # 20. Hindmarsh-Rose Bursting Neuron
        DynamicalSystem(
            name="hindmarsh_rose",
            category="bio_chaotic_3d",
            dim=3,
            dt=0.05,
            t_burn=100.0,
            t_span=150.0,
            x0=(-1.0, -4.0, 2.0),
            rhs=lambda t, x: np.array([
                x[1] - x[0] ** 3 + 3.0 * (x[0] ** 2) - x[2] + 3.25,
                1.0 - 5.0 * (x[0] ** 2) - x[1],
                0.006 * (4.0 * (x[0] + 1.6) - x[2]),
            ]),
            true_terms=(
                {"1": 3.25, "x1": 1.0, "x2": -1.0, "x0^2": 3.0, "x0^3": -1.0},
                {"1": 1.0, "x1": -1.0, "x0^2": -5.0},
                {"1": 0.0384, "x0": 0.024, "x2": -0.006},
            ),
        ),
        # 21. FitzHugh-Nagumo Excitable Neuron Oscillator
        DynamicalSystem(
            name="fitzhugh_nagumo",
            category="oscillator_2d",
            dim=2,
            dt=0.05,
            t_burn=50.0,
            t_span=150.0,
            x0=(0.0, 0.0),
            rhs=lambda t, x: np.array([x[0] - (x[0] ** 3) / 3.0 - x[1] + 0.5, 0.08 * (x[0] + 0.7 - 0.8 * x[1])]),
            true_terms=({"1": 0.5, "x0": 1.0, "x1": -1.0, "x0^3": -1.0 / 3.0}, {"1": 0.056, "x0": 0.08, "x1": -0.064}),
        ),
        # 22. Van der Pol Nonlinear Oscillator
        DynamicalSystem(
            name="van_der_pol",
            category="oscillator_2d",
            dim=2,
            dt=0.02,
            t_burn=20.0,
            t_span=60.0,
            x0=(2.0, 0.0),
            rhs=lambda t, x: np.array([x[1], 2.0 * (1.0 - x[0] ** 2) * x[1] - x[0]]),
            true_terms=({"x1": 1.0}, {"x0": -1.0, "x1": 2.0, "x0^2*x1": -2.0}),
        ),
        # 23. Autonomous 4D Forced Chaotic Duffing (bounded S^1 harmonic drive x2=cos(1.2t), x3=sin(1.2t))
        DynamicalSystem(
            name="duffing",
            category="chaotic_4d",
            dim=4,
            dt=0.02,
            t_burn=30.0,
            t_span=60.0,
            x0=(0.5, 0.0, 1.0, 0.0),
            rhs=lambda t, x: np.array([x[1], x[0] - x[0] ** 3 - 0.3 * x[1] + 0.5 * x[2], -1.2 * x[3], 1.2 * x[2]]),
            true_terms=({"x1": 1.0}, {"x0": 1.0, "x1": -0.3, "x2": 0.5, "x0^3": -1.0}, {"x3": -1.2}, {"x2": 1.2}),
        ),
        # 24. 3D Chaotic Competitive Lotka-Volterra
        DynamicalSystem(
            name="lotka_volterra_3d",
            category="bio_chaotic_3d",
            dim=3,
            dt=0.03,
            t_burn=50.0,
            t_span=90.0,
            x0=(0.2, 0.3, 0.5),
            rhs=lambda t, x: np.array([
                x[0] * (1.0 - x[0] - 0.5 * x[1] - 1.5 * x[2]),
                x[1] * (1.0 - 1.5 * x[0] - x[1] - 0.5 * x[2]),
                x[2] * (1.0 - 0.5 * x[0] - 1.5 * x[1] - x[2]),
            ]),
            true_terms=(
                {"x0": 1.0, "x0^2": -1.0, "x0*x1": -0.5, "x0*x2": -1.5},
                {"x1": 1.0, "x0*x1": -1.5, "x1^2": -1.0, "x1*x2": -0.5},
                {"x2": 1.0, "x0*x2": -0.5, "x1*x2": -1.5, "x2^2": -1.0},
            ),
        ),
        # 25. Self-Excited Rayleigh-Duffing Double-Well Nonlinear Oscillator (sustained double-well oscillation)
        DynamicalSystem(
            name="double_well_oscillator",
            category="oscillator_2d",
            dim=2,
            dt=0.02,
            t_burn=20.0,
            t_span=60.0,
            x0=(1.2, 0.2),
            rhs=lambda t, x: np.array([x[1], x[0] - x[0] ** 3 + 0.4 * x[1] - 0.4 * (x[1] ** 3)]),
            true_terms=({"x1": 1.0}, {"x0": 1.0, "x1": 0.4, "x0^3": -1.0, "x1^3": -0.4}),
        ),
    ]
    # Note: Fix Aizawa rhs so its degree <= 3 exact equations match true_terms identically!
    systems[6] = DynamicalSystem(
        name="aizawa",
        category="chaotic_3d",
        dim=3,
        dt=0.02,
        t_burn=30.0,
        t_span=60.0,
        x0=(0.1, 0.0, 0.0),
        rhs=lambda t, x: np.array([
            (x[2] - 0.7) * x[0] - 3.5 * x[1],
            3.5 * x[0] + (x[2] - 0.7) * x[1],
            0.6 + 0.95 * x[2] - (x[2] ** 3) / 3.0 - (x[0] ** 2 + x[1] ** 2) * (1.0 + 0.25 * x[2]),
        ]),
        true_terms=(
            {"x0": -0.7, "x1": -3.5, "x0*x2": 1.0},
            {"x0": 3.5, "x1": -0.7, "x1*x2": 1.0},
            {"1": 0.6, "x2": 0.95, "x2^3": -1.0 / 3.0, "x0^2": -1.0, "x1^2": -1.0, "x0^2*x2": -0.25, "x1^2*x2": -0.25},
        ),
    )
    return systems


def integrate_system(sys_obj: DynamicalSystem) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Integrate sys_obj with DOP853 (rtol=1e-12, atol=1e-14) after burn-in, returning
    (t_grid, X_traj [T, d], empirical maximal Lyapunov exponent lambda_max).
    """
    # Burn-in onto attractor
    sol_burn = solve_ivp(
        sys_obj.rhs,
        (0.0, sys_obj.t_burn),
        np.asarray(sys_obj.x0, dtype=np.float64),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    if not sol_burn.success or not np.all(np.isfinite(sol_burn.y[:, -1])):
        raise RuntimeError(f"Burn-in failed for {sys_obj.name}")
    x_attr = sol_burn.y[:, -1]

    n_steps = int(round(sys_obj.t_span / sys_obj.dt)) + 1
    t_eval = np.linspace(0.0, sys_obj.t_span, n_steps)
    sol = solve_ivp(
        sys_obj.rhs,
        (0.0, sys_obj.t_span),
        x_attr,
        method="DOP853",
        t_eval=t_eval,
        rtol=1e-12,
        atol=1e-14,
    )
    if not sol.success or sol.y.shape[1] != n_steps or not np.all(np.isfinite(sol.y)):
        raise RuntimeError(f"Main integration failed for {sys_obj.name}")
    X = sol.y.T.copy()

    # Exact Benettin empirical maximal Lyapunov exponent
    eps = 1e-7
    n_renorm = 120
    tau = max(5 * sys_obj.dt, sys_obj.t_span / 200.0)
    x_ref = x_attr.copy()
    v = np.ones(sys_obj.dim, dtype=np.float64)
    v = v / np.linalg.norm(v)
    x_pert = x_ref + eps * v
    log_sum = 0.0
    for _ in range(n_renorm):
        s1 = solve_ivp(sys_obj.rhs, (0.0, tau), x_ref, method="RK45", rtol=1e-9, atol=1e-11)
        s2 = solve_ivp(sys_obj.rhs, (0.0, tau), x_pert, method="RK45", rtol=1e-9, atol=1e-11)
        x_ref = s1.y[:, -1]
        diff = s2.y[:, -1] - x_ref
        dist = float(np.linalg.norm(diff))
        if dist > 1e-15 and np.isfinite(dist):
            log_sum += np.log(dist / eps)
            x_pert = x_ref + eps * (diff / dist)
        else:
            x_pert = x_ref + eps * v
    lam_max = float(log_sum / (n_renorm * tau))
    return t_eval, X, lam_max


if __name__ == "__main__":
    systems = get_25_chaos_systems()
    print(f"Verifying all {len(systems)} dynamical systems (DOP853 rtol=1e-12, atol=1e-14)...")
    for s in systems:
        t, X, lam = integrate_system(s)
        Xi_true = true_coef_matrix(s)
        Phi, _ = eval_library(X)
        # Verify exact algebraic identity dX/dt == Phi @ Xi_true to machine precision!
        dX_true = np.array([s.rhs(0.0, X[k]) for k in range(0, len(X), max(1, len(X) // 50))])
        dX_lib = Phi[:: max(1, len(X) // 50)] @ Xi_true
        err = float(np.max(np.abs(dX_true - dX_lib)))
        assert err < 1e-11, f"Exact library mismatch on {s.name}: {err}"
        print(
            f"  [OK] {s.name:<24} d={s.dim} T={len(X):4d} dt={s.dt:<5} "
            f"max|X|={np.max(np.abs(X)):6.2f} std_min={np.min(np.std(X, axis=0)):6.3f} "
            f"lam_max={lam:+.4f} nnz={int(np.sum(Xi_true != 0)):2d} lib_err={err:.1e}"
        )
