from __future__ import annotations

import numpy as np


GRAVITY_MPS2 = 9.81


def savoia_metabolic_power(speed_mps: np.ndarray | float, accel_mps2: np.ndarray | float) -> np.ndarray:
    """Estimate metabolic power in W/kg from speed and forward acceleration.

    This is the accelerated-running metabolic-power proxy used by the article.
    Inputs may be scalars or arrays; output is always a NumPy array.
    """

    speed = np.asarray(speed_mps, dtype=float)
    accel = np.asarray(accel_mps2, dtype=float)
    slope = accel / GRAVITY_MPS2
    cost = 30.4 * slope**4 - 5.0975 * slope**3 + 46.3 * slope**2 + 17.696 * slope + 4.66
    cost = cost * np.sqrt(1.0 + slope * slope)
    return np.maximum(0.0, cost) * np.maximum(0.0, speed)


def compute_q(metabolic_power_wkg: np.ndarray | float, mp95_ref_wkg: float) -> np.ndarray:
    """Normalize metabolic power by a role or cohort MP95 reference."""

    if float(mp95_ref_wkg) <= 0:
        raise ValueError("mp95_ref_wkg must be positive.")
    return np.asarray(metabolic_power_wkg, dtype=float) / float(mp95_ref_wkg)


def kinematics_from_xy(
    time_s: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute speed and scalar acceleration from x/y tracking arrays.

    This helper is deliberately plain: it does not smooth or repair tracking
    data. Apply dataset-specific filtering before calling it.
    """

    time = np.asarray(time_s, dtype=float)
    x = np.asarray(x_m, dtype=float)
    y = np.asarray(y_m, dtype=float)
    if time.ndim != 1 or x.shape != time.shape or y.shape != time.shape:
        raise ValueError("time_s, x_m, and y_m must be one-dimensional arrays with matching shape.")
    if time.size < 2:
        raise ValueError("At least two samples are required.")
    if np.any(np.diff(time) <= 0):
        raise ValueError("time_s must be strictly increasing.")

    vx = np.gradient(x, time)
    vy = np.gradient(y, time)
    speed = np.hypot(vx, vy)
    accel = np.gradient(speed, time)
    return speed, accel

