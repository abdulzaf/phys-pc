from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CapacityCurve:
    """Three-parameter hyperbolic power-duration curve.

    C_PD(T) = theta1 + theta2 / (T + theta3)
    """

    theta1_wkg: float
    theta2_wkg_s: float
    theta3_s: float

    def at_wkg(self, duration_s: float) -> float:
        duration = max(float(duration_s), 0.1)
        return float(self.theta1_wkg + self.theta2_wkg_s / (duration + self.theta3_s))

    def at_q(self, duration_s: float, mp95_ref_wkg: float) -> float:
        return self.at_wkg(duration_s) / float(mp95_ref_wkg)


@dataclass(frozen=True)
class AccessScaleParameters:
    """Parameters for the bounded reserve access scale rho."""

    floor: float = 0.70
    g_weight: float = 0.50
    acute_weight: float = 0.35
    acute_onset: float = 0.70
    acute_sharpness: float = 10.0


@dataclass(frozen=True)
class GDrainParameters:
    """Parameters for cumulative match-scale drain G."""

    mp0_wkg: float = 14.96
    g_cap: float = 1.40
    k_g: float = 0.004688
    capacity_floor: float = 0.70
    capacity_c: float = 0.15
    capacity_gamma: float = 1.0


@dataclass(frozen=True)
class MovementParameters:
    """Kinematic caps used by TTA and TTAphys."""

    vmax_mps: float = 10.0
    accel_max_mps2: float = 6.0
    reaction_time_s: float = 0.0
    scan_step_s: float = 0.05
    max_time_s: float = 24.0


@dataclass(frozen=True)
class PitchControlParameters:
    """Minimal Spearman-style pitch-control integration parameters."""

    tti_sigma: float = 0.45
    lambda_att: float = 4.3
    lambda_def: float = 4.3
    lambda_gk: float = 12.9
    int_dt_s: float = 0.04
    max_int_time_s: float = 10.0
    model_converge_tol: float = 0.01
    time_to_control_att: float = 3.3202550055547313
    time_to_control_def: float = 3.3202550055547313


MANUSCRIPT_TAU_BY_ROLE = {
    "CB": 28.0,
    "FB": 28.0,
    "CM": 25.0,
    "W": 28.5,
    "AMCF": 26.5,
}

MANUSCRIPT_G_CAP_BY_ROLE = {
    "CB": 1.350,
    "FB": 1.416,
    "CM": 1.420,
    "W": 1.411,
    "AMCF": 1.383,
}

