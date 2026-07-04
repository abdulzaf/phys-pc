"""Small public API for Phys-PC model primitives."""

from .calibration import (
    calibrate_g_drain_rate,
    cumulative_g_load_from_power,
    derive_lti_tau,
    estimate_mp95_reference,
    estimate_power_duration_envelope,
    estimate_zcrit,
    fit_power_duration_curve,
    maximal_mean_power,
    rolling_mean_power,
)
from .metabolic import compute_q, kinematics_from_xy, savoia_metabolic_power
from .parameters import (
    MANUSCRIPT_G_CAP_BY_ROLE,
    MANUSCRIPT_TAU_BY_ROLE,
    AccessScaleParameters,
    CapacityCurve,
    GDrainParameters,
    MovementParameters,
    PitchControlParameters,
)
from .pitch_control import compute_pc_from_tta
from .states import (
    capacity_scale_from_g,
    compute_access_scale,
    compute_g_series_from_power,
    compute_z_series,
    g_input_from_power,
    update_g,
    update_z,
)
from .tta import TTAResult, compute_tta_phys, compute_tta_phys_to_target

__all__ = [
    "AccessScaleParameters",
    "CapacityCurve",
    "GDrainParameters",
    "MANUSCRIPT_G_CAP_BY_ROLE",
    "MANUSCRIPT_TAU_BY_ROLE",
    "MovementParameters",
    "PitchControlParameters",
    "TTAResult",
    "calibrate_g_drain_rate",
    "capacity_scale_from_g",
    "compute_access_scale",
    "compute_g_series_from_power",
    "compute_pc_from_tta",
    "compute_q",
    "compute_tta_phys",
    "compute_tta_phys_to_target",
    "compute_z_series",
    "cumulative_g_load_from_power",
    "derive_lti_tau",
    "estimate_mp95_reference",
    "estimate_power_duration_envelope",
    "estimate_zcrit",
    "fit_power_duration_curve",
    "g_input_from_power",
    "kinematics_from_xy",
    "maximal_mean_power",
    "rolling_mean_power",
    "savoia_metabolic_power",
    "update_g",
    "update_z",
]

