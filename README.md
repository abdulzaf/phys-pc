# Phys-PC

Reference implementation of the Phys-PC model logic from the article
"Approaching the limit: Modeling the physiological bounds of playable space in
football".

The code exposes the core equations and
calibration primitives needed to compute:

- metabolic demand and normalized demand `q`
- transient recoverable burden `Z`
- cumulative non-recoverable drain `G`
- bounded reserve access scale `rho`
- physiology-adjusted time-to-arrive, `TTAphys`
- optional pitch-control probabilities from TTA arrays

## Install

```bash
cd phys-pc
python -m pip install -e .
```

The installable distribution is named `phys-pc`; the Python import package is
named `physpc`:

```python
import physpc
```

See `examples/basic_tta_phys.py` for a runnable version.

## Code primitives

Calibration primitives:

- `estimate_mp95_reference`
- `rolling_mean_power`
- `maximal_mean_power`
- `estimate_power_duration_envelope`
- `fit_power_duration_curve`
- `derive_lti_tau`
- `estimate_zcrit`
- `cumulative_g_load_from_power`
- `calibrate_g_drain_rate`

Model primitives:

- `savoia_metabolic_power`
- `compute_q`
- `compute_z_series`
- `compute_g_series_from_power`
- `capacity_scale_from_g`
- `compute_access_scale`
- `compute_tta_phys`
- `compute_tta_phys_to_target`
- `compute_pc_from_tta`

## License

The code in this repository is licensed under the Apache License 2.0. The
associated manuscript/preprint may be licensed separately, for example under
CC BY 4.0.
