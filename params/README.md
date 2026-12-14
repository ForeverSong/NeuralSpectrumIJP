# Calibrated models and spectrum networks

| file | content |
|---|---|
| `four_dose_model.json` | four-dose model: trained on the standard tests of 193, 386, 579 and 965 klx.s and the four biaxial paths at 579 klx.s; ρ = 0.25 |
| `model_579.json` | 579 klx.s model: trained on the standard tests of 579 klx.s and the four biaxial paths; stress-ratio factor M(r) switched off; ρ = 0.25 |
| `holdout_386_model.json` | hold-out model: trained on 193, 579 and 965 klx.s and the four biaxial paths; predicts 386 klx.s; ρ = 0.15 |
| `spectrum_four_doses.json` | stage-1 spectrum network fitted to the 1 MPa creep curves of the four doses (used by the first two models) |
| `spectrum_without_386.json` | stage-1 spectrum network fitted without 386 klx.s (used by the hold-out model) |

The calibration sets are given in paper Table 5 and the parameter values in Appendix B (Tables B.7–B.10).

## Model cards

Each model card is a JSON file with the following entries.

- `theta`: the 27 unconstrained parameters, in the order of `parameter_names`; the mapping is in `nsratchet/calibration.py`.
- `rho`: the recovery-rate factor.
- `spectrum`: the spectrum file, relative to this folder.
- `train_doses`, `build_doses`: the doses trained and the doses built.
- `biaxial_paths_trained`: the biaxial paths used in training.
- `ablate`: switched-off terms (`nomem`: M(r) = 1).
- `fixed`: entries held in training.
- `nsub` and `nq`: the sub-steps of the recovery-lag modes and the mid-points of the step average.
- `reference`: the evaluation of the model on the test data. It contains:
  - the training χ²/n and the number of observations;
  - χ²/n per dose and per test (`chi2_parts`);
  - the dose-conditioned and shared physical parameters;
  - the lagging shares φ_k;
  - the model values of the biaxial tests at 579 klx.s (ratchetting strain (ε_x + ε_y)/2 of cycle 49, residual strain after 3600 s, path effect).

`scripts/evaluate.py` compares its result with `reference`.

| model | training χ²/n (n) | χ²/n per dose: standard tests (193 / 386 / 579 / 965 klx.s) | further tests of 386 klx.s |
|---|---|---|---|
| `four_dose_model` | 12.0433 (1582) | 20.410 / 10.757 / 11.795 / 5.699 | 117.08 |
| `model_579` | 8.8175 (490) | – / – / 9.447 / – | – |
| `holdout_386_model` | 11.6561 (1211) | 19.113 / 8.909 (predicted) / 10.883 / 5.722 | 175.46 (predicted) |

## Spectrum files

A spectrum file contains only the network parameters `theta`: 4 backbone parameters, then the 4 × 8 network
parameters in the rows w_u, w_ν, bias and output. It also records the selected weight decay `wd` and the χ²/n of the
fit with and without the network.

| file | χ²/n | χ²/n, backbone alone | weight decay |
|---|---|---|---|
| `spectrum_four_doses.json` | 0.75997 | 2.6930 | 10 |
| `spectrum_without_386.json` | 0.92034 | 1.8136 | 100 |
