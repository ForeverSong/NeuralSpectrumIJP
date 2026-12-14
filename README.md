# neural-spectrum-ratchetting

This repository is the code of the paper *A thermodynamically admissible neural-spectrum viscoelastic–viscoplastic
theory for time-dependent multiaxial ratchetting of crosslinked photopolymers: well-posed finite element implementation
and specimen-scale identification* (Bo-Rong Peng; submitted to the
International Journal of Plasticity).

It implements the constitutive theory at the material point, in stress-driven and differentiable form (PyTorch,
float64, CPU). It contains:

- the dose-conditioned neural retardation spectrum (stage 1);
- the recovery-lag viscoelastic modes;
- the viscoplastic flow with the learned rate modulation of a state-based corner measure;
- the dose conditioning;
- the differentiable L-BFGS calibration (stage 2);
- the three calibrated models of the paper.

## The model

The total strain is the sum of a viscoelastic and a viscoplastic part (Sec. 3.1, Eqs. (2)–(4)):

```
eps = c_g S_unit [ J0 sigma + sum_k J_k ((1 - phi_k) y_k + phi_k z_k) ] + eps_vp
```

| part | paper | code |
|---|---|---|
| Neural retardation spectrum H(u; ν) ≥ 0, conditioned on the crosslink density ν, discretised into 27 Kelvin modes | Sec. 3.2, Eqs. (5)–(8) | `nsratchet/spectrum.py` |
| Recovery-lag modes z_k: loaded at λ_k, recovering at ρ λ_k (tensorial, in the energy inner product); lagging shares φ_k | Sec. 3.3, Eqs. (10)–(13), Proposition 1 | `nsratchet/recovery_lag.py` |
| Perzyna flow with bounded threshold softening | Sec. 3.4, Eqs. (14)–(15) | `nsratchet/model.py` |
| Learned rate factor N_p(Z) of the state-based corner measure Z = A B (fast stress memory a, slow direction memory m) | Sec. 3.5, Eqs. (16)–(20) | `nsratchet/model.py` |
| Exact advance of the memories and step average of the fluidity | Sec. 5.4, Eqs. (47)–(48) | `ViscoplasticModel.step_average` |
| Dose conditioning of the viscoplastic layer | Sec. 3.6, Eqs. (21)–(22) | `nsratchet/calibration.py` |
| Thermodynamic admissibility (non-negative dissipation for any parameters) | Sec. 3.7, Propositions 3 and 4 | `tests/test_recovery_lag.py` |
| Weighted least-squares objective and observations | Sec. 6.1, Eq. (54), Table 4 | `nsratchet/data.py` |
| Exact gradients through the time integration and L-BFGS | Sec. 6.2, Eqs. (55)–(56) | `nsratchet/calibration.py` |
| Calibrated parameters | Appendix B | `params/` |

## Installation

```
pip install -r requirements.txt        # numpy, scipy, pandas, torch (CPU is enough), matplotlib
pip install -e .                       # optional: makes `import nsratchet` available everywhere
```

Tested with Python 3.14, numpy 2.4, scipy 1.18, pandas 3.1 and torch 2.14 (CPU).

## Quick start: simulate a stress history (no data needed)

```python
from nsratchet import CalibratedModel, protocols

model = CalibratedModel.load("model_579")                  # or "four_dose_model", "holdout_386_model"
t, s, P = protocols.ratchet_history(2.0, 2.0, 0.5)           # 2 +- 2 MPa, 0.5 MPa/s, 100 cycles, 3600 s recovery
out = model.simulate(t, s, dose="579 klx.s", series="ratchet")
eps_axial = 100*out["strain"][:, 2]                          # % strain; also out["eps_ve"], out["eps_vp"], out["p"]
```

The stress may be uniaxial (an axial stress array) or general (an array (n, 6) of Mandel components). The dose may
be a label or a crosslink density in mol/m³. For an example of both, run

```
python scripts/simulate_example.py --plot
```

which prints for the 579 model a ratchetting strain of 0.7377 / 1.3522 / 2.4830 / 3.4852 % at cycles 1 / 10 / 49 / 100
of the 2 ± 2 MPa test, and 2.4282 % at cycle 49 of the biaxial rhombic path.

## Test data

The calibrations use the uniaxial and biaxial tests of Wang J., Chen K., Yu C., Kan Q., Kang G. (2026),
*Int. J. Plast.* 196, 104571. **These data are not included here.** Obtain or digitise them from that paper. The six
files the scripts read, with their columns, are described in [`data/README.md`](data/README.md); pass their folder
with `--data`.

## Reproducing the calibrations

**Evaluate the three calibrated models** (about 30 s each):

```
python scripts/evaluate.py --model four_dose_model   --data <folder> --out results
python scripts/evaluate.py --model model_579         --data <folder> --out results
python scripts/evaluate.py --model holdout_386_model --data <folder> --out results
```

| model | ρ | training χ²/n (n) | standard tests 193 / 386 / 579 / 965 klx.s | further tests of 386 klx.s |
|---|---|---|---|---|
| `four_dose_model` | 0.25 | 12.0433 (1582) | 20.410 / 10.757 / 11.795 / 5.699 | 117.08 |
| `model_579` | 0.25 | 8.8175 (490) | – / – / 9.447 / – | – |
| `holdout_386_model` | 0.15 | 11.6561 (1211) | 19.113 / **8.909** / 10.883 / 5.722 | **175.46** |

Bold numbers are predictions of an unseen dose. For the 579 model, the biaxial ratchetting strain (ε_x + ε_y)/2 of
cycle 49 is 1.940 / 2.428 / 2.519 / 2.214 % on the proportional / rhombic / inclined / circular paths.

`evaluate.py` writes the χ²/n of every test, the per-test errors and all model and data curves to `--out`. It also
compares the result with the reference stored in the model card: with the original data files, every χ² entry
agrees to a relative difference below 1e-15.

**Stage 1: spectrum network.** This example refits the spectrum without 386 klx.s:

```
python scripts/fit_spectrum.py --data <folder> --train 193,579,965 --out results/spectrum_without_386.json \
                               --compare params/spectrum_without_386.json
```

The refit gives χ²/n 0.92034 (backbone alone 1.8136, weight decay 100) and an RMS creep error of 0.0843 % strain at
the held-out 386 klx.s. Its parameters are identical to `params/spectrum_without_386.json`.

With `--train 193,386,579,965` the script refits the four-dose network. The calibrated models use the shipped file
`spectrum_four_doses.json` (χ²/n 0.75997).

**Stage 2: viscoplastic layer and recovery lag.** L-BFGS training, with up to three chained runs of 40 iterations
each:

```
python scripts/train.py --data <folder> --model model_579 --tag my_579 --out results
python scripts/train.py --data <folder> --train 193,579,965 --build 193,386,579,965 --rho 0.15 \
       --spectrum params/spectrum_without_386.json --start params/holdout_386_model.json --fix slope --tag my_ho386
```

`--model` takes all settings from a card and starts from its parameters (χ²/n 8.8175 for `model_579`). The other
options set up any other calibration:

- `--start` accepts a card or any parameter file;
- `--ablate nomem,nosoft,nonp` gives the ablations;
- `--fixtn` gives profiles of t_s;
- `--rho` gives profiles of ρ;
- `--maxiter 0` evaluates the start only.

The calibrations of the paper reached their optimum after 48 (579), 62 (hold-out) and 78 (four doses) function and
gradient evaluations. The best point is saved during training.

## Tests

```
python -m unittest discover -s tests -v        # or: pytest tests
```

The tests need no test data. They check:

- property M1: monotonic proportional loading gives z_k = y_k;
- the non-negative dissipation of the recovery-lag modes along a random cyclic history;
- the agreement of the numpy and torch Kelvin modes;
- the autograd gradient against central finite differences (steps 1e-4 and 1e-5);
- a regression of the 579 model under the 2 ± 2 MPa test (`tests/reference_579_ratchet_2pm2.npz`).

## Citation

```
@article{Peng_neural_spectrum_ratchetting,
  author  = {Peng, Bo-Rong},
  title   = {A thermodynamically admissible neural-spectrum viscoelastic--viscoplastic theory for time-dependent
             multiaxial ratchetting of crosslinked photopolymers: well-posed finite element implementation
             and specimen-scale identification},
  journal = {International Journal of Plasticity},
  note    = {submitted},
  year    = {2026}
}
```

See also `CITATION.cff`. Please also cite Wang et al. (2026) for the test data.

## License

MIT, see [`LICENSE`](LICENSE).
