# NoiseInject

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![Python](https://img.shields.io/badge/tested%20on-Python%203.11-blue.svg)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20531238.svg)](https://doi.org/10.5281/zenodo.20531238)

## What it is

NoiseInject is a small Python package for testing how well a machine-learning model
copes with noisy labels. You add a known amount of noise to the training labels, retrain,
and measure how much of the model's clean-label performance it keeps. It works with any
scikit-learn-style model and handles both **regression** (continuous noise added to the
label) and **classification** (labels flipped to another class).

It is the software behind the paper *NoiseInject: A Benchmarking Framework to Study Noise
Robustness in QSAR Models* (Punt, Hanser, Werner and Morris), which is under review at the
Journal of Cheminformatics. This is version 1.1.0.

## Install

NoiseInject is not on PyPI. Install it from a clone of this repository:

```bash
git clone https://github.com/adpunt/noise_inject.git
cd noise_inject
pip install -e .
```

The core package needs only numpy, pandas, scipy (1.6 or later) and scikit-learn. Two
optional extras add heavier dependencies:

```bash
pip install -e ".[uncertainty]"   # torch, gpytorch, gauche: for the uncertainty wrappers
pip install -e ".[examples]"      # rdkit, torch, torch-geometric, xgboost, deepchem: for examples/
```

The test suite was run on Python 3.11. `setup.py` allows Python 3.7 or later, but versions
before 3.11 have not been tested.

## Quick example

This runs as written. It uses a dataset that ships with scikit-learn, so nothing is
downloaded.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from noiseInject import NoiseInjectorRegression, calculate_noise_metrics

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Noise levels as fractions of the label's standard deviation. Each level is the
# root-mean-square noise added, in the label's own units.
label_sd = np.std(y_train)
predictions = {}
for k in [0.0, 0.25, 0.5, 0.75, 1.0]:
    injector = NoiseInjectorRegression.from_condition('gaussian', random_state=0)
    result = injector.inject_verbose(y_train, dose=k * label_sd)
    model = RandomForestRegressor(random_state=0).fit(X_train, result.y_noisy)
    predictions[k * label_sd] = model.predict(X_test)  # test labels stay clean
    print(f"level {k:.2f}: asked {k * label_sd:6.2f}, added {result.realised_dose_label_units:6.2f}")

per_level, summary = calculate_noise_metrics(y_test, predictions)
print(per_level[['sigma', 'r2']].round(3).to_string(index=False))
print(f"auc_norm (R2): {summary['auc_norm_r2'].iloc[0]:.3f}")
```

`auc_norm` is the share of clean-label R² the model kept, averaged over the noise levels.
Higher means more robust. Swap `'gaussian'` for any name in `noiseInject.CONDITIONS` to
try a different kind of noise.

A classification run looks the same, with flip probabilities in place of noise levels.
This also runs as written:

```python
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from noiseInject import (NoiseInjectorClassification, calibrate_flip_probability,
                         calculate_classification_metrics)

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0,
                                                    stratify=y)

# The flip probability that flips about 10% of labels, then multiples of it.
flip_prob = calibrate_flip_probability(y_train, target_flip_rate=0.1, random_state=0)
injector = NoiseInjectorClassification('uniform', random_state=0)
predictions = {}
for m in [0, 1, 2, 3]:
    y_noisy = injector.inject(y_train, flip_prob * m) if m else y_train
    model = RandomForestClassifier(random_state=0).fit(X_train, y_noisy)
    predictions[flip_prob * m] = model.predict(X_test)

per_flip, summary, per_class = calculate_classification_metrics(y_test, predictions)
print(f"auc_norm (accuracy): {summary['auc_norm_accuracy'].iloc[0]:.3f}")
```

`notebooks/01_quickstart.ipynb` runs both end to end.

## How to reproduce the paper's results

The paper's experiments were run from two other public repositories, which call this
package:

- **Assay datasets (LogD, Caco-2 and hERG).** The runner is
  [`tests/alternative_data_noise_robustness.py`](https://github.com/adpunt/KIRBy/blob/main/tests/alternative_data_noise_robustness.py)
  in [KIRBy](https://github.com/adpunt/KIRBy). It injects the noise with this package's
  `NoiseInjectorRegression` (through `src/kirby/noise_spec.py`). It computes `auc_norm`
  with KIRBy's own `robustness_metrics` (`src/kirby/noise_robustness.py`), which uses the
  same retention-curve definition but its own rules for which curves to leave out.
- **QM9 (HOMO–LUMO gap).** The pipeline is in
  [qsar_qm_models](https://github.com/adpunt/qsar_qm_models). Its noise was drawn by a
  Rust implementation of the same seven conditions (`rust/src/main.rs`), not by this
  package. `scripts/crosscheck_injectors.py` in that repository checks that the Rust
  injector and this package deliver the same noise statistics on the same labels.

The seven conditions the paper uses are `gaussian`, `student_t_nu5`, `laplace`,
`grouped_wider`, `grouped_shifted`, `outlier_p10` and `censoring`. They are listed in
`noise_conditions.json` in qsar_qm_models. The full noise specification is
`NOISE_DESIGN.md` in the same repository.

The paper used the 1.x line of this package. The KIRBy setup script pulled the latest
commit of this repository before each job, so the exact commit behind each number was not
recorded. The changes listed under 1.1.0 in `CHANGELOG.md` do not alter the noise drawn by
the seven conditions above: with the same labels, seeds and levels, 1.0.0 and 1.1.0 give
identical noisy labels.

## What the package provides

### Regression noise conditions

**Every condition adds the same amount of noise at a given level.** The level (`dose`) is
the root-mean-square noise added, in the label's own units, and each condition works out
its own internal scale to hit it. So when two conditions are compared at the same level,
any difference between them comes from the *kind* of noise, not the *amount*. There is no
calibration step.

Each condition is a *shape* (how each draw is distributed) combined with a *targeting*
(which labels get hit, and how hard).

Shapes:
- **gaussian**: the reference case.
- **student_t**: heavy-tailed, with `nu > 2` degrees of freedom. As `nu` grows it becomes
  the Gaussian.
- **laplace**: the shape that fits real disagreements between repeated bioactivity
  measurements.

Targetings:
- **uniform**: every label gets the same scale.
- **grouped_wider**: labels in some groups (for example scaffold families) get wider
  noise, still centred on the true value.
- **grouped_shifted**: whole groups are pushed in one direction by a shared offset.
- **outlier**: a randomly chosen fraction of labels get wider noise. The choice is random,
  not based on the label's value. Under `outlier_pXX` every label still moves; under
  `outlier_only_pXX` only the chosen labels move.
- **censoring**: values past a limit are recorded as the limit. This is the only condition
  that is neither centred on zero nor matched on amount, so its level is the *fraction* of
  labels clipped rather than a dose. A 25% run is reported as `censoring_25`.

`CONDITIONS` lists every named combination (`gaussian`, `student_t_nu5`,
`grouped_shifted`, `outlier_p05`, `outlier_only_p05`, `censoring`, …) and
`NoiseInjectorRegression.from_condition(name)` builds one. `inject_verbose` returns the
noisy labels, the noise actually added to each label, and a record of the run (the scale
it solved for, the amount it delivered, the fraction of labels affected). `as_row()` turns
that record into a dict to store beside your results.

The injector also **checks** the amount it delivered. If a draw lands outside the range
expected by chance for that condition (three standard errors, from `dose_tolerance`), it
emits a `DoseWarning` and carries on. An occasional warning is expected: on a few thousand
labels with a heavy-tailed shape, about 1% of draws trip it. The same offset on every draw
is not expected, and that is what the check is for. The delivered amount is on every
`as_row()` record, so runs can be filtered afterwards. `DoseError` is exported for callers
who want to make a missed draw fatal; nothing in the package raises it. Censoring is not
checked, because it has no target amount.

Version 1.0.0 replaced the six regression strategies of 0.3.0 (`legacy`, `quantile`,
`threshold`, `outlier`, `hetero`, `valprop`) and removed the regression calibration
functions. It is not backward compatible with 0.3.0. See `CHANGELOG.md`.

### Regression noise sized in a unit you supply

`RelativeNoiseInjector` takes a **level** and a **unit** instead of a dose. The unit is
any scale, in label units, that you want the noise measured against, for example the
standard deviation of a model's out-of-fold error on the clean labels. You compute the
unit; the package draws the noise.

`RELATIVE_CONDITIONS`:
- **dense_oofmse**: every label gets Gaussian noise with variance level × unit².
- **sparse_dprime_p02 / p05 / p10**: 2, 5 or 10% of labels are moved by level × unit, up
  or down at random.
- **sparse_dprime_up_p02 / p05 / p10**: the same, but always upwards.
- **hetero_seen**: Gaussian noise whose standard deviation is proportional to a
  per-molecule value you pass as `heavy_atoms` (for example the heavy-atom count).
- **hetero_hidden**: Gaussian noise whose standard deviation is a random per-molecule
  draw that the model cannot see.

Both hetero conditions are scaled so the average variance added is level × unit², as for
`dense_oofmse`. Level 0 returns the labels unchanged.

```python
from noiseInject import RelativeNoiseInjector

inj = RelativeNoiseInjector.from_condition('sparse_dprime_p05', random_state=42)
res = inj.inject_verbose(y_train, level=2.0, unit=resid_sd)
res.y_noisy, res.moved_mask, res.as_row()
```

`random_state` seeds the noise itself. `selection_state` (which defaults to
`random_state`) seeds which labels are chosen, and is reset on every call so the same
labels are chosen at every level.

### Classification label flips

`NoiseInjectorClassification` strategies:
- **uniform**: every label has the same flip probability.
- **class_imbalance**: the flip probability depends on how common the class is.
- **binary_asymmetric**: different flip rates in each direction (binary tasks).
- **instance_noise**: the flip probability varies at random from label to label.
- **class_dependent**: each class has its own flip rate.
- **confusion_directed**: flips follow a realistic pattern of which classes get confused.

`calibrate_flip_probability` finds the flip probability that gives a target fraction of
flipped labels.

### Robustness metrics

`calculate_noise_metrics` (regression) and `calculate_classification_metrics`
(classification) take the clean test labels and a dict of predictions keyed by noise level.
They work from the **retention curve**: performance at each level divided by performance
on clean labels.

- **auc_norm**: the area under the retention curve divided by the range of noise levels,
  i.e. the average share of clean-label performance kept. Higher is more robust; it is
  roughly between 0 and 1. This is the robustness metric used in the paper. It is computed
  for R² and for accuracy, F1, precision and recall.
- **retention_pct**: performance at the highest level as a percentage of clean
  performance.
- **baseline**: performance with clean labels.
- **curve_stable**: False if the curve fell below zero retention anywhere, which makes
  `auc_norm` untrustworthy for that curve.

Pass `baseline_threshold=` (the paper uses 0.3) to set these to NaN for models too weak on
clean labels for degradation to mean anything. The summary also contains `weibull_beta_*`
and `weibull_tau_*` columns from a curve fit. The paper does not use them.

### Uncertainty metrics

For models that predict an uncertainty for each sample, `calculate_uncertainty_metrics`
reports, at each noise level:

- the Spearman correlation between predicted uncertainty and absolute error
  (`unc_error_rho`);
- the Spearman correlation between predicted uncertainty and the size of the noise
  injected into each label (`unc_noise_rho`), when you pass the injected noise;
- coverage at one and two predicted standard deviations;
- mean interval width.

These are the uncertainty metrics the paper reports. The function also returns an `ece`
column (expected calibration error), which the paper does not use.

The summary includes `unc_noise_rho_pooled`, computed across all levels at once. It
answers "does uncertainty rise as the whole dataset gets noisier?", not "can uncertainty
tell which labels are bad?". Use the per-level `unc_noise_rho` for the second question.

```python
from noiseInject import calculate_uncertainty_metrics

# predictions[level] -> predicted mean, uncertainties[level] -> predicted standard deviation
per_level_df, summary_df = calculate_uncertainty_metrics(y_test, predictions, uncertainties)
```

Optional wrappers in `noiseInject.wrappers` add per-sample uncertainty to a model:

- `SplitConformalRegressor`: intervals around any scikit-learn model (no extra
  dependencies).
- `GaucheGPRegressor`: a Gaussian process with Tanimoto or RBF kernels (needs the
  `uncertainty` extra).
- `MCDropoutRegressor`: Monte Carlo dropout for a PyTorch network (needs the
  `uncertainty` extra).

## Examples

Notebooks in `notebooks/`:
- `01_quickstart.ipynb`: regression and classification end to end, on datasets that ship
  with scikit-learn.
- `02_uncertainty.ipynb`: tracking an NGBoost model's uncertainty as noise rises (needs
  `ngboost` and `matplotlib`).

Scripts in `examples/` (need the `examples` extra; they download their data on first run
and write CSV files to `results/` in the current directory):
- `generic_dataset.py`: any regression dataset.
- `qm9_pdv.py`: QM9 with a physicochemical descriptor vector.
- `moleculenet_gnn.py`: ESOL with graph neural network embeddings.
- `toxicity_classification.py`: Tox21 toxicity classification.

## Citation

If you use NoiseInject, please cite the software. Until the paper is published, cite the
software only:

```bibtex
@software{punt_noiseinject_software,
  title     = {NoiseInject: A Framework for Label Noise Robustness Testing},
  author    = {Punt, Adelaide},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.1.0},
  doi       = {10.5281/zenodo.20531238},
  url       = {https://doi.org/10.5281/zenodo.20531238}
}
```

The DOI above always resolves to the latest archived version. The accompanying paper,
*NoiseInject: A Benchmarking Framework to Study Noise Robustness in QSAR Models* by
Adelaide Punt, Thierry Hanser, Stéphane Werner and Garrett Morris, is under review at the
Journal of Cheminformatics. Its citation will be added here once it is published.

## Licence

MIT. See `LICENSE`.
