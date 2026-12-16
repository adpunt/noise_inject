# Changelog

All notable changes to NoiseInject are listed here, newest first.

## 1.1.0 — 2026-10-23

This is the release that accompanies the paper. It adds new noise conditions and fixes
bugs. It does not change the noise drawn by any condition that existed in 1.0.0: with the
same labels, seeds and levels, 1.0.0 and 1.1.0 give identical noisy labels.

### Added
- `RelativeNoiseInjector` and `RELATIVE_CONDITIONS`: nine regression conditions whose size
  is set in a unit you supply (for example a model's out-of-fold error) rather than in the
  label's own units. They are `dense_oofmse`, `sparse_dprime_p02/p05/p10`,
  `sparse_dprime_up_p02/p05/p10`, `hetero_seen` and `hetero_hidden`.
- `outlier_only_p01`, `outlier_only_p05` and `outlier_only_p10`: the outlier condition with
  the unchosen labels left alone. Under `outlier_pXX` every label moves and only the chosen
  ones move more; under `outlier_only_pXX` only the chosen ones move.
- `CHANGELOG.md`.

### Fixed
- `NoiseInjectorClassification.get_per_class_flip_rates` returned `None`. It now returns
  the dictionary of flip rates.
- `calculate_noise_metrics(..., y_noisy_dict=...)` raised `ValueError` because it asked
  for a method name that does not exist. It now uses `rms_normalized`.
- The range used to decide whether to emit a `DoseWarning` counted the unevenness of the
  noise twice, which made it far too wide when only a few labels carry the noise. This
  changes only when the warning fires, never the noise.
- Both notebooks and the example scripts crashed on `result.delivered_dose`, a name that
  no longer exists. They now use `realised_dose_label_units` and
  `realised_dose_fraction_of_spread`. `examples/generic_dataset.py` also referred to an
  undefined variable.
- `notebooks/02_uncertainty.ipynb` said the pooled uncertainty–noise correlation was the
  paper's per-sample noise-tracking metric. It is not. The notebook now scores
  uncertainty out-of-fold, as the paper does, and explains the difference between the
  pooled and per-level values.
- The minimum SciPy version is now 1.6. `metrics.py` uses `scipy.integrate.trapezoid`,
  which earlier versions do not have.

### Changed
- The README is rewritten. It no longer presents the Weibull curve fit or expected
  calibration error (ECE) as headline metrics, because the paper uses neither. Both are
  still computed and returned (`weibull_beta_*`, `weibull_tau_*`, `ece`).
- The warning for a model below `baseline_threshold` now names the columns it sets to NaN.
- `CITATION.cff` and `.zenodo.json` carry the same title, author and version.

## 1.0.0 — 2026-08-30 (not archived)

This version string was used by the paper's runs but was never tagged or archived on
Zenodo. Its changes are part of 1.1.0. **It is not backward compatible with 0.3.0.**

### Changed: regression noise is matched on amount
- The level passed to a regression condition (`dose`) is now the root-mean-square noise
  actually added, in the label's own units. Each condition solves for its own internal
  scale to hit it, so comparing two conditions at one level compares the kind of noise,
  not the amount.
- Shape and targeting are chosen separately. Shapes: `gaussian`, `student_t` (with
  `nu > 2`) and `laplace`. Targetings: `uniform`, `grouped_wider`, `grouped_shifted`,
  `outlier` and `censoring`. Censoring is set by the fraction of labels clipped rather
  than by a dose.
- `CONDITIONS` names each combination, and `NoiseInjectorRegression.from_condition` builds
  one. Condition names are composed the same way as in the Rust implementation used for
  QM9, so results from the two can be joined.

### Removed
- The six regression strategies of 0.3.0: `legacy`, `quantile`, `threshold`, `outlier`
  (selection by z-score), `hetero` and `valprop`. At one nominal setting they delivered
  between 0.49 and 2.00 times the same amount of noise, so comparisons between them
  measured amount rather than shape.
- `calibrate_sigma` and `calibrate_multiple_sigmas`. Regression needs no calibration step
  now. Classification calibration (`calibrate_flip_probability`) is unchanged.
- The noise sensitivity index (`nsi_*` columns), a straight-line slope of performance
  against noise. It is replaced by `auc_norm`.

### Added
- `inject_verbose`, returning an `InjectionResult` with the noisy labels, the noise added
  to each label, and a record of the run (solved scale, amount delivered, fraction of
  labels affected and more). `as_row()` turns the record into a dict for a results table.
- `noise_scale`, the per-label noise scale without drawing any noise, so held-out molecules
  can be scored against the pattern the training labels received.
- `reference` and `reference_groups` arguments, so held-out molecules are scored against
  the training set's cut-points and group selection.
- `selection_state`, a separate seed for which labels are chosen, so the same labels are
  chosen at every level.
- `dose_tolerance`, `DoseWarning` and `DoseError`. The injector checks the amount it
  delivered and warns if a draw lands outside the range expected by chance. It does not
  stop the run.
- `auc_norm`, the normalised area under the retention curve, as the main robustness
  metric in `calculate_noise_metrics` and `calculate_classification_metrics`, with
  `curve_stable` and `baseline_threshold`. A Weibull curve fit (`weibull_beta`,
  `weibull_tau`) was added beside it as a supplementary descriptor.

### Changed
- The description of `unc_noise_rho_pooled` in `calculate_uncertainty_metrics` used to
  call it the noise-tracking metric. It now says that it measures how uncertainty and
  noise rise together across levels, and that the per-level `unc_noise_rho` is the one
  for asking whether uncertainty picks out the noisy labels.

Fixes made to the new conditions before this version was used are described in the
commit messages between v0.3.0 and 1.0.0.

## 0.3.0 — 2026-06-03

Archived on Zenodo as 10.5281/zenodo.20532710.
