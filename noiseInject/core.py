"""
NoiseInject Core Module
Implements noise injection strategies for ML robustness testing
Supports both regression (continuous noise) and classification (label flips)

REGRESSION: THE DOSE IS THE RESULT, NOT THE KNOB
------------------------------------------------
Every regression condition solves for its own internal scale so that the
root-mean-square noise actually added equals the requested `dose`, in the
label's own units. Comparing conditions at a common nominal setting -- the
previous behaviour -- compares amount, not shape: the six superseded
strategies delivered between 0.49x and 2.00x the same amount of noise at one
setting, and their entire apparent severity ordering was explained by that.

The specification is `NOISE_DESIGN.md` in the qsar_qm_models repository
(sections 1, 2 and 6). It is implemented twice -- here and in
`rust/src/main.rs` -- and the two implementations are held together by an
executable cross-check (`scripts/crosscheck_injectors.py`, gate 2 of
`RERUN_PLAN.md` section 8), because they have silently drifted apart before.

Shape and targeting are separately selectable, mirroring the Rust side:

    distribution  -- the shape of each draw: gaussian, student_t, laplace
    strategy      -- who gets hit and how hard: uniform, grouped_wider,
                     grouped_shifted, outlier, censoring

Censoring is the one condition that is neither zero-mean nor dose-matched; it
is parameterised by the fraction of labels clipped and reports its delivered
dose as a diagnostic.
"""

import math
import warnings
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# The condition registry
# ---------------------------------------------------------------------------
# One string per run condition, so a job script, a results row and a figure
# label all carry the same name. Every entry maps to a (strategy,
# distribution, parameters) triple.
#
# Parameter provenance (NOISE_DESIGN.md section 2):
#   lambda = 3      within-laboratory error must be multiplied by about three
#                   to reach between-laboratory error (Avdeef 2019, corroborated
#                   by Llinas & Avdeef 2019 and Kalliokoski et al. 2013)
#   p = 1-10%       "for scientific routine data, not taken with utmost care,
#                   their fraction is typically between 1 percent and 10
#                   percent" (Hampel 2001)
#   group_fraction  no published number exists; 0.2 is a choice and is declared
#                   as one
#   rho = 0.62      share of total measurement variance carried by the
#                   group-level term (Bentz et al. 2013, Table 7)

CONDITIONS: Dict[str, Dict[str, Any]] = {
    'gaussian':        dict(strategy='uniform',         distribution='gaussian'),
    'student_t_nu10':  dict(strategy='uniform',         distribution='student_t', nu=10.0),
    'student_t_nu5':   dict(strategy='uniform',         distribution='student_t', nu=5.0),
    'student_t_nu3':   dict(strategy='uniform',         distribution='student_t', nu=3.0),
    'laplace':         dict(strategy='uniform',         distribution='laplace'),
    'grouped_wider':   dict(strategy='grouped_wider',   distribution='gaussian', lam=3.0, group_fraction=0.2),
    'grouped_shifted': dict(strategy='grouped_shifted', distribution='gaussian', rho=0.62),
    'outlier_p01':     dict(strategy='outlier',         distribution='gaussian', p=0.01, lam=3.0),
    'outlier_p05':     dict(strategy='outlier',         distribution='gaussian', p=0.05, lam=3.0),
    'outlier_p10':     dict(strategy='outlier',         distribution='gaussian', p=0.10, lam=3.0),
    # Censoring is swept on its own axis, so the LEVEL is the fraction of labels
    # clipped rather than a dose. One entry, not one per fraction: baking the
    # fraction into the name as well would put the same number in two places, and
    # a "level 0" run would then still clip -- so the clean baseline would not be
    # clean. The reported name is derived from the level, as `censoring_25`.
    'censoring':       dict(strategy='censoring',       distribution='gaussian', side='upper'),
    # ADDED 2026-09-23. The same outlier mechanism with the UNSELECTED
    # molecules left alone -- base=0.0 rather than the 1.0 above. Under
    # outlier_p* every label moves and the mask names only the widened
    # fraction, so an oracle removing exactly the named molecules leaves behind
    # the share of variance the rest carry: half of it at p=0.10, and more at
    # smaller p. Here the mask names every molecule that moved, so the oracle
    # can reach all of the injected error.
    #
    # Both belong in the sweep. The pair is what separates "a detector cannot
    # find the corrupted molecules" from "finding them does not help", which
    # every null result in this suite so far has been unable to tell apart.
    'outlier_only_p01': dict(strategy='outlier', distribution='gaussian', p=0.01, lam=3.0, base=0.0),
    'outlier_only_p05': dict(strategy='outlier', distribution='gaussian', p=0.05, lam=3.0, base=0.0),
    'outlier_only_p10': dict(strategy='outlier', distribution='gaussian', p=0.10, lam=3.0, base=0.0),
}

REGRESSION_STRATEGIES = ('uniform', 'grouped_wider', 'grouped_shifted', 'outlier', 'censoring')
REGRESSION_DISTRIBUTIONS = ('gaussian', 'student_t', 'laplace')

CLASSIFICATION_STRATEGIES = ('uniform', 'class_imbalance', 'binary_asymmetric',
                             'instance_noise', 'class_dependent',
                             'confusion_directed', 'grouped_flip')

# The classification conditions that need one integer group id per molecule.
GROUPED_CLASSIFICATION_STRATEGIES = ('grouped_flip',)

# Conditions whose per-molecule noise scale is the same for every molecule.
# grouped-shifted belongs here: every group's offset is drawn from the same
# distribution, so every molecule is equally affected in expectation and the
# scale carries no per-molecule information -- what differs by group is the
# DIRECTION, which is the mechanism, not a magnitude a model could rank.
_CONSTANT_SCALE_STRATEGIES = ('uniform', 'grouped_shifted')


# ---------------------------------------------------------------------------
# WHO GETS HIT -- shared by the regression and classification injectors
# ---------------------------------------------------------------------------
# These three were methods of NoiseInjectorRegression until 2026-12-16, when the
# classification grouped flip needed the same group selection. They are module
# level so there is ONE implementation of each: the methods below delegate here,
# and every existing caller of the methods keeps working. A specification with
# two implementations is how the two halves of this study drifted apart before.

def selection_rng(seed) -> np.random.RandomState:
    """The generator for WHO gets hit, XORed away from the shape draws.

    The XOR keeps the selection stream separate from the shape stream even when
    both are derived from one number, so a caller may hand the same seed to both.
    """
    if seed is None:
        return np.random.RandomState()
    return np.random.RandomState((int(seed) ^ 0x5CA1E) & 0xFFFFFFFF)


def require_groups(groups, n):
    """The group assignment, checked for presence and length."""
    if groups is None:
        raise ValueError(
            "grouped noise needs a group assignment: pass groups=<array of ints>, "
            "one per molecule (e.g. from assign_scaffold_groups)")
    groups = np.asarray(groups).flatten()
    if len(groups) != n:
        raise ValueError(f"groups has length {len(groups)}, labels have {n}")
    return groups


def select_affected_group_ids(groups: np.ndarray, f: float,
                              sel: np.random.RandomState) -> set:
    """Choose whole groups until the affected MOLECULE fraction is closest to f.

    Selecting a fraction of *groups* is what the first draft did, and it does
    not control who gets hit: real Murcko scaffolds are very unevenly sized.
    Measured on 10,000 QM9 molecules, where 32% share one empty (acyclic)
    scaffold, a nominal group fraction of 0.2 delivered an affected molecule
    fraction anywhere between 0.067 and 0.551. So select by molecule count,
    stop at the closest approach to f, and record what was realised.
    """
    uniq, inverse = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inverse, minlength=len(uniq))
    n = len(groups)
    order = sel.permutation(len(uniq))

    chosen = []
    cum = 0
    for g in order:
        if cum > 0 and abs((cum + sizes[g]) / n - f) > abs(cum / n - f):
            continue  # this group overshoots; try a smaller one
        chosen.append(g)
        cum += sizes[g]
        if cum / n >= f:
            break
    return {uniq[i] for i in chosen}


def dose_tolerance(shape, effective_n, nu=None):
    """How close the realised dose can be expected to land, for THIS condition.

    `shape` is the UNSCALED draw, not the delivered noise. The scale map's
    unevenness belongs to `effective_n` and to nothing else; see the note at the
    call site.

    Derived, not hand-kept. The sampling spread of a root-mean-square estimate
    depends on the fourth moment and on how many independent contributions it is
    averaged over, so a heavy-tailed shape and a group-level term are both
    imprecise for the same structural reason -- not because they are defective.
    Keeping a list of "unstable conditions" instead would need editing every time
    a condition is added, and would silently stop covering the new one.

    Three standard errors, floored at the half a percent the design quotes for
    the full QM9 label column.

    Student-t at nu <= 4 has NO fourth moment, so the sample kurtosis below does
    not converge and cannot be used. It used to get a flat 15% at every sample
    size, which is the only band here that did not shrink as the sample grew --
    far too tight on the splits the jobs run (measured on the Rust side, 200
    draws at nu = 3 and level 0.5: 21 of 200 outside the band at 1,000 labels)
    and far too loose on a full label column. Settled by the author 2026-08-29:
    make it shrink.

    The rate is not one over the square root of the count. For 2 < nu < 4 the
    sample second moment is in the domain of attraction of a stable law of index
    nu/2, so it converges at n**(1 - 2/nu), and the root-mean-square inherits
    that; the exponent returns to the ordinary square-root rate exactly at
    nu = 4. The constant is CALIBRATED rather than chosen: at nu = 3 and 1,000
    labels the measured spread of the delivered amount is 13%, which fixes it at
    1.3, and the same rule predicts 3.3% at 60,000 labels against 4.0% measured.

    Matches `dose_tolerance` in `rust/src/main.rs`.
    """
    HEAVY_TAIL_SE_AT_UNIT_N = 1.3
    if nu is not None and float(nu) <= 4.0:
        n_eff = max(float(effective_n), 1.0)
        se = HEAVY_TAIL_SE_AT_UNIT_N * n_eff ** (2.0 / float(nu) - 1.0)
        return max(3.0 * se, 0.005)
    shape = np.asarray(shape, dtype=float)
    n_eff = max(float(effective_n), 1.0)
    m2 = float(np.mean(shape ** 2))
    m4 = float(np.mean(shape ** 4))
    kurtosis = min(max(m4 / (m2 * m2), 3.0), 60.0) if m2 > 0 else 3.0
    se = math.sqrt((kurtosis - 1.0) / (4.0 * n_eff))
    return max(3.0 * se, 0.005)


class DoseWarning(UserWarning):
    """The injector delivered an amount outside the band its tolerance allows.

    A warning and not an error, deliberately. The band is three standard errors,
    so a working injector trips it by chance on roughly 1% of draws at the sizes
    the experimental datasets have, and stopping there would discard a sound run
    over an unlucky draw. Nothing is lost by continuing: the delivered amount is
    recorded on every row beside the amount requested.

    A single one of these is expected. The same offset on every draw is the
    defect this exists to catch.
    """


class DoseError(RuntimeError):
    """A delivered amount that must stop the caller.

    Nothing in this package raises it: the check above warns instead, for the
    reason in `DoseWarning`. It stays defined and exported so a caller that wants
    a missed draw to be fatal has one exception to raise and to catch, and so
    that callers which already re-raise it past a broad `except Exception` keep
    working. KIRBy re-raises it alongside `RunIntegrityError`.
    """


class InjectionResult:
    """Everything one injection produced, including its provenance.

    The single reason the dose confound went unnoticed for the life of the
    project is that nothing recorded how much noise was actually delivered.
    Every field below exists to be written to a results row
    (`RERUN_PLAN.md` section 5.2).
    """

    # The field names match `NoisePlan` in `rust/src/main.rs` exactly. Two names
    # for one quantity is how the same values ended up captioned with two
    # different metrics on facing pages of the paper.
    __slots__ = ('y_clean', 'y_noisy', 'epsilon', 'noise_scale', 'condition',
                 'strategy', 'distribution', 'params', 'target_dose_label_units',
                 'unit_dose_g', 'solved_scale', 'realised_dose_label_units',
                 'realised_dose_fraction_of_spread', 'affected_molecule_fraction',
                 'mean_epsilon', 'effective_n', 'n_groups', 'largest_group_share',
                 'seed', 'scale_is_degenerate', 'censoring_limit',
                 'clean_label_mean', 'clean_label_sd')

    def __init__(self, **kwargs):
        for name in self.__slots__:
            setattr(self, name, kwargs.get(name))

    def as_row(self) -> Dict[str, Any]:
        """The provenance fields, for writing beside every result."""
        return {
            'noise_type': self.condition,
            'shape_name': self.distribution,
            'targeting_name': self.strategy,
            'unit_dose_g': self.unit_dose_g,
            'solved_scale': self.solved_scale,
            'target_dose_label_units': self.target_dose_label_units,
            'realised_dose_label_units': self.realised_dose_label_units,
            'realised_dose_fraction_of_spread': self.realised_dose_fraction_of_spread,
            'mean_epsilon': self.mean_epsilon,
            'affected_molecule_fraction': self.affected_molecule_fraction,
            'effective_n': self.effective_n,
            'censoring_limit': self.censoring_limit,
            'n_groups': self.n_groups,
            'largest_group_share': self.largest_group_share,
            'clean_label_mean': self.clean_label_mean,
            'clean_label_sd': self.clean_label_sd,
            'seed': self.seed,
            'scale_is_degenerate': self.scale_is_degenerate,
        }

    def __iter__(self):
        """Backwards-compatible unpacking: y_noisy, noise_scale, epsilon."""
        return iter((self.y_noisy, self.noise_scale, self.epsilon))

    def __repr__(self):
        return (f"InjectionResult(noise_type={self.condition!r}, "
                f"target={self.target_dose_label_units:.4g}, "
                f"realised={self.realised_dose_label_units:.4g}, "
                f"affected={self.affected_molecule_fraction:.4g})")


class NoiseInjectorRegression:
    """
    Inject dose-matched noise into continuous target values.

    Shape (`distribution`):
        - gaussian:  the reference case
        - student_t: heavy-tailed; nu must exceed 2 or the variance -- and so
                     "the same amount of noise" -- is undefined
        - laplace:   the shape actually fitted to real bioactivity error

    Targeting (`strategy`):
        - uniform:         every molecule gets the same scale
        - grouped_wider:   molecules in a fraction of groups get a wider error,
                           still centred on the true value
        - grouped_shifted: every group's labels are pushed in one direction by
                           a constant, plus a within-molecule error
        - outlier:         a randomly chosen fraction get a wider error.
                           Selection is RANDOM, not by label value: a mistyped
                           unit is a property of the record, not of the value
        - censoring:       values past a limit are recorded as the limit.
                           Not zero-mean, not dose-matched

    The `dose` argument to `inject`/`inject_verbose` is the root-mean-square
    noise to deliver, in the label's own units. The RMS is the right moment to
    match because R-squared and RMSE are second-moment quantities.

    Reproducibility: a fresh generator is built per instance and advanced by
    every draw, so calling inject() twice on one instance gives different
    noise. Callers that need a deterministic realisation construct a fresh
    injector per call.
    """

    def __init__(self, strategy: str = 'uniform', distribution: str = 'gaussian',
                 random_state: Optional[int] = None,
                 selection_state: Optional[int] = None, **params):
        """
        Args:
            strategy: one of REGRESSION_STRATEGIES
            distribution: one of REGRESSION_DISTRIBUTIONS
            random_state: seed for the SHAPE draws
            selection_state: seed for WHO GETS HIT. Defaults to random_state.
                Pin it when random_state varies per noise level, so the affected
                molecules stay the same across the level grid.
            **params: condition parameters (nu, lam, group_fraction, rho, p,
                      censored_fraction, side). May also be supplied per call.
        """
        if strategy not in REGRESSION_STRATEGIES:
            raise ValueError(f"strategy must be one of {REGRESSION_STRATEGIES}, got {strategy!r}")
        if distribution not in REGRESSION_DISTRIBUTIONS:
            raise ValueError(f"distribution must be one of {REGRESSION_DISTRIBUTIONS}, got {distribution!r}")

        nu = params.get('nu')
        if distribution == 'student_t':
            if nu is None:
                raise ValueError("student_t requires nu")
            if float(nu) <= 2.0:
                raise ValueError(
                    f"student_t requires nu > 2 (got {nu}); at nu <= 2 the variance is "
                    "undefined and dose matching stops meaning anything")

        self.strategy = strategy
        self.distribution = distribution
        self.params = dict(params)
        self.random_state = random_state
        self.selection_state = selection_state
        self.rng = np.random.RandomState(random_state)

    # ------------------------------------------------------------------
    @classmethod
    def from_condition(cls, condition: str, random_state: Optional[int] = None,
                       selection_state: Optional[int] = None):
        """Build from a registry name, e.g. 'student_t_nu5' or 'censoring'.

        Censoring has one registry entry. Its level is the fraction clipped, and
        the reported name (e.g. 'censoring_25') is derived from that level.
        """
        if condition not in CONDITIONS:
            raise ValueError(f"unknown condition {condition!r}; known: {sorted(CONDITIONS)}")
        spec = dict(CONDITIONS[condition])
        strategy = spec.pop('strategy')
        distribution = spec.pop('distribution')
        inj = cls(strategy=strategy, distribution=distribution,
                  random_state=random_state, selection_state=selection_state,
                  **spec)
        inj.condition = condition
        return inj

    def _shape_name(self) -> str:
        """The shape's name. Matches `NoiseShape::name` in `rust/src/main.rs`."""
        if self.distribution == 'student_t':
            nu = self.params.get('nu')
            return 'student_t' if nu is None else f"student_t_nu{float(nu):g}"
        return self.distribution

    @property
    def condition(self) -> str:
        """This configuration's name, composed the way the QM9 injector composes it.

        One rule, not a lookup against the registry. `condition_name` in
        `qsar_qm_models/rust/src/main.rs` builds the name from the targeting,
        the contaminated fraction where there is one, and the shape; results
        rows from the two pipelines are joined on this string, so a second rule
        here means they cannot be joined.

        The previous fallback returned `outlier/laplace` for anything the
        registry did not list. QM9 writes `outlier_p05_laplace` for the same
        configuration, and worse, `outlier/laplace` is ALSO what 1% and 10%
        contamination came out as: the fraction is in no results column, so
        dropping it from the name loses it from the results entirely.

        Every registry name comes out of this rule unchanged, which
        `test_condition_names_match_the_registry` asserts.
        """
        if getattr(self, '_condition', None):
            return self._condition
        shape = self._shape_name()
        if self.strategy == 'uniform':
            return shape
        if self.strategy == 'censoring':
            # The clipped fraction IS the level here, so the name is only
            # complete once a level has been injected. `_inject_censoring`
            # sets it, deriving the percentage from the level it was given.
            return 'censoring'
        if self.strategy == 'outlier':
            p = self.params.get('p')
            # `base` is the multiplier on the molecules the selection did not
            # pick. At the default 1.0 their labels still move, so the two
            # families are different noise and must not share a name.
            stem = 'outlier' if float(self.params.get('base', 1.0)) else 'outlier_only'
            base = stem if p is None else f"{stem}_p{int(round(float(p) * 100)):02d}"
        else:
            base = self.strategy
        return base if self.distribution == 'gaussian' else f"{base}_{shape}"

    @condition.setter
    def condition(self, value):
        self._condition = value

    @property
    def scale_is_degenerate(self) -> bool:
        """True when every molecule gets the same noise scale.

        For the three shape-only conditions the per-molecule scale is constant,
        so "which molecules are unreliable" is UNDEFINED there -- not zero. A
        rank correlation against a constant must never be reported. This is a
        property of the condition, not a defect.
        """
        return self.strategy in _CONSTANT_SCALE_STRATEGIES

    # ------------------------------------------------------------------
    # SHAPE
    # ------------------------------------------------------------------
    def _shape_unit_sd(self, **params) -> float:
        """The standard deviation of one unscaled draw from the shape."""
        if self.distribution == 'student_t':
            nu = float(self._param('nu', params))
            return math.sqrt(nu / (nu - 2.0))
        if self.distribution == 'laplace':
            return math.sqrt(2.0)
        return 1.0

    def _draw_shape(self, n: int, **params) -> np.ndarray:
        """n draws from the shape, at its natural scale (unit_sd as above)."""
        if self.distribution == 'student_t':
            nu = float(self._param('nu', params))
            z = self.rng.standard_normal(n)
            v = self.rng.chisquare(nu, size=n)
            return z / np.sqrt(v / nu)
        if self.distribution == 'laplace':
            # Inverse transform, unit scale b = 1 -> sd = sqrt(2)
            u = self.rng.random_sample(n) - 0.5
            return -np.sign(u) * np.log1p(-2.0 * np.abs(u))
        return self.rng.standard_normal(n)

    def _param(self, name: str, params: Dict[str, Any], default=None):
        if name in params and params[name] is not None:
            return params[name]
        if name in self.params and self.params[name] is not None:
            return self.params[name]
        if default is not None:
            return default
        raise ValueError(f"{self.strategy}/{self.distribution} requires parameter {name!r}")

    # ------------------------------------------------------------------
    # TARGETING -- the per-molecule scale map
    # ------------------------------------------------------------------
    def _selection_rng(self) -> np.random.RandomState:
        """A generator for WHO gets hit, separate from the shape draws.

        It is re-seeded on every call, so the scale map is a deterministic
        function of (seed, groups, parameters) and does not depend on how many
        shape draws have happened. That is what the confound control needs: the
        *pattern* of unreliability must be the same column at every noise level,
        including zero, or the zero-noise subtraction is comparing two different
        patterns rather than isolating the effect of the noise.

        `selection_state` is that seed when it is set, and `random_state` when it
        is not. A caller that varies `random_state` per LEVEL -- so each level
        draws its own shape -- must pin `selection_state` to something that does
        NOT vary with the level, or the affected molecules change from level to
        level and the pattern column describes an injection that never happened.
        Measured on a 120-molecule fixture before this existed: for outlier_p10
        the pattern and the realised scale had Spearman -0.10, and their top-15%
        sets overlapped 3 of 18.
        """
        seed = getattr(self, 'selection_state', None)
        if seed is None:
            seed = self.random_state
        return selection_rng(seed)

    def scale_map(self, y: np.ndarray, groups: Optional[np.ndarray] = None,
                  reference_groups: Optional[np.ndarray] = None,
                  **params) -> Tuple[np.ndarray, float]:
        """Per-molecule multipliers at unit scale, and the affected fraction.

        Deterministic given (seed, groups, parameters): the two selection rules
        draw from a separately seeded generator, so calling this twice on one
        injector returns the same map both times.

        `reference_groups` is the assignment the SELECTION is made on, defaulting
        to `groups`. It matters only when scoring molecules that were not the
        ones injected: the affected groups must be the ones the TRAINING labels
        were exposed to, then looked up by group id for whoever is being scored.
        Re-running the selection over the held-out molecules' own groups picks a
        different set -- measured on a 40-group split, two of eight corrupted
        groups went unmarked -- so the "does the model learn where the data is
        unreliable" question would be scored against the wrong target.
        """
        y = np.asarray(y).flatten()
        n = len(y)
        sel = self._selection_rng()

        if self.strategy == 'uniform':
            # 1.0, not 0.0: every molecule IS affected. The alternative reading,
            # "no targeting applies", is defensible for the name but cannot
            # share the column with the selection rules' fractions, and it left
            # this implementation disagreeing with itself -- grouped-shifted,
            # which also perturbs everything, already recorded 1.0. Settled
            # 2026-08-26 across all three implementations; see NOISE_DESIGN.md
            # section 5.1c.
            return np.ones(n), 1.0

        if self.strategy == 'grouped_wider':
            lam = float(self._param('lam', params))
            f = float(self._param('group_fraction', params))
            groups = self._require_groups(groups, n)
            # The selection is made on the reference assignment; membership is
            # then looked up by group id for the molecules actually passed.
            ref_g = groups if reference_groups is None else \
                np.asarray(reference_groups).flatten()
            chosen = self._select_affected_group_ids(ref_g, f, sel)
            affected = np.isin(groups, list(chosen))
            scales = np.where(affected, lam, 1.0)
            return scales, float(affected.mean())

        if self.strategy == 'grouped_shifted':
            # The scale map is uniform; the group structure enters as an
            # additive offset in `_draw_epsilon`, not as a multiplier.
            return np.ones(n), 1.0

        if self.strategy == 'outlier':
            lam = float(self._param('lam', params))
            p = float(self._param('p', params))
            # The multiplier on the molecules the selection did NOT pick.
            # 1.0 keeps the existing behaviour, where every label moves and the
            # selected fraction is only widened. 0.0 leaves the rest exactly as
            # they were, so the molecules named by the mask are the only ones
            # that moved.
            base = float(self._param('base', params, default=1.0))
            hit = sel.random_sample(n) < p
            scales = np.where(hit, lam, base)
            return scales, float(hit.mean())

        if self.strategy == 'censoring':
            # Not dose-matched; the scale map is not used to solve anything.
            return np.ones(n), float(self._param('censored_fraction', params))

        raise AssertionError(f"unhandled strategy {self.strategy!r}")

    _require_groups = staticmethod(require_groups)

    @staticmethod
    def _select_affected_group_ids(groups: np.ndarray, f: float,
                                   sel: np.random.RandomState) -> set:
        """`select_affected_group_ids` above; one implementation, two injectors."""
        return select_affected_group_ids(groups, f, sel)

    # ------------------------------------------------------------------
    # THE DOSE SOLVER
    # ------------------------------------------------------------------
    def unit_dose(self, scales: np.ndarray, **params) -> float:
        """G -- the root-mean-square of the scale map times the shape's unit sd.

        The scale that delivers a target dose tau is then simply tau / G.
        """
        scales = np.asarray(scales, dtype=float)
        return float(np.sqrt(np.mean(scales ** 2)) * self._shape_unit_sd(**params))

    # ------------------------------------------------------------------
    # INJECTION
    # ------------------------------------------------------------------
    def inject_verbose(self, y: np.ndarray, dose: float,
                       groups: Optional[np.ndarray] = None,
                       reference: Optional[np.ndarray] = None,
                       reference_groups: Optional[np.ndarray] = None,
                       **params) -> InjectionResult:
        """Inject noise and return it with everything needed to trace it.

        Args:
            y: clean labels
            dose: target root-mean-square noise, in the label's own units.
                  Ignored by censoring, which is parameterised by the fraction
                  of labels clipped.
            groups: integer group id per molecule; required by the two grouped
                    conditions
            reference: the labels whose distribution defines any cut-point.
                       Defaults to y. Pass the TRAINING labels to score
                       held-out molecules against the pattern the training set
                       was exposed to.

        Returns:
            InjectionResult. It also unpacks as (y_noisy, noise_scale, epsilon)
            for callers that want the three arrays.
        """
        y = np.asarray(y, dtype=float).flatten()
        n = len(y)
        dose = float(dose)
        if dose < 0:
            raise ValueError(f"dose must be non-negative, got {dose}")

        ref = y if reference is None else np.asarray(reference, dtype=float).flatten()
        n_groups, largest_share = self._group_summary(groups)

        if self.strategy == 'censoring':
            # The level IS the censored fraction here, not a dose.
            return self._inject_censoring(y, ref, n_groups, largest_share,
                                          censored_fraction=dose, **params)

        # Zero dose is exactly zero. Not a small number -- the negative control
        # the old reconstruction never had.
        if dose == 0.0:
            zeros = np.zeros(n)
            return self._result(y, zeros, zeros, dose, unit_dose=float('nan'),
                                solved_scale=0.0, affected=0.0,
                                n_groups=n_groups, largest_share=largest_share,
                                params=params)

        scales, affected = self.scale_map(y, groups=groups,
                                         reference_groups=reference_groups, **params)
        # A GROUPED CONDITION THAT SELECTED NOBODY IS NOT THAT CONDITION.
        #
        # `grouped_wider` chooses whole scaffold families and widens them. When
        # the caller passes `reference_groups`, the choice is made on THOSE
        # families and looked up here by group id. If the labels being injected
        # come from a split that shares no family with the reference -- which is
        # what a scaffold split guarantees, and the experimental runner raises if
        # it is ever untrue -- the lookup matches nothing, every molecule takes a
        # scale of 1.0, and the result is plain noise wearing a grouped name. It
        # is silent: the dose is still delivered, the row still says
        # `grouped_wider`, and nothing downstream can tell.
        #
        # That is exactly what happened to the validation labels the four neural
        # families stop training against, on all three experimental datasets.
        #
        # Describing a pattern is different from applying one and must stay
        # different: `noise_scale()` legitimately returns a flat map for held-out
        # molecules, because the pattern their region was exposed to IS flat when
        # whole families are held out. That path does not come through here. This
        # check guards INJECTION only.
        if (self.strategy == 'grouped_wider' and reference_groups is not None
                and affected == 0.0):
            raise ValueError(
                f"{self.condition} selected no molecule to widen. The affected "
                f"families were chosen on `reference_groups` and none of them "
                f"appears in `groups`, so this would inject plain noise under a "
                f"grouped name. If these labels are a separate split -- "
                f"validation, say -- omit `reference_groups` so the selection is "
                f"drawn over their own families at the same molecule fraction. "
                f"Keep `reference` either way: it fixes the cut-point and is a "
                f"different argument. To DESCRIBE the pattern a held-out molecule "
                f"was exposed to, rather than apply one, call noise_scale().")
        g = self.unit_dose(scales, **params)
        solved = dose / g

        if self.strategy == 'grouped_shifted':
            # `solved`, not `dose`. Both parts of the offset are drawn at the
            # shape's OWN spread, exactly like every other condition, so they
            # take the solved scale like every other condition. Passing the
            # target instead delivered sqrt 2 times too much under Laplace and
            # sqrt(5/3) under Student-t; Gaussian has unit spread, which is why
            # the registry never showed it.
            epsilon = self._draw_grouped_shifted(y, solved, groups, **params)
            noise_scale = np.full(n, dose)
            # No per-molecule scale map here, so the delivered amount and the
            # draw have the same fourth moment.
            tail_of = epsilon
        else:
            shape = self._draw_shape(n, **params)
            epsilon = shape * (solved * scales)
            noise_scale = solved * scales * self._shape_unit_sd(**params)
            # The DRAW, not the delivered amount. How unevenly the scale map
            # spreads the noise is already in `effective_n` below, which is
            # (sum s^2)^2 / sum s^4 over the same map; taking the fourth moment
            # of `epsilon` would count that unevenness a second time. It is only
            # visible once a scale can be zero: at outlier_only_p01, 63 of 5,000
            # molecules carry the whole amount, and the doubled-draw test that
            # every other condition trips stayed silent because the band had
            # opened to 145% where 27% is what 63 independent contributions
            # allow. The rust port carries the same expression.
            tail_of = shape

        # How much was actually delivered, CHECKED rather than merely recorded.
        # The Python injector wrote the realised amount into the provenance and
        # never looked at it, which is how the grouped-shifted scale above stayed
        # wrong through every run in the project.
        #
        # It WARNS; it does not stop. The band is three standard errors of a
        # root-mean-square estimate, so a working injector lands outside it by
        # chance -- measured on the real experimental labels and scaffolds, about
        # 1% of draws for student_t_nu5 and grouped_shifted at n around a
        # thousand. Stopping there would throw away a sound run for a draw that
        # was merely unlucky, and nothing is lost by continuing: the amount
        # actually delivered is on every row already
        # (`realised_dose_label_units`), beside the amount asked for, so a run
        # can be filtered afterwards for draws that landed wide.
        #
        # What the check is FOR is the other case: the defect it would have
        # caught was a fixed scale error present on every single draw, 29-51%
        # depending on the shape. Censoring is swept on its own axis and has no
        # target amount, so it returned above without reaching here.
        effective_n = self._effective_n(n, scales, params, n_groups, groups=groups)
        realised = float(np.sqrt(np.mean(epsilon ** 2)))
        tol = dose_tolerance(tail_of, effective_n,
                             nu=params.get('nu', self.params.get('nu')))
        if abs(realised / dose - 1.0) > tol:
            warnings.warn(
                f"{self.condition} delivered {realised:.6f} against a target of "
                f"{dose:.6f} ({100 * (realised / dose - 1.0):+.2f}%), outside the "
                f"{100 * tol:.2f}% band that {effective_n:.0f} effective "
                f"observations allow. One draw landing outside a three-sigma band "
                f"is expected; the same offset on EVERY draw is not. The delivered "
                f"amount is recorded on the row.",
                DoseWarning, stacklevel=2)

        return self._result(y, epsilon, noise_scale, dose, unit_dose=g,
                            solved_scale=solved, affected=affected,
                            n_groups=n_groups, largest_share=largest_share,
                            params=params, scales=scales, groups=groups,
                            effective_n=effective_n)

    def _draw_grouped_shifted(self, y, scale, groups, **params):
        """Group-level offset plus a within-molecule error.

            eps_i = sqrt(rho)*s*b_g(i) + sqrt(1-rho)*s*e_i

        b and e are draws from the shape at its own spread, and `s` is the
        solved scale the dose solver returned, so the two variances sum to the
        target by construction. rho is the share of total variance
        carried by the group-level term: 0.62, from Bentz et al. (2013) Table 7,
        where the laboratory term carries 62% of the variance in log efflux
        ratio across 23 laboratories.

        The offsets are NOT centred. This condition is not zero-mean in any one
        run, and that is the mechanism being tested: error pushed in one
        direction hurts far more than error that scatters.
        """
        groups = self._require_groups(groups, len(y))
        rho = float(self._param('rho', params, default=0.62))
        if not 0.0 <= rho <= 1.0:
            raise ValueError(f"rho must lie in [0, 1], got {rho}")
        uniq, inverse = np.unique(groups, return_inverse=True)
        b = self._draw_shape(len(uniq), **params)
        e = self._draw_shape(len(y), **params)
        return scale * (math.sqrt(rho) * b[inverse] + math.sqrt(1.0 - rho) * e)

    def _inject_censoring(self, y, ref, n_groups, largest_share, **params):
        """Clip values past an assay limit to the limit itself.

        The most prevalent real mechanism -- Svensson et al. report 25-63% of
        labels censored in ten of fifteen real industrial assays -- and the only
        one that biases labels in one direction instead of scattering them.
        Not zero-mean, so it is not dose-matched; it gets its own axis.
        """
        frac = float(self._param('censored_fraction', params))
        side = str(self._param('side', params, default='upper'))
        if not 0.0 <= frac < 1.0:
            raise ValueError(f"censored_fraction must lie in [0, 1), got {frac}")
        # The reported name carries the fraction, derived from the level rather
        # than stored beside it. Matches `condition_name` in rust/src/main.rs.
        pct = int(round(frac * 100))
        self._condition = f"censoring_{pct}" if side == 'upper' else f"censoring_lower_{pct}"

        if frac == 0.0:
            zeros = np.zeros(len(y))
            return self._result(y, zeros, zeros, target_dose=float('nan'),
                                unit_dose=float('nan'), solved_scale=float('nan'),
                                affected=0.0, n_groups=n_groups,
                                largest_share=largest_share, params=params)

        if side == 'upper':
            limit = float(np.quantile(ref, 1.0 - frac))
            y_noisy = np.minimum(y, limit)
        elif side == 'lower':
            limit = float(np.quantile(ref, frac))
            y_noisy = np.maximum(y, limit)
        else:
            raise ValueError(f"side must be 'upper' or 'lower', got {side!r}")

        epsilon = y_noisy - y
        # The noise scale of a censored molecule is the distance it was moved;
        # unlike the zero-mean conditions this is a deterministic function of
        # the label, which is what makes censoring the label-keyed condition.
        noise_scale = np.abs(epsilon)
        censored = self._censored_set(y, ref, limit, frac, side)
        return self._result(y, epsilon, noise_scale, target_dose=float('nan'),
                            unit_dose=float('nan'), solved_scale=float('nan'),
                            affected=float(censored.mean()),
                            n_groups=n_groups, largest_share=largest_share,
                            params=params, censoring_limit=limit)

    @staticmethod
    def _censored_set(y, ref, limit, frac, side):
        """Which molecules count as censored. Changes no label, only the count.

        WHY THIS IS NOT A COMPARISON AGAINST THE LIMIT
        ----------------------------------------------
        The count used to be "how many labels the clip actually MOVED", which is
        `y > limit`. On a coarsely recorded assay a block of labels sits exactly
        ON the limit; clipping leaves them where they are, so they were never
        counted. LogD is recorded to one decimal place -- 72 distinct values
        across 5,039 molecules -- and asking for 10% clipped moved 8.57%.

        Widening it to `y >= limit` is worse, not better, and this was measured
        rather than argued. It swings from excluding the whole tie block to
        including all of it, and the requested fraction lies inside the block:

            asked   y > limit   y >= limit
             10%       8.57%       10.14%
             20%      19.88%       22.15%
             25%      24.69%       27.29%
             40%      39.39%       42.83%
             50%      49.39%       52.93%

        so at four of the five levels the wider rule misses by MORE. No single
        value can separate the tie block, in either direction.

        THE RULE
        --------
        On the reference labels -- the training set, whose distribution defines
        the assay limit -- the censored set is the top `k = round(frac * n)` by
        rank, ties broken by position. That is exactly the requested fraction at
        every level, by construction, and it changes no label: the k-th largest
        value IS the quantile cut on every dataset measured, so the same
        molecules are clipped to the same value as before.

        On any other split the limit is a fixed property of the assay, so the
        censored set is whatever sits at or past it. A held-out set does not get
        the same fraction censored as training, and it should not: that is the
        measurement, not an error.
        """
        n = len(y)
        if frac <= 0.0 or n == 0:
            return np.zeros(n, dtype=bool)
        on_reference = (ref.shape == y.shape and np.array_equal(ref, y))
        if on_reference:
            k = int(round(frac * n))
            order = np.argsort(-y if side == 'upper' else y, kind='stable')
            censored = np.zeros(n, dtype=bool)
            censored[order[:k]] = True
            return censored
        return (y >= limit) if side == 'upper' else (y <= limit)

    def _result(self, y, epsilon, noise_scale, target_dose, unit_dose,
                solved_scale, affected, n_groups, largest_share, params,
                censoring_limit=None, effective_n=None, scales=None, groups=None):
        y_noisy = y + epsilon
        sd = float(np.std(y))
        realised = float(np.sqrt(np.mean(epsilon ** 2)))
        if effective_n is None:
            effective_n = self._effective_n(len(y), scales, params, n_groups,
                                            groups=groups)
        return InjectionResult(
            y_clean=y, y_noisy=y_noisy, epsilon=epsilon, noise_scale=noise_scale,
            condition=self.condition, strategy=self.strategy,
            distribution=self.distribution,
            params={**self.params, **params},
            target_dose_label_units=target_dose, unit_dose_g=unit_dose,
            solved_scale=solved_scale,
            realised_dose_label_units=realised,
            realised_dose_fraction_of_spread=(realised / sd if sd > 1e-12 else float('nan')),
            affected_molecule_fraction=affected,
            mean_epsilon=float(np.mean(epsilon)),
            effective_n=effective_n,
            n_groups=n_groups, largest_group_share=largest_share,
            clean_label_mean=float(np.mean(y)), clean_label_sd=sd,
            seed=self.random_state, censoring_limit=censoring_limit,
            scale_is_degenerate=self.scale_is_degenerate,
        )

    def _effective_n(self, n, scales, params, n_groups=None, groups=None):
        """How many independent contributions the delivered dose is averaged over.

        NOT the molecule count. A scale map that concentrates the noise on a few
        molecules, or a group-level term drawn once per scaffold group, pins the
        realised dose far less precisely than the raw count suggests. This is
        what makes the dose tolerance derivable instead of a hand-kept list of
        "unstable" conditions. Matches `effective_n` in `rust/src/main.rs`.
        """
        if self.strategy == 'grouped_shifted':
            rho = float(self._param('rho', params, default=0.62))
            # NOT the group count. The group term is averaged over molecules, so
            # a few large groups dominate: the effective number of independent
            # group contributions is (sum n_g)^2 / sum n_g^2, which on real QM9
            # scaffolds is 189 against a group COUNT of 30,313 -- a factor of
            # 160. Using the count overstates the precision of the delivered
            # dose by the same factor and makes the flat-dose gate fail on
            # sampling variability that was never a defect.
            g = self._effective_group_count(groups, n)
            return 1.0 / (rho * rho / g + (1.0 - rho) ** 2 / n)
        if scales is None:
            return float(n)
        s2 = float(np.sum(scales ** 2))
        s4 = float(np.sum(scales ** 4))
        return (s2 * s2 / s4) if s4 > 0 else float(n)

    @staticmethod
    def _group_summary(groups):
        if groups is None:
            return None, None
        groups = np.asarray(groups).flatten()
        _, counts = np.unique(groups, return_counts=True)
        return int(len(counts)), float(counts.max() / len(groups))

    @staticmethod
    def _effective_group_count(groups, n):
        """(sum n_g)^2 / sum n_g^2 -- how many groups the molecule-weighted
        average behaves like, which is far fewer than the group count when the
        sizes are uneven. Real Murcko scaffolds are very uneven."""
        if groups is None:
            return 1.0
        counts = np.bincount(np.asarray(groups).flatten().astype(np.int64))
        counts = counts[counts > 0].astype(float)
        return float(counts.sum() ** 2 / np.sum(counts ** 2))

    def inject(self, y: np.ndarray, dose: float, groups: Optional[np.ndarray] = None,
               reference: Optional[np.ndarray] = None,
               reference_groups: Optional[np.ndarray] = None, **params) -> np.ndarray:
        """Inject noise, returning the noisy labels only."""
        return self.inject_verbose(y, dose, groups=groups, reference=reference,
                                   reference_groups=reference_groups, **params).y_noisy

    # ------------------------------------------------------------------
    # THE PER-MOLECULE SCALE, WITHOUT DRAWING
    # ------------------------------------------------------------------
    def noise_scale(self, y: np.ndarray, dose: float,
                    reference: Optional[np.ndarray] = None,
                    groups: Optional[np.ndarray] = None,
                    reference_groups: Optional[np.ndarray] = None,
                    **params) -> np.ndarray:
        """The noise scale each molecule's region receives, without corrupting it.

        This is what scores held-out molecules against the pattern the TRAINING
        labels were exposed to. Pass BOTH `reference=y_train` (which fixes any
        label cut-point) AND `reference_groups=<the training group array>`
        (which fixes which groups were selected). Passing only the first leaves
        the group selection to be re-run over the held-out molecules, which
        picks a different set of groups -- the pattern would then describe an
        injection that never happened.

        It is the input to the "does the model learn where the data is
        unreliable" question.

        For the three shape-only conditions the scale is the same for every
        molecule, so that question is UNDEFINED there rather than answered with
        zero. The array is still returned, and `scale_is_degenerate` on an
        InjectionResult says so; callers must not report a correlation against
        a constant.
        """
        y = np.asarray(y, dtype=float).flatten()
        dose = float(dose)

        if self.strategy == 'censoring':
            ref = y if reference is None else np.asarray(reference, dtype=float).flatten()
            # The level is the censored fraction, as in inject_verbose.
            frac = float(params.pop('censored_fraction', dose))
            side = str(self._param('side', params, default='upper'))
            if frac == 0.0:
                return np.zeros(len(y))
            if side == 'upper':
                limit = float(np.quantile(ref, 1.0 - frac))
                return np.maximum(y - limit, 0.0)
            limit = float(np.quantile(ref, frac))
            return np.maximum(limit - y, 0.0)

        if self.strategy == 'grouped_shifted':
            return np.full(len(y), dose)

        scales, _ = self.scale_map(y, groups=groups,
                                   reference_groups=reference_groups, **params)
        if dose == 0.0:
            return np.zeros(len(y))
        g = self.unit_dose(scales, **params)
        return (dose / g) * scales * self._shape_unit_sd(**params)

    # ------------------------------------------------------------------
    def get_effective_noise(self, y_clean: np.ndarray, y_noisy: np.ndarray,
                            method: str = 'rms_normalized') -> float:
        """Measure the noise that was actually delivered.

        The default is the ROOT-MEAN-SQUARE, in units of the label's spread.
        The previous default was the mean absolute deviation, which is the
        first moment; matching it hands the heavy-tailed conditions up to 24%
        more actual noise than Gaussian at the same nominal setting, because
        mean|e|/rms is 0.797 for a Gaussian but 0.642 for Student-t at nu = 3.
        R-squared and RMSE are second-moment quantities, so the second moment
        is what has to be matched.
        """
        y_clean = np.asarray(y_clean, dtype=float).flatten()
        y_noisy = np.asarray(y_noisy, dtype=float).flatten()
        eps = y_noisy - y_clean
        rms = float(np.sqrt(np.mean(eps ** 2)))

        if method == 'rms':
            return rms
        if method == 'rms_normalized':
            sd = float(np.std(y_clean))
            return rms / sd if sd > 1e-10 else 0.0
        if method == 'range_normalized':
            rng = float(np.ptp(y_clean))
            return rms / rng if rng > 1e-10 else 0.0
        raise ValueError(f"Invalid method: {method}")


class NoiseInjectorClassification:
    """
    Inject label noise into classification targets using various strategies.
    
    Strategies:
        - uniform: Equal flip probability for all samples
        - class_imbalance: Flip rate varies by class frequency
        - binary_asymmetric: Asymmetric flip rates for binary classification
        - instance_noise: Random per-sample flip probability
        - class_dependent: Each class has its own flip probability
        - confusion_directed: Realistic confusion patterns with directed flips
        - grouped_flip: Whole groups mislabelled toward one class
    """

    def __init__(self, strategy: str = 'uniform', random_state: Optional[int] = None,
                 selection_state: Optional[int] = None):
        """
        Initialize NoiseInjectorClassification.

        Args:
            strategy: One of ['uniform', 'class_imbalance', 'binary_asymmetric',
                              'instance_noise', 'class_dependent',
                              'confusion_directed', 'grouped_flip']
            random_state: Random seed for reproducibility
            selection_state: Seed for WHICH groups are mislabelled, separate from
                the seed for the flips themselves. Used by `grouped_flip` only.
                A caller that varies `random_state` per flip rate must pin this
                to something that does NOT vary with the rate, or the
                mislabelled families change from one rate to the next -- the
                same requirement the regression injector documents at
                `selection_rng`. None falls back to `random_state`.
        """
        valid_strategies = list(CLASSIFICATION_STRATEGIES)
        if strategy not in valid_strategies:
            raise ValueError(f"Strategy must be one of {valid_strategies}")

        self.strategy = strategy
        self.random_state = random_state
        self.selection_state = selection_state
        self.rng = np.random.RandomState(random_state)

    def _selection_rng(self) -> np.random.RandomState:
        """The generator for WHICH groups are mislabelled. See `selection_rng`."""
        seed = self.selection_state
        if seed is None:
            seed = self.random_state
        return selection_rng(seed)

    def inject(self, y: np.ndarray, flip_probability: float,
               groups: Optional[np.ndarray] = None, **strategy_params) -> np.ndarray:
        """
        Inject label noise into classification targets.

        Args:
            y: Class labels (1D numpy array of integers)
            flip_probability: Base flip probability (0.0 to 1.0)
            groups: One integer group id per label. Required by `grouped_flip`
                and ignored by the other six.
            **strategy_params: Strategy-specific parameters

        Returns:
            Noisy class labels
        """
        y = np.asarray(y).flatten()

        if not np.issubdtype(y.dtype, np.integer):
            # Try to convert to integer
            y = y.astype(int)

        if self.strategy == 'grouped_flip':
            return self._grouped_flip(y, flip_probability, groups=groups,
                                      **strategy_params)
        if self.strategy == 'uniform':
            return self._uniform(y, flip_probability)
        elif self.strategy == 'class_imbalance':
            return self._class_imbalance(y, flip_probability, **strategy_params)
        elif self.strategy == 'binary_asymmetric':
            return self._binary_asymmetric(y, flip_probability, **strategy_params)
        elif self.strategy == 'instance_noise':
            return self._instance_noise(y, flip_probability, **strategy_params)
        elif self.strategy == 'class_dependent':
            return self._class_dependent(y, flip_probability, **strategy_params)
        elif self.strategy == 'confusion_directed':
            return self._confusion_directed(y, flip_probability, **strategy_params)
    
    def _uniform(self, y: np.ndarray, flip_probability: float) -> np.ndarray:
        """Uniform label flipping: each sample has equal probability to flip."""
        y_noisy = y.copy()
        n_classes = len(np.unique(y))
        
        flip_mask = self.rng.rand(len(y)) < flip_probability
        
        for idx in np.where(flip_mask)[0]:
            true_class = y[idx]
            wrong_classes = [c for c in range(n_classes) if c != true_class]
            y_noisy[idx] = self.rng.choice(wrong_classes)
        
        return y_noisy
    
    def _class_imbalance(self, y: np.ndarray, flip_probability: float,
                        mode: str = 'punish_rare',
                        rare_flip_mult: float = 2.0,
                        common_flip_mult: float = 0.5,
                        frequency_threshold: float = 0.5) -> np.ndarray:
        """Flip rate varies by class frequency."""
        y_noisy = y.copy()
        n_classes = len(np.unique(y))
        
        unique, counts = np.unique(y, return_counts=True)
        frequencies = counts / len(y)
        
        if 0 <= frequency_threshold <= 1 and frequency_threshold < np.min(frequencies):
            freq_threshold = np.quantile(frequencies, frequency_threshold)
        else:
            freq_threshold = frequency_threshold
        
        class_flip_probs = {}
        for cls, freq in zip(unique, frequencies):
            if mode == 'punish_rare':
                if freq < freq_threshold:
                    class_flip_probs[cls] = flip_probability * rare_flip_mult
                else:
                    class_flip_probs[cls] = flip_probability * common_flip_mult
            elif mode == 'punish_common':
                if freq >= freq_threshold:
                    class_flip_probs[cls] = flip_probability * common_flip_mult
                else:
                    class_flip_probs[cls] = flip_probability * rare_flip_mult
            else:
                raise ValueError(f"mode must be 'punish_rare' or 'punish_common', got {mode}")
        
        class_flip_probs = {k: min(1.0, max(0.0, v)) for k, v in class_flip_probs.items()}
        
        for cls in unique:
            cls_mask = (y == cls)
            flip_mask = self.rng.rand(np.sum(cls_mask)) < class_flip_probs[cls]
            
            cls_indices = np.where(cls_mask)[0]
            flip_indices = cls_indices[flip_mask]
            
            for idx in flip_indices:
                wrong_classes = [c for c in range(n_classes) if c != cls]
                y_noisy[idx] = self.rng.choice(wrong_classes)
        
        return y_noisy
    
    def _binary_asymmetric(self, y: np.ndarray, flip_probability: float,
                          flip_01_mult: float = 1.5,
                          flip_10_mult: float = 0.5) -> np.ndarray:
        """Asymmetric flip rates for binary classification."""
        unique_classes = np.unique(y)
        
        if len(unique_classes) != 2:
            raise ValueError(f"binary_asymmetric requires exactly 2 classes, got {len(unique_classes)}")
        
        y_noisy = y.copy()
        
        class_0 = unique_classes[0]
        class_1 = unique_classes[1]

        # Use integer indices: chained boolean indexing (y_noisy[mask][submask] = ...)
        # assigns into a copy and silently does nothing.
        idx_0 = np.where(y == class_0)[0]
        flip_prob_01 = min(1.0, max(0.0, flip_probability * flip_01_mult))
        flip_mask_01 = self.rng.rand(len(idx_0)) < flip_prob_01
        y_noisy[idx_0[flip_mask_01]] = class_1

        idx_1 = np.where(y == class_1)[0]
        flip_prob_10 = min(1.0, max(0.0, flip_probability * flip_10_mult))
        flip_mask_10 = self.rng.rand(len(idx_1)) < flip_prob_10
        y_noisy[idx_1[flip_mask_10]] = class_0

        return y_noisy
    
    def _instance_noise(self, y: np.ndarray, flip_probability: float,
                       noise_std: float = 0.3,
                       min_mult: float = 0.1,
                       max_mult: float = 3.0) -> np.ndarray:
        """Random per-sample flip probability."""
        y_noisy = y.copy()
        n_classes = len(np.unique(y))
        
        multipliers = self.rng.normal(1.0, noise_std, size=len(y))
        multipliers = np.clip(multipliers, min_mult, max_mult)
        
        sample_flip_probs = flip_probability * multipliers
        sample_flip_probs = np.clip(sample_flip_probs, 0.0, 1.0)
        
        flip_mask = self.rng.rand(len(y)) < sample_flip_probs
        
        for idx in np.where(flip_mask)[0]:
            true_class = y[idx]
            wrong_classes = [c for c in range(n_classes) if c != true_class]
            y_noisy[idx] = self.rng.choice(wrong_classes)
        
        return y_noisy
    
    def _class_dependent(self, y: np.ndarray, flip_probability: float,
                        class_flip_rates: Optional[Union[Dict[int, float], np.ndarray]] = None,
                        auto_mode: str = 'inverse_frequency') -> np.ndarray:
        """Each class has its own flip probability."""
        y_noisy = y.copy()
        unique_classes = np.unique(y)
        n_classes = len(unique_classes)
        
        if class_flip_rates is None:
            unique, counts = np.unique(y, return_counts=True)
            frequencies = counts / len(y)
            
            if auto_mode == 'inverse_frequency':
                rates = {cls: flip_probability * (freq / np.max(frequencies)) * 2.0 
                        for cls, freq in zip(unique, frequencies)}
            elif auto_mode == 'proportional_frequency':
                inv_freq = 1.0 - frequencies
                rates = {cls: flip_probability * (inv / np.max(inv_freq)) * 2.0 
                        for cls, inv in zip(unique, inv_freq)}
            elif auto_mode == 'uniform':
                rates = {cls: flip_probability for cls in unique}
            else:
                raise ValueError(f"Invalid auto_mode: {auto_mode}")
            
            class_flip_rates = rates
        
        if isinstance(class_flip_rates, np.ndarray):
            class_flip_rates = {i: class_flip_rates[i] for i in range(len(class_flip_rates))}
        
        for cls in unique_classes:
            if cls not in class_flip_rates:
                class_flip_rates[cls] = flip_probability
        
        class_flip_rates = {k: min(1.0, max(0.0, v)) for k, v in class_flip_rates.items()}
        
        for cls in unique_classes:
            cls_mask = (y == cls)
            flip_prob = class_flip_rates[cls]
            flip_mask = self.rng.rand(np.sum(cls_mask)) < flip_prob
            
            cls_indices = np.where(cls_mask)[0]
            flip_indices = cls_indices[flip_mask]
            
            for idx in flip_indices:
                wrong_classes = [c for c in range(n_classes) if c != cls]
                y_noisy[idx] = self.rng.choice(wrong_classes)
        
        return y_noisy
    
    def _confusion_directed(self, y: np.ndarray, flip_probability: float,
                          confusion_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """Realistic confusion patterns with directed flips."""
        y_noisy = y.copy()
        unique_classes = np.unique(y)
        n_classes = len(unique_classes)
        
        if confusion_matrix is None:
            confusion_matrix = np.ones((n_classes, n_classes)) * (flip_probability / (n_classes - 1))
            np.fill_diagonal(confusion_matrix, 1.0 - flip_probability)
        
        if confusion_matrix.shape != (n_classes, n_classes):
            raise ValueError(f"confusion_matrix must be {n_classes}×{n_classes}, got {confusion_matrix.shape}")
        
        row_sums = confusion_matrix.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-6):
            raise ValueError(f"confusion_matrix rows must sum to 1.0, got {row_sums}")
        
        for cls_idx, cls in enumerate(unique_classes):
            cls_mask = (y == cls)
            cls_indices = np.where(cls_mask)[0]
            
            new_labels = self.rng.choice(
                unique_classes, 
                size=len(cls_indices),
                p=confusion_matrix[cls_idx]
            )
            
            y_noisy[cls_mask] = new_labels

        return y_noisy

    # ------------------------------------------------------------------
    # GROUPED FLIP
    # ------------------------------------------------------------------
    # ADDED 2026-12-16, at the author's request: "grouped flip probably should
    # be built". It is the classification parallel of the regression condition
    # `grouped_shifted`, where each scaffold family's labels are pushed in one
    # direction and the six flip models above had no counterpart to it. What it
    # models, in her words the same day: "one source or scaffold family
    # mislabels in one direction".
    #
    # Two things are borrowed, one from each regression grouped condition:
    # WHICH families are hit comes from `grouped_wider` -- whole families chosen
    # until they cover a target share of the molecules, by the molecule-count
    # rule in `select_affected_group_ids`, not a share of families. The
    # ONE-DIRECTION part comes from `grouped_shifted`, where a family's offset is
    # a single draw and so pushes every label in that family the same way; here
    # one class per family plays the part of the offset's sign.
    #
    # It is built, available and unrun: the author has not said it runs, and it
    # is in no experiment's condition list and in no ledger plan.
    #
    # WHAT MAY DIFFER BETWEEN FOLDS, AND WHAT MAY NOT (fixed 2026-12-16, after a
    # crash check measured it). The rule
    # `tests/test_noise_is_a_property_of_the_molecule.py` gates, as amended on
    # 2026-09-27: the random DRAW is one per molecule and depends on no label, so
    # a molecule carries the same draw in every fold it trains in; the CONSTANTS
    # that act on that draw come from the fold's own training labels. Here the
    # per-molecule draw is one uniform over the whole label column, indexed by
    # the molecule's position, exactly as `_uniform` and the other five flip
    # models draw theirs; the family's target class is drawn from the family id
    # itself. The flip probability, and which families are chosen, are the
    # per-fold constants -- the families come from the training molecules, as
    # grouped-wider's do, and choosing them over the whole column instead would
    # let held-out molecules decide which training molecules are mislabelled.
    #
    # Two earlier shapes were measured and replaced on the same 395-molecule,
    # five-fold fixture, counting molecule-fold pairs whose label moved in one of
    # a molecule's training folds and not in another, out of 1,580:
    #   - one `rand(len(wrong))` per chosen family, in sorted family order: a
    #     molecule's position in the random stream depended on how many flippable
    #     labels the earlier chosen families held, and on the labels themselves.
    #     Family 34 was chosen in fold 0 and fold 3 with the same target class and
    #     the same flip probability, and its 13 molecules agreed in 11.
    #   - the target class drawn from the selection stream in the order the chosen
    #     families came out of it: a family's class then depended on which other
    #     families were chosen, so it changed between folds.
    #
    # The shape below is NOT zero on that count, and the two per-fold constants
    # are why. Measured 2026-12-16 on the same 395-molecule, five-fold fixture,
    # molecule-fold pairs out of 1,580 whose label moved in one training fold and
    # not in another: 24 with both constants taken from each fold, 19 with the
    # flip probability of fold 0 used in every fold and the families still per
    # fold, 7 with the families of fold 0 and the flip probability still per
    # fold, 0 with both taken from fold 0. `grouped_wider` carries the same
    # per-fold family choice -- on the 600-molecule fixture of
    # tests/test_noise_is_a_property_of_the_molecule.py, family 22 is widened in
    # fold 0 and fold 1 and not in folds 2, 3 and 4 -- and that gate passes it
    # because it divides the per-molecule noise scale out and measures the draw.
    # A flip has no scale to divide out: the delivered flip is the draw and the
    # two constants together. Whether the families are instead chosen once over
    # the whole label column, which on that fixture gives 0 of 1,580 and hands
    # the choice to held-out molecules, is the author's to decide and is not
    # decided here.

    def _grouped_flip_targets(self, y: np.ndarray,
                              groups: Optional[np.ndarray] = None,
                              reference_groups: Optional[np.ndarray] = None,
                              group_fraction: float = 0.2,
                              toward: Optional[int] = None):
        """[(target class, positions in `y` that can flip to it)], one per group.

        `reference_groups` is the assignment the SELECTION is made on, defaulting
        to `groups`, exactly as `NoiseInjectorRegression.scale_map` takes it: the
        flip rate is calibrated on the training labels and then applied to the
        whole label column, so both calls must choose the same families. Pass the
        training rows' groups as `reference_groups` in both.
        """
        groups = require_groups(groups, len(y))
        ref_g = (groups if reference_groups is None
                 else np.asarray(reference_groups).flatten())
        f = float(group_fraction)
        if not 0.0 < f <= 1.0:
            raise ValueError(f"group_fraction must lie in (0, 1], got {f}")
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError(
                f"grouped_flip pushes labels toward one of the classes present and "
                f"needs at least two of them; got {len(classes)}")

        sel = self._selection_rng()
        # One number off the selection stream BEFORE any family is chosen, so it
        # is a property of the seed alone and not of how many families this call
        # saw. It seeds the per-family class draws below.
        class_base = int(sel.randint(0, 2 ** 31 - 1))
        chosen = sorted(select_affected_group_ids(ref_g, f, sel))

        out = []
        for gid in chosen:
            target = (self._family_target_class(gid, classes, class_base)
                      if toward is None
                      else np.asarray(toward).astype(classes.dtype).item())
            idx = np.where(groups == gid)[0]
            out.append((target, idx[y[idx] != target]))
        return out

    @staticmethod
    def _family_target_class(gid, classes: np.ndarray, class_base: int):
        """The class family `gid` is mislabelled toward.

        Drawn from a generator seeded by the family id itself, so the class is a
        property of the family. Drawing it from the selection stream in the order
        the chosen families came out of that stream made a family's class depend
        on which OTHER families were chosen: the calibration call sees the
        training rows and the injection call sees the whole column, and five
        folds choose five different sets of families, so the same family was
        pushed toward a different class from one fold to the next.
        """
        r = np.random.RandomState([int(class_base) & 0xFFFFFFFF,
                                   int(gid) & 0xFFFFFFFF])
        return classes[r.randint(len(classes))]

    def _grouped_flip(self, y: np.ndarray, flip_probability: float,
                      groups: Optional[np.ndarray] = None,
                      reference_groups: Optional[np.ndarray] = None,
                      group_fraction: float = 0.2,
                      toward: Optional[int] = None) -> np.ndarray:
        """Whole groups mislabelled toward one class, the rest left alone.

        Groups are chosen until they cover `group_fraction` of the labels. Inside
        a chosen group every label that is not already the group's target class
        flips to it with probability `flip_probability`; outside the chosen
        groups nothing flips. `toward` fixes the target class for every group
        instead of drawing one per group.

        The flip is one-directional WITHIN a group, which is the mechanism being
        tested. Across groups the direction varies, because each group draws its
        own target class -- the same shape as `grouped_shifted`, whose offsets
        are drawn per group and are not centred.
        """
        groups = require_groups(groups, len(y))
        plan = self._grouped_flip_targets(
            y, groups=groups, reference_groups=reference_groups,
            group_fraction=group_fraction, toward=toward)
        p = min(1.0, max(0.0, float(flip_probability)))

        y_noisy = y.copy()
        can_flip = 0
        # ONE uniform per molecule, over the whole label column, indexed by the
        # molecule's position -- the draw `_uniform` and the other five flip
        # models make. Drawn before the loop and for every molecule, including
        # the ones no chosen family holds, so a molecule's draw does not depend
        # on which families were chosen, on how many flippable labels the earlier
        # chosen families held, or on any label.
        u = self.rng.rand(len(y))
        for target, wrong in plan:
            can_flip += len(wrong)
            if len(wrong) == 0:
                continue
            # Integer indices, as in _binary_asymmetric: chained boolean
            # indexing assigns into a copy and silently does nothing.
            y_noisy[wrong[u[wrong] < p]] = target
        if can_flip == 0:
            raise ValueError(
                "grouped_flip chose no label it could flip: every label in the "
                "chosen groups already carries that group's target class, so this "
                "would return the labels unchanged under a grouped name. Check "
                "that `groups` and `reference_groups` describe the same molecules.")
        return y_noisy

    def reachable_flip_rate(self, y: np.ndarray,
                            groups: Optional[np.ndarray] = None,
                            **strategy_params) -> float:
        """The largest share of `y` this condition can flip, at probability 1.

        1.0 for the six flip models: any label can flip. `grouped_flip` leaves
        every label outside the chosen groups alone, and every label already
        carrying its group's target class alone, so its ceiling is the share of
        labels that sit in a chosen group and differ from that group's target.
        At group_fraction 0.2 on a balanced binary set that is about 0.10, and a
        target flip rate above the ceiling cannot be delivered -- the flip-rate
        search in `calibration.py` would run to p = 1.0 and return quietly.
        """
        y = np.asarray(y).flatten()
        if not np.issubdtype(y.dtype, np.integer):
            y = y.astype(int)
        if self.strategy != 'grouped_flip':
            return 1.0
        plan = self._grouped_flip_targets(y, groups=groups, **strategy_params)
        return float(sum(len(wrong) for _, wrong in plan)) / len(y)

    def get_effective_flip_rate(self, y_clean: np.ndarray, y_noisy: np.ndarray) -> float:
        """Calculate effective flip rate (fraction of labels that changed)."""
        y_clean = np.asarray(y_clean).flatten()
        y_noisy = np.asarray(y_noisy).flatten()
        
        return np.mean(y_clean != y_noisy)
    
    def get_per_class_flip_rates(self, y_clean: np.ndarray, y_noisy: np.ndarray) -> Dict[int, float]:
        """Calculate flip rate for each class separately."""
        y_clean = np.asarray(y_clean).flatten()
        y_noisy = np.asarray(y_noisy).flatten()
        
        per_class_rates = {}
        for cls in np.unique(y_clean):
            cls_mask = (y_clean == cls)
            cls_flip_rate = np.mean(y_clean[cls_mask] != y_noisy[cls_mask])
            per_class_rates[cls] = cls_flip_rate
        
        return per_class_rates
