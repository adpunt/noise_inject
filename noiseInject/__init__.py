"""
NoiseInject - A framework for testing ML model robustness to label noise
Supports both regression (continuous noise) and classification (label flips)
"""

from .core import (
    NoiseInjectorRegression,
    NoiseInjectorClassification,
    InjectionResult,
    dose_tolerance,
    DoseError,
    DoseWarning,
    CONDITIONS,
    REGRESSION_STRATEGIES,
    REGRESSION_DISTRIBUTIONS,
    CLASSIFICATION_STRATEGIES,
    GROUPED_CLASSIFICATION_STRATEGIES,
)

from .relative import (
    # Conditions sized in a caller-supplied unit (e.g. a model's residual SD)
    RelativeNoiseInjector,
    RelativeInjectionResult,
    RELATIVE_CONDITIONS,
    RELATIVE_SPARSE_SHARES,
)

from .calibration import (
    # Classification calibration. Regression needs none: every condition
    # solves for its own scale in closed form -- see NOISE_DESIGN.md section 1
    # (in the qsar_qm_models repository).
    calibrate_flip_probability,
    calibrate_multiple_flip_probabilities
)

from .metrics import (
    # Regression metrics
    calculate_noise_metrics,
    # Classification metrics
    calculate_classification_metrics,
    calculate_confusion_matrix_metrics,
    get_most_robust_classes,
    get_least_robust_classes
)

from .uncertainty import calculate_uncertainty_metrics

__version__ = '1.1.0'

__all__ = [
    # Core classes
    'NoiseInjectorRegression',
    'NoiseInjectorClassification',
    'InjectionResult',
    'dose_tolerance',
    'DoseError',
    'DoseWarning',
    # The condition registry
    'CONDITIONS',
    'REGRESSION_STRATEGIES',
    'CLASSIFICATION_STRATEGIES',
    'GROUPED_CLASSIFICATION_STRATEGIES',
    'REGRESSION_DISTRIBUTIONS',
    # Conditions sized in a caller-supplied unit
    'RelativeNoiseInjector',
    'RelativeInjectionResult',
    'RELATIVE_CONDITIONS',
    'RELATIVE_SPARSE_SHARES',
    # Classification calibration
    'calibrate_flip_probability',
    'calibrate_multiple_flip_probabilities',
    # Regression metrics
    'calculate_noise_metrics',
    # Classification metrics
    'calculate_classification_metrics',
    'calculate_confusion_matrix_metrics',
    'get_most_robust_classes',
    'get_least_robust_classes',
    # Uncertainty metrics
    'calculate_uncertainty_metrics',
]