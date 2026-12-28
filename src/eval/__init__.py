from .calibrate import (
    expected_calibration_error,
    fit_temperature,
    select_referable_threshold,
    softmax_numpy,
)
from .metrics import (
    bootstrap_ci,
    compute_binary_metrics,
    compute_multiclass_metrics,
    paired_bootstrap_diff,
    referable_probs,
    referable_targets,
)

try:
    from .efficiency import benchmark_model
    from .explain import (
        MultiScaleGradCAM,
        attention_rollout,
        deletion_faithfulness,
        mask_iou_dice,
        pointing_game_hit,
        saliency_energy_in_mask,
    )
except ImportError:  # pragma: no cover - allows pure-numpy eval utils without torch
    pass

__all__ = [
    "MultiScaleGradCAM",
    "attention_rollout",
    "benchmark_model",
    "bootstrap_ci",
    "compute_binary_metrics",
    "compute_multiclass_metrics",
    "deletion_faithfulness",
    "expected_calibration_error",
    "fit_temperature",
    "mask_iou_dice",
    "paired_bootstrap_diff",
    "pointing_game_hit",
    "referable_probs",
    "referable_targets",
    "saliency_energy_in_mask",
    "select_referable_threshold",
    "softmax_numpy",
]
