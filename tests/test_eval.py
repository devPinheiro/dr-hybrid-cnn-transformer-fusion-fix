"""Tests for src/eval/: calibration, metrics, bootstrap CIs, explainability, efficiency."""
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import requires_timm, requires_torch


def test_temperature_scaling_and_ece():
    from src.eval.calibrate import (
        expected_calibration_error,
        fit_temperature,
        select_referable_threshold,
        softmax_numpy,
    )

    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3.0, size=(120, 5))
    labels = logits.argmax(axis=1)
    # Flip 25% of labels so overconfident logits (x5) are penalized and T > 1
    flip = rng.random(len(labels)) < 0.25
    labels[flip] = (labels[flip] + 1) % 5
    t = fit_temperature(logits * 5.0, labels)
    assert t > 1.0

    probs = softmax_numpy(logits * 5.0, temperature=t)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    y_bin = (labels >= 2).astype(np.int64)
    p_bin = probs[:, 2:].sum(axis=1)
    thr = select_referable_threshold(y_bin, p_bin, criterion="youden")
    assert 0.0 <= thr <= 1.0
    ece = expected_calibration_error(y_bin, p_bin)
    assert 0.0 <= ece <= 1.0


def test_patient_bootstrap_ci_and_paired_diff():
    from src.eval.metrics import bootstrap_ci, paired_bootstrap_diff

    y = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1, 0])
    groups = np.array(["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4", "p5", "p5"])
    ci = bootstrap_ci(lambda idx: float(y[idx].mean()), len(y), groups=groups, n_reps=100, seed=7)
    assert ci["low"] <= ci["point"] <= ci["high"]
    assert ci["n_valid"] == 100

    diff = paired_bootstrap_diff(
        lambda idx: float(y[idx].mean()),
        lambda idx: float(y[idx].mean() * 0.5),
        len(y),
        groups=groups,
        n_reps=100,
        seed=7,
    )
    assert diff["diff"] > 0
    assert diff["low"] <= diff["diff"] <= diff["high"]


def test_localization_metrics_pure_numpy():
    from src.eval.explain import mask_iou_dice, pointing_game_hit, saliency_energy_in_mask

    heatmap = np.zeros((8, 8), dtype=np.float32)
    heatmap[2:4, 2:4] = 1.0
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:4, 2:4] = 1

    assert pointing_game_hit(heatmap, mask) is True
    assert saliency_energy_in_mask(heatmap, mask) == pytest.approx(1.0)
    scores = mask_iou_dice(heatmap, mask, threshold=0.5)
    assert scores["iou"] == pytest.approx(1.0)
    assert scores["dice"] == pytest.approx(1.0)


@requires_torch
@requires_timm
def test_multiscale_gradcam_rollout_and_efficiency():
    import torch
    from src.eval.efficiency import benchmark_model
    from src.eval.explain import MultiScaleGradCAM, attention_rollout, deletion_faithfulness
    from src.models.hybrid import DRHybridNet

    m = DRHybridNet(pretrained=False, transformer_depth=2)
    x = torch.randn(1, 3, 384, 384)

    gcam = MultiScaleGradCAM(m)(x)
    assert gcam.shape == (1, 384, 384)
    assert 0.0 <= gcam.min() and gcam.max() <= 1.0

    roll = attention_rollout(m, x)
    assert roll.shape == (1, 384, 384)
    assert 0.0 <= roll.min() and roll.max() <= 1.0

    def pred_fn(inp):
        with torch.no_grad():
            return torch.softmax(m(inp), dim=-1)[:, 2:].sum(dim=-1).cpu().numpy()

    faith = deletion_faithfulness(pred_fn, x, gcam[0], steps=4)
    assert len(faith["probs"]) == 5
    assert 0.0 <= faith["auc"] <= 1.0

    eff = benchmark_model(m, image_size=384, warmup=1, reps=2, device="cpu")
    assert eff["under_10m_budget"] is True
    assert eff["latency_ms_mean"] > 0


def test_eval_script_imports_src_in_script_mode():
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; "
            "sys.argv=['x','--help']; "
            f"runpy.run_path(r'{root / 'src/eval/evaluate.py'}', run_name='__main__')",
        ],
        capture_output=True,
        text=True,
        cwd=str(root),
    )
    assert proc.returncode == 0, proc.stderr[-500:]


@requires_torch
@requires_timm
def test_rollout_treats_fusion_residual_as_cnn_features():
    """The fusion adds the CNN query back, so Transformer attention may reach the
    map only through the cross-attention weights, not through the residual."""
    import torch
    from src.eval.explain import attention_rollout
    from src.models.hybrid import DRHybridNet

    m = DRHybridNet(pretrained=False, transformer_depth=1)

    # every token attends to the first token of its window / of the whole grid
    def first_token_only(mod, _args, _out):
        mod.last_attn = torch.zeros_like(mod.last_attn)
        mod.last_attn[..., 0] = 1.0

    m.transformer.blocks[0].attn.register_forward_hook(first_token_only)
    m.fusion.register_forward_hook(first_token_only)

    roll = attention_rollout(m, torch.randn(1, 3, 384, 384))[0]
    assert roll[:32, :32].max() == pytest.approx(1.0)
    # the other windows' first tokens never reach the fusion
    assert roll[192:, 192:].max() == pytest.approx(0.0, abs=1e-5)
