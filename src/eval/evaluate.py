"""Locked evaluation pipeline (Algorithm 1, Steps 6-9 of the paper).

Usage:
    python src/eval/evaluate.py --checkpoint outputs/aptos_v1/best.pt --manifest data/manifest.csv --out outputs/aptos_v1/eval
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.manifest import read_manifest  # noqa: E402
from src.eval.calibrate import (  # noqa: E402
    expected_calibration_error,
    fit_temperature,
    select_referable_threshold,
    softmax_numpy,
)
from src.eval.efficiency import benchmark_model  # noqa: E402
from src.eval.explain import MultiScaleGradCAM, attention_rollout  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    bootstrap_ci,
    compute_binary_metrics,
    compute_multiclass_metrics,
    referable_probs,
    referable_targets,
)
from src.train.dataset import DRDataset  # noqa: E402
from src.train.train import build_model  # noqa: E402
from src.utils.config import load_yaml  # noqa: E402


def collect_logits(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a loader and return (logits, labels)."""
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            all_logits.append(logits.cpu().numpy())
            all_labels.append(y.numpy())
    if not all_logits:
        return np.zeros((0, 5), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def _patient_groups(df_split) -> np.ndarray | None:
    if "patient_id" in df_split.columns and df_split["patient_id"].notna().all() and len(df_split) > 0:
        return df_split["patient_id"].to_numpy()
    return None


def run_locked_evaluation(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    out_dir: str | Path,
    config_path: str | Path | None = None,
    split: str = "test",
    batch_size: int = 16,
    num_workers: int = 0,
    n_explain_samples: int = 4,
    bench_cpu: bool = True,
) -> dict:
    """Fit calibration & thresholds on `val` only, then evaluate once on `split`."""
    ckpt_path = Path(checkpoint_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = load_yaml(config_path) if config_path else ckpt.get("cfg", {})

    image_size = int(cfg.get("image_size", 384))
    tile = int(cfg.get("clahe_tile", 8))
    clip = float(cfg.get("clahe_clip", 2.0))
    gamma = float(cfg.get("gamma", 1.2))
    ev_cfg = cfg.get("eval", {})
    n_reps = int(ev_cfg.get("bootstrap_reps", 1000))
    ci_level = float(ev_cfg.get("ci_level", 0.95))
    seed = int(cfg.get("train", {}).get("seed", 42))

    # Build model with pretrained=False before loading saved weights
    cfg_no_pre = dict(cfg)
    cfg_no_pre["model"] = {**cfg.get("model", {}), "pretrained": False}
    model = build_model(cfg_no_pre)
    model.load_state_dict(ckpt["model"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    df = read_manifest(manifest_path)
    if "split" not in df.columns:
        raise ValueError("manifest has no `split` column — run src/train/splits.py first")

    val_ds = DRDataset(df, split="val", train=False, image_size=image_size,
                       clahe_tile=tile, clahe_clip=clip, gamma=gamma)
    test_ds = DRDataset(df, split=split, train=False, image_size=image_size,
                        clahe_tile=tile, clahe_clip=clip, gamma=gamma)

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # 1. Validation-only calibration & operating threshold
    val_logits, val_y = collect_logits(model, val_loader, device)
    temperature = fit_temperature(val_logits, val_y)
    val_probs = softmax_numpy(val_logits, temperature=temperature)
    val_ref_y = referable_targets(val_y)
    val_ref_p = referable_probs(val_probs)
    tau_dr = select_referable_threshold(val_ref_y, val_ref_p, criterion="youden")

    # 2. Locked test evaluation
    test_logits, test_y = collect_logits(model, test_loader, device)
    test_probs_raw = softmax_numpy(test_logits, temperature=1.0)
    test_probs_cal = softmax_numpy(test_logits, temperature=temperature)
    test_pred_5 = test_probs_cal.argmax(axis=1)

    test_ref_y = referable_targets(test_y)
    test_ref_p_raw = referable_probs(test_probs_raw)
    test_ref_p_cal = referable_probs(test_probs_cal)

    multiclass = compute_multiclass_metrics(test_y, test_pred_5, num_classes=5)
    referable = compute_binary_metrics(test_ref_y, test_ref_p_cal, threshold=tau_dr)
    ece_before = expected_calibration_error(test_ref_y, test_ref_p_raw)
    ece_after = expected_calibration_error(test_ref_y, test_ref_p_cal)

    groups = _patient_groups(test_ds.df)
    cis = {
        "qwk": bootstrap_ci(
            lambda idx: compute_multiclass_metrics(test_y[idx], test_pred_5[idx])["qwk"],
            len(test_y), groups=groups, n_reps=n_reps, ci_level=ci_level, seed=seed,
        ),
        "auroc": bootstrap_ci(
            lambda idx: compute_binary_metrics(test_ref_y[idx], test_ref_p_cal[idx], threshold=tau_dr)["auroc"],
            len(test_y), groups=groups, n_reps=n_reps, ci_level=ci_level, seed=seed,
        ),
        "sensitivity": bootstrap_ci(
            lambda idx: compute_binary_metrics(test_ref_y[idx], test_ref_p_cal[idx], threshold=tau_dr)["sensitivity"],
            len(test_y), groups=groups, n_reps=n_reps, ci_level=ci_level, seed=seed,
        ),
        "specificity": bootstrap_ci(
            lambda idx: compute_binary_metrics(test_ref_y[idx], test_ref_p_cal[idx], threshold=tau_dr)["specificity"],
            len(test_y), groups=groups, n_reps=n_reps, ci_level=ci_level, seed=seed,
        ),
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 3. Sample Multi-Scale Grad-CAM & Attention Rollout maps
    explain_files = []
    if n_explain_samples > 0 and len(test_ds) > 0:
        cam = MultiScaleGradCAM(model)
        k = min(n_explain_samples, len(test_ds))
        ex_dir = out / "explain"
        ex_dir.mkdir(parents=True, exist_ok=True)
        for i in range(k):
            xi, yi = test_ds[i]
            xb = xi.unsqueeze(0).to(device)
            gcam = cam(xb)[0]
            roll = attention_rollout(model, xb)[0]
            npz_path = ex_dir / f"sample_{i}_grade{int(yi)}.npz"
            np.savez_compressed(npz_path, gradcam=gcam, rollout=roll, grade=int(yi))
            explain_files.append(str(npz_path.relative_to(out)))

    # 4. Efficiency benchmark (CPU batch-1 latency + param budget)
    eff = benchmark_model(
        model,
        image_size=image_size,
        checkpoint_path=ckpt_path,
        device="cpu" if bench_cpu else device,
    )

    results = {
        "checkpoint": str(ckpt_path),
        "split": split,
        "calibration": {
            "temperature": temperature,
            "tau_dr": tau_dr,
            "ece_before": ece_before,
            "ece_after": ece_after,
        },
        "multiclass": multiclass,
        "referable_dr": referable,
        "bootstrap_ci": cis,
        "efficiency": eff,
        "explain_samples": explain_files,
    }
    with (out / "eval_results.json").open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--explain-samples", type=int, default=4)
    ap.add_argument("--no-cpu-bench", action="store_true")
    args = ap.parse_args()

    res = run_locked_evaluation(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        out_dir=args.out,
        config_path=args.config,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        n_explain_samples=args.explain_samples,
        bench_cpu=not args.no_cpu_bench,
    )
    print(
        f"eval({res['split']}): QWK={res['multiclass']['qwk']:.4f} "
        f"AUROC={res['referable_dr']['auroc']:.4f} "
        f"Sens={res['referable_dr']['sensitivity']:.4f} "
        f"Spec={res['referable_dr']['specificity']:.4f} "
        f"T={res['calibration']['temperature']:.3f} "
        f"tau_DR={res['calibration']['tau_dr']:.3f}"
    )


if __name__ == "__main__":
    main()
