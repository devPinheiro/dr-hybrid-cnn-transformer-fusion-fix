"""Model efficiency & edge latency benchmarking (Section 3.4.2 of the paper)."""
from __future__ import annotations

import platform
import time
from pathlib import Path

import numpy as np
import torch


def benchmark_model(
    model: torch.nn.Module,
    image_size: int = 384,
    checkpoint_path: str | Path | None = None,
    warmup: int = 5,
    reps: int = 25,
    device: str | torch.device = "cpu",
) -> dict:
    """Measure parameter budget, checkpoint size, and batch-1 inference latency."""
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    model_on_dev = model.to(dev)

    total_params = int(sum(p.numel() for p in model_on_dev.parameters()))
    trainable_params = int(sum(p.numel() for p in model_on_dev.parameters() if p.requires_grad))

    ckpt_mb = None
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt_mb = round(Path(checkpoint_path).stat().st_size / (1024 * 1024), 3)

    x = torch.randn(1, 3, image_size, image_size, device=dev)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model_on_dev(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()

        times_ms = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = model_on_dev(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    if was_training:
        model.train()

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "device": str(dev),
        "platform": platform.platform(),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "params_millions": round(total_params / 1e6, 3),
        "under_10m_budget": total_params < 10_000_000,
        "checkpoint_mb": ckpt_mb,
        "latency_ms_mean": round(float(arr.mean()), 2),
        "latency_ms_std": round(float(arr.std()), 2),
        "latency_ms_p95": round(float(np.percentile(arr, 95)), 2),
        "under_100ms_target": float(arr.mean()) < 100.0,
        "warmup": warmup,
        "reps": reps,
    }
