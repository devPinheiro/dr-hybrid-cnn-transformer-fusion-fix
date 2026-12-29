"""Explainability & faithfulness evaluation (Section 3.2.2 & 3.4.3 of the paper).

Provides:
  - MultiScaleGradCAM: combines gradients at the CNN stem and CrossAttentionFusion
    layer (weights w1=0.4, w2=0.6) upsampled to input resolution.
  - attention_rollout: propagates Swin W-MSA / SW-MSA + CrossAttentionFusion
    attention weights into a spatial rollout map M_rollout.
  - Localization & faithfulness metrics: pointing/lesion-hit, saliency energy in
    mask, thresholded IoU/Dice, and deletion faithfulness curve AUC.
"""
from __future__ import annotations

import contextlib
import math
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F


def _normalize_map(m: torch.Tensor) -> torch.Tensor:
    """Min-max normalize a (B, H, W) tensor per sample into [0, 1]."""
    B = m.shape[0]
    flat = m.view(B, -1)
    mn = flat.min(dim=1, keepdim=True).values.view(B, 1, 1)
    mx = flat.max(dim=1, keepdim=True).values.view(B, 1, 1)
    return (m - mn) / (mx - mn + 1e-8)


class MultiScaleGradCAM:
    """Multi-scale Grad-CAM over DRHybridNet's stem and fusion layers."""

    def __init__(self, model: torch.nn.Module, w1: float = 0.4, w2: float = 0.6):
        self.model = model
        self.w1 = float(w1)
        self.w2 = float(w2)

    @staticmethod
    def _grad_cam_from_pair(act: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        # act, grad: (B, C, h, w)
        alpha = grad.mean(dim=(2, 3), keepdim=True)
        cam = (alpha * act).sum(dim=1)
        return F.relu(cam)

    def __call__(
        self,
        x: torch.Tensor,
        target_class: int | torch.Tensor | None = None,
    ) -> np.ndarray:
        """Return (B, H, W) float32 Multi-Scale Grad-CAM heatmaps in [0, 1]."""
        was_training = self.model.training
        self.model.eval()

        acts: dict[str, torch.Tensor] = {}
        grads: dict[str, torch.Tensor] = {}

        def _hook_stem(_mod, _inp, out):
            feat = out[-1] if isinstance(out, (list, tuple)) else out
            acts["stem"] = feat
            feat.register_hook(lambda g: grads.__setitem__("stem", g))

        def _hook_fusion(_mod, _inp, out):
            # out is (B, K, C) where K = h * w
            acts["fusion"] = out
            out.register_hook(lambda g: grads.__setitem__("fusion", g))

        h_stem = self.model.backbone.register_forward_hook(_hook_stem)
        h_fusion = self.model.fusion.register_forward_hook(_hook_fusion)

        try:
            x_req = x.detach().requires_grad_(True)
            logits = self.model(x_req)
            if target_class is None:
                cls = logits.argmax(dim=1)
            elif isinstance(target_class, int):
                cls = torch.full((logits.shape[0],), target_class, device=logits.device, dtype=torch.long)
            else:
                cls = target_class.to(logits.device)

            score = logits.gather(1, cls.unsqueeze(1)).sum()
            self.model.zero_grad(set_to_none=True)
            score.backward()

            stem_cam = self._grad_cam_from_pair(acts["stem"], grads["stem"])
            B, K, C = acts["fusion"].shape
            side = int(math.isqrt(K))
            if side * side != K:
                raise ValueError(f"Fusion token count {K} is not a square grid")
            fus_act = acts["fusion"].transpose(1, 2).reshape(B, C, side, side)
            fus_grad = grads["fusion"].transpose(1, 2).reshape(B, C, side, side)
            fus_cam = self._grad_cam_from_pair(fus_act, fus_grad)

            H, W = x.shape[-2], x.shape[-1]
            stem_up = F.interpolate(stem_cam.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False).squeeze(1)
            fus_up = F.interpolate(fus_cam.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False).squeeze(1)

            combined = self.w1 * _normalize_map(stem_up) + self.w2 * _normalize_map(fus_up)
            out = _normalize_map(combined)
            return out.detach().cpu().numpy().astype(np.float32)
        finally:
            h_stem.remove()
            h_fusion.remove()
            if was_training:
                self.model.train()


@contextlib.contextmanager
def _capture_attention(model: torch.nn.Module):
    toggled = []
    for mod in model.modules():
        if hasattr(mod, "capture_attn"):
            toggled.append((mod, mod.capture_attn))
            mod.capture_attn = True
    try:
        yield
    finally:
        for mod, prev in toggled:
            mod.capture_attn = prev
            if hasattr(mod, "last_attn"):
                mod.last_attn = None


def _window_attn_to_grid_matrix(
    win_attn: torch.Tensor,
    orig_n: int,
    ws: int,
    shift: int,
) -> torch.Tensor:
    """Map windowed attention (B, nW, [H,] ws*ws, ws*ws) to (B, K_orig, K_orig)."""
    # Average across heads if win_attn has heads dim: (B, nW, H, N, N) -> (B, nW, N, N)
    if win_attn.ndim == 5:
        win_attn = win_attn.mean(dim=2)

    B, nW, N, _ = win_attn.shape
    pad = (ws - orig_n % ws) % ws
    n = orig_n + pad
    nw_side = n // ws

    device = win_attn.device
    # Build coordinate index grid of padded tokens in [0, n*n), tracking which
    # tokens belong to the unpadded orig_n x orig_n grid.
    grid_idx = torch.arange(n * n, device=device).view(1, n, n)
    if shift > 0:
        grid_idx = torch.roll(grid_idx, shifts=(-shift, -shift), dims=(1, 2))
    # Partition indices into (nW, ws*ws)
    win_idx = (
        grid_idx.view(1, nw_side, ws, nw_side, ws)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .view(nW, N)
    )

    full = torch.zeros((B, n * n, n * n), device=device, dtype=win_attn.dtype)
    for w in range(nW):
        idx = win_idx[w]  # (N,)
        full[:, idx[:, None], idx[None, :]] = win_attn[:, w]

    # Restrict to original unpadded token indices (top-left orig_n x orig_n)
    orig_mask = torch.zeros((n, n), dtype=torch.bool, device=device)
    orig_mask[:orig_n, :orig_n] = True
    keep = torch.nonzero(orig_mask.reshape(-1), as_tuple=False).squeeze(-1)
    sub = full[:, keep][:, :, keep]
    sub = sub / (sub.sum(dim=-1, keepdim=True) + 1e-8)
    return sub


def attention_rollout(model: torch.nn.Module, x: torch.Tensor) -> np.ndarray:
    """Compute Transformer + Cross-Attention rollout map (B, H, W) in [0, 1]."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), _capture_attention(model):
            _ = model(x)
            blocks = model.transformer.blocks
            ws = model.transformer.window_size
            fus_attn = model.fusion.last_attn  # (B, H, K, K)
            if fus_attn is None:
                raise RuntimeError("Fusion attention was not captured")
            B, _, K, _ = fus_attn.shape
            orig_n = int(math.isqrt(K))
            if orig_n * orig_n != K:
                raise ValueError(f"Token count {K} is not a square grid")

            device = x.device
            eye = torch.eye(K, device=device, dtype=fus_attn.dtype).unsqueeze(0)
            rollout = eye.expand(B, K, K).clone()

            for i, blk in enumerate(blocks):
                w_attn = blk.attn.last_attn
                if w_attn is None:
                    continue
                shift = (ws // 2) if (i % 2 == 1) else 0
                a_mat = _window_attn_to_grid_matrix(w_attn, orig_n=orig_n, ws=ws, shift=shift)
                a_res = 0.5 * a_mat + 0.5 * eye
                a_res = a_res / (a_res.sum(dim=-1, keepdim=True) + 1e-8)
                rollout = a_res @ rollout

            fus_mean = fus_attn.mean(dim=1)
            f_res = 0.5 * fus_mean + 0.5 * eye
            f_res = f_res / (f_res.sum(dim=-1, keepdim=True) + 1e-8)
            rollout = f_res @ rollout

            # Average incoming attention received by each spatial token
            sal = rollout.mean(dim=1).view(B, orig_n, orig_n)
            H, W = x.shape[-2], x.shape[-1]
            sal_up = F.interpolate(sal.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False).squeeze(1)
            return _normalize_map(sal_up).cpu().numpy().astype(np.float32)
    finally:
        if was_training:
            model.train()


# ---------------------------------------------------------------------------
# Localization & faithfulness metrics (Section 3.4.3)
# ---------------------------------------------------------------------------

def pointing_game_hit(heatmap: np.ndarray, lesion_mask: np.ndarray) -> bool:
    """True if the peak attribution pixel falls inside the binary lesion mask."""
    h = np.asarray(heatmap)
    m = np.asarray(lesion_mask) > 0
    if not m.any():
        return False
    y, x = np.unravel_index(int(np.argmax(h)), h.shape)
    return bool(m[y, x])


def saliency_energy_in_mask(heatmap: np.ndarray, lesion_mask: np.ndarray) -> float:
    """Fraction of total positive heatmap energy inside the lesion mask."""
    h = np.clip(np.asarray(heatmap, dtype=np.float64), 0.0, None)
    m = np.asarray(lesion_mask) > 0
    total = float(h.sum())
    if total <= 0.0:
        return 0.0
    return float(h[m].sum() / total)


def mask_iou_dice(
    heatmap: np.ndarray,
    lesion_mask: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Thresholded heatmap vs. lesion mask IoU and Dice."""
    pred = np.asarray(heatmap) >= threshold
    gt = np.asarray(lesion_mask) > 0
    inter = float((pred & gt).sum())
    union = float((pred | gt).sum())
    denom = float(pred.sum() + gt.sum())
    return {
        "iou": (inter / union) if union > 0 else 0.0,
        "dice": (2.0 * inter / denom) if denom > 0 else 0.0,
    }


def deletion_faithfulness(
    predict_prob_fn: Callable[[torch.Tensor], np.ndarray],
    x: torch.Tensor,
    heatmap: np.ndarray,
    steps: int = 10,
) -> dict:
    """Iteratively zero-out the most salient pixels and compute AUC of target prob."""
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError("deletion_faithfulness expects a single sample tensor (1, C, H, W)")
    h_flat = np.asarray(heatmap, dtype=np.float64).reshape(-1)
    order = np.argsort(-h_flat)
    n_pix = len(order)
    fractions = np.linspace(0.0, 1.0, steps + 1)
    probs = []
    H, W = x.shape[-2], x.shape[-1]
    for frac in fractions:
        k = int(round(frac * n_pix))
        x_masked = x.clone()
        if k > 0:
            mask = torch.ones((H * W,), dtype=x.dtype, device=x.device)
            idx = torch.as_tensor(order[:k], device=x.device, dtype=torch.long)
            mask[idx] = 0.0
            x_masked = x_masked * mask.view(1, 1, H, W)
        probs.append(float(predict_prob_fn(x_masked)[0]))
    auc = float(np.trapezoid(probs, fractions) if hasattr(np, "trapezoid") else np.trapz(probs, fractions))
    return {"fractions": fractions.tolist(), "probs": probs, "auc": auc}
