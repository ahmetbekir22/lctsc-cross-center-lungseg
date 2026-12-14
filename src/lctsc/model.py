"""Model, loss and whole-volume inference."""
from __future__ import annotations

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from .data import normalize
from .metrics import dice


SUPPORTED_ARCHS = ("Unet", "DeepLabV3Plus", "FPN")


def build_model(cfg: dict) -> torch.nn.Module:
    """Any smp architecture in SUPPORTED_ARCHS with any smp encoder (CNN or transformer)."""
    m = cfg["model"]
    if m["arch"] not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported arch {m['arch']}; supported: {SUPPORTED_ARCHS}")
    return getattr(smp, m["arch"])(
        encoder_name=m["encoder"],
        encoder_weights=m["encoder_weights"],
        in_channels=m["in_channels"],
        classes=m["classes"],
    )


class DiceBCELoss(torch.nn.Module):
    """BCE + soft Dice, Dice computed over the whole batch (stable with lung-free slices)."""

    def __init__(self, eps: float = 1.0):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits)
        inter = (p * target).sum()
        soft_dice = (2 * inter + self.eps) / (p.sum() + target.sum() + self.eps)
        return bce + (1 - soft_dice)


@torch.no_grad()
def predict_volume(model, img_hu: np.ndarray, out_hw: tuple[int, int], hu_clip, device,
                   threshold: float, batch_size: int = 32) -> np.ndarray:
    """Predict every slice of a volume. Logits are upsampled to the original in-plane size
    (bilinear) before thresholding. Returns uint8 (Z, H, W)."""
    model.eval()
    out = []
    for i in range(0, len(img_hu), batch_size):
        x = normalize(torch.from_numpy(img_hu[i:i + batch_size]).float(), hu_clip).unsqueeze(1).to(device)
        logits = model(x)
        logits = F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)
        out.append((torch.sigmoid(logits) > threshold).squeeze(1).to(torch.uint8).cpu().numpy())
    return np.concatenate(out)


def volume_dice(model, patient: dict, hu_clip, device, threshold: float) -> float:
    ref = patient["mask_full"]
    pred = predict_volume(model, patient["img"], ref.shape[1:], hu_clip, device, threshold)
    return dice(pred, ref)
