"""Model, loss and whole-volume inference."""
from __future__ import annotations

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from .data import context_index, normalize
from .metrics import dice


SMP_ARCHS = ("Unet", "DeepLabV3Plus", "FPN")
SUPPORTED_ARCHS = SMP_ARCHS + ("CustomUNet",)


def context_slices(cfg: dict) -> int:
    """Neighbouring slices on each side fed as extra channels (0 = 2D). Absent in older configs."""
    k = int(cfg["model"].get("context_slices", 0))
    if cfg["model"]["in_channels"] != 2 * k + 1:
        raise ValueError(f"in_channels must be 2 * context_slices + 1 = {2 * k + 1}")
    return k


def build_model(cfg: dict) -> torch.nn.Module:
    """An smp architecture (any smp encoder, CNN or transformer) or the in-house CustomUNet."""
    m = cfg["model"]
    if m["arch"] not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported arch {m['arch']}; supported: {SUPPORTED_ARCHS}")
    context_slices(cfg)
    if m["arch"] == "CustomUNet":
        if m.get("encoder") or m.get("encoder_weights"):
            raise ValueError("CustomUNet has no pretrained encoder: set encoder and encoder_weights to null")
        return CustomUNet(m["in_channels"], m["classes"], m["base_channels"], m["depth"])
    return getattr(smp, m["arch"])(
        encoder_name=m["encoder"],
        encoder_weights=m["encoder_weights"],
        in_channels=m["in_channels"],
        classes=m["classes"],
    )


class _DoubleConv(torch.nn.Sequential):
    def __init__(self, c_in: int, c_out: int):
        super().__init__(
            torch.nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), torch.nn.BatchNorm2d(c_out),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), torch.nn.BatchNorm2d(c_out),
            torch.nn.ReLU(inplace=True))


class CustomUNet(torch.nn.Module):
    """Classic U-Net (Ronneberger et al., 2015) written from scratch, trained without pretraining.

    depth max-pool steps; channels base, 2*base, ..., base * 2**depth; transposed-conv upsampling,
    skip connections by concatenation, BatchNorm after every conv, 1x1 output conv (logits).
    """

    def __init__(self, in_channels: int, classes: int, base_channels: int = 32, depth: int = 4):
        super().__init__()
        ch = [base_channels * 2 ** i for i in range(depth + 1)]
        self.down = torch.nn.ModuleList([_DoubleConv(in_channels, ch[0])] +
                                        [_DoubleConv(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = torch.nn.ModuleList([torch.nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2)
                                       for i in reversed(range(depth))])
        self.dec = torch.nn.ModuleList([_DoubleConv(2 * ch[i], ch[i]) for i in reversed(range(depth))])
        self.head = torch.nn.Conv2d(ch[0], classes, 1)
        self.factor = 2 ** depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] % self.factor or x.shape[-2] % self.factor:
            raise ValueError(f"Input size must be divisible by {self.factor}")
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([skips.pop(), up(x)], dim=1))
        return self.head(x)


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
def grid_geometry(patient: dict) -> dict:
    """Keyword arguments for predict_volume: the model-grid window of a spacing-normalized patient
    (extension E4), or nothing for the plain resize."""
    if "window_mm" not in patient:
        return {}
    return {"window_mm": patient["window_mm"], "pixel_spacing": patient["pixel_spacing"]}


def to_original_grid(logits: torch.Tensor, out_hw: tuple[int, int], window_mm, pixel_spacing) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinearly resample model-grid logits (B, 1, h, w) at the original pixel centres.

    window_mm = (top, bottom, left, right) of the model grid in mm from the original top-left corner.
    Returns the logits on the original grid and a (H, W) mask of pixels inside the model grid; pixels
    outside it were cropped away and are predicted as background. For a window equal to the full
    original field of view this is the same sampling as F.interpolate(align_corners=False)."""
    h, w = out_hw
    top, bottom, left, right = (float(v) for v in window_mm)
    y = (torch.arange(h, dtype=torch.float64) + 0.5) * float(pixel_spacing[0])
    x = (torch.arange(w, dtype=torch.float64) + 0.5) * float(pixel_spacing[1])
    gy, gx = 2 * (y - top) / (bottom - top) - 1, 2 * (x - left) / (right - left) - 1
    inside = (gy.abs() <= 1)[:, None] & (gx.abs() <= 1)[None, :]
    # Clamp to the edge pixel centres: same values as padding_mode="border", which MPS does not support.
    gy = gy.clamp(-1 + 1 / logits.shape[-2], 1 - 1 / logits.shape[-2])
    gx = gx.clamp(-1 + 1 / logits.shape[-1], 1 - 1 / logits.shape[-1])
    grid = torch.stack(torch.meshgrid(gx, gy, indexing="xy"), dim=-1).float().to(logits.device)
    out = F.grid_sample(logits, grid.expand(len(logits), -1, -1, -1), mode="bilinear",
                        padding_mode="zeros", align_corners=False)
    return out, inside.to(logits.device)


def predict_volume(model, img_hu: np.ndarray, out_hw: tuple[int, int], hu_clip, device,
                   threshold: float, batch_size: int = 32, context_slices: int = 0,
                   window_mm=None, pixel_spacing=None) -> np.ndarray:
    """Predict every slice of a volume. Logits are upsampled to the original in-plane size
    (bilinear) before thresholding. With context_slices k > 0 each slice gets its 2k neighbours
    as extra channels (2.5D). With window_mm (spacing-normalized input, extension E4; see
    grid_geometry) logits are mapped back to the original pixel grid instead. Returns uint8 (Z, H, W)."""
    model.eval()
    vol = torch.from_numpy(img_hu)
    ctx = torch.from_numpy(context_index(len(img_hu), context_slices))
    out = []
    for i in range(0, len(img_hu), batch_size):
        x = normalize(vol[ctx[i:i + batch_size]].float(), hu_clip).to(device)  # (B, 2k+1, H, W)
        logits = model(x)
        if window_mm is None:
            pred = torch.sigmoid(F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)) > threshold
        else:
            logits, inside = to_original_grid(logits, out_hw, window_mm, pixel_spacing)
            pred = (torch.sigmoid(logits) > threshold) & inside
        out.append(pred.squeeze(1).to(torch.uint8).cpu().numpy())
    return np.concatenate(out)


def volume_dice(model, patient: dict, hu_clip, device, threshold: float, context_slices: int = 0) -> float:
    ref = patient["mask_full"]
    pred = predict_volume(model, patient["img"], ref.shape[1:], hu_clip, device, threshold,
                          context_slices=context_slices, **grid_geometry(patient))
    return dice(pred, ref)
