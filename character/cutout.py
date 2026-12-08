"""Halo-free RGBA cutout helper for studio-background concept art."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def ensure_clean_rgba(image_path: Path, out_dir: Path, bg_threshold: float = 22.0) -> Path:
    """Pass through transparent RGBA PNGs; cleanly cut out solid studio-bg RGB inputs.

    Flood-fills strictly from all four image corners so bright interior clothing
    (white shirts, sclera, highlights) is never punched out, then erodes the alpha
    silhouette by 1 px to eliminate bright background halo rings.
    """
    im = Image.open(image_path)
    if im.mode == "RGBA":
        alpha = np.array(im)[:, :, 3]
        if int((alpha < 250).sum()) > 1000:
            return image_path

    rgb = np.array(im.convert("RGB"))
    h, w = rgb.shape[:2]
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg_med[None, None, :], axis=-1)

    bg_cand = (dist < float(bg_threshold)).astype(np.uint8)
    ff = bg_cand.copy()
    mask_ff = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if ff[sy, sx] == 1:
            cv2.floodFill(ff, mask_ff, (sx, sy), 2)

    is_fg = (ff != 2).astype(np.uint8) * 255
    is_fg = cv2.erode(is_fg, np.ones((3, 3), np.uint8), iterations=1)
    rgba = np.dstack([rgb, is_fg])

    out_dir.mkdir(parents=True, exist_ok=True)
    out_rgba = out_dir / f"{image_path.stem}_rgba_clean.png"
    Image.fromarray(rgba, mode="RGBA").save(out_rgba, compress_level=1)
    print(f"[CUTOUT] Generated clean RGBA: {out_rgba} (fg_pct={100.0 * (is_fg > 0).mean():.1f}%)", flush=True)
    return out_rgba
