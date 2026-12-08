"""Smoke and hygiene test suite for trellis2-8gb-fast.

Verifies:
  1. Zero hardcoded personal user paths or secret tokens anywhere in tracked source files.
  2. character.cutout.ensure_clean_rgba on synthetic solid-bg RGB and transparent RGBA inputs.
  3. character.polish_character_face.cuda_uv_dilate_fp16 on CUDA (margin fill + interior preservation + fallback).
  4. CLI --help / --dry-run checks across all entrypoints.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_repo_hygiene() -> None:
    forbidden = [
        "C:\\Us" + "ers\\",
        "C:/Us" + "ers/",
        "van" + "ya",
    ]
    hf_secret_re = re.compile(r"\bhf" + r"_[A-Za-z0-9]{20,}\b")
    skip_dirs = {".git", "third_party", "__pycache__", "models", "outputs", "runs"}
    checked = 0
    for p in REPO_ROOT.rglob("*"):
        if any(part in skip_dirs for part in p.parts):
            continue
        if not p.is_file() or p.suffix.lower() not in (".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".gitmodules"):
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        checked += 1
        for tok in forbidden:
            assert tok.lower() not in txt.lower(), f"Forbidden token {tok!r} found in {p.relative_to(REPO_ROOT)}"
        assert not hf_secret_re.search(txt), f"Possible HF secret token found in {p.relative_to(REPO_ROOT)}"
    assert checked >= 10, f"Too few repo files checked: {checked}"
    print(f"[PASS] test_repo_hygiene (checked {checked} files, zero leaks)", flush=True)


def test_cutout_roundtrip() -> None:
    from character.cutout import ensure_clean_rgba

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 1) Solid studio-grey background with bright white interior square (must NOT be punched out!)
        arr = np.full((128, 128, 3), 180, dtype=np.uint8)
        arr[28:100, 28:100] = [60, 140, 80]
        arr[48:80, 48:80] = [250, 250, 250]
        rgb_path = tmp / "studio_prop.png"
        Image.fromarray(arr, mode="RGB").save(rgb_path)

        out_rgba = ensure_clean_rgba(rgb_path, tmp / "out")
        res = np.array(Image.open(out_rgba))
        assert res.shape == (128, 128, 4)
        assert res[2, 2, 3] == 0, "Corner background must be transparent"
        assert res[64, 64, 3] == 255, "Interior white region must remain opaque"
        assert res[34, 34, 3] == 255, "Interior object body must remain opaque"

        # 2) Existing transparent RGBA passes straight through unchanged
        same = ensure_clean_rgba(out_rgba, tmp / "out2")
        assert same == out_rgba
    print("[PASS] test_cutout_roundtrip", flush=True)


def test_cuda_uv_dilate() -> None:
    import torch

    if not torch.cuda.is_available():
        print("[SKIP] test_cuda_uv_dilate (no CUDA device)", flush=True)
        return
    from character.polish_character_face import cuda_uv_dilate_fp16

    # 2D roughness map with an interior island and far-away background
    img = np.zeros((128, 128), dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=bool)
    mask[40:60, 40:60] = True
    img[mask] = 200

    out = cuda_uv_dilate_fp16(img, mask, iters=6, fallback_val=172.0)
    assert out.shape == (128, 128) and out.dtype == np.uint8
    assert np.all(out[mask] == 200), "Interior texels must remain exact"
    assert int(out[38, 50]) == 200, "2px margin outside island must dilate cleanly"
    assert int(out[2, 2]) == 172, "Far-away background must receive non-zero fallback_val"

    # 3-channel RGB dilation
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    m3 = np.zeros((64, 64), dtype=bool)
    m3[20:36, 20:36] = True
    rgb[m3] = [100, 150, 200]
    out3 = cuda_uv_dilate_fp16(rgb, m3, iters=4)
    assert np.all(out3[m3] == np.array([100, 150, 200], dtype=np.uint8))
    assert np.all(out3[18, 28] == np.array([100, 150, 200], dtype=np.uint8))
    print("[PASS] test_cuda_uv_dilate", flush=True)


def test_cli_smoke() -> None:
    py = sys.executable
    cmds = [
        [py, "-X", "utf8", str(REPO_ROOT / "run_3d.py"), "--help"],
        [py, "-X", "utf8", str(REPO_ROOT / "run_character.py"), "--help"],
        [py, "-X", "utf8", str(REPO_ROOT / "core" / "trellis2_lossless_8gb.py"), "--help"],
        [py, "-X", "utf8", str(REPO_ROOT / "character" / "polish_character_face.py"), "--help"],
        [py, "-X", "utf8", str(REPO_ROOT / "scripts" / "download_models.py"), "--dry-run"],
    ]
    for cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"Command failed ({r.returncode}): {cmd}\n{r.stderr}"
    print(f"[PASS] test_cli_smoke ({len(cmds)} commands)", flush=True)


def main() -> int:
    test_repo_hygiene()
    test_cutout_roundtrip()
    test_cuda_uv_dilate()
    test_cli_smoke()
    print("ALL_SMOKE_TESTS_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
