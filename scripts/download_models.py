"""Download all required HuggingFace checkpoints for trellis2-8gb-fast into models/.

Checkpoints downloaded:
  1. microsoft/TRELLIS.2-4B                         -> models/trellis2_4b
  2. microsoft/TRELLIS-image-large (ss_dec only)    -> models/trellis_ss_dec
  3. camenduru/dinov3-vitl16-pretrain-lvd1689m      -> models/dinov3_vitl16

Set HF_TOKEN in your environment (or run `huggingface-cli login`) if needed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

TARGETS = [
    {
        "repo_id": "microsoft/TRELLIS.2-4B",
        "subdir": "trellis2_4b",
        "allow_patterns": None,
        "description": "TRELLIS.2-4B flows, O-Voxel decoders & pipeline.json (~14 GB)",
    },
    {
        "repo_id": "microsoft/TRELLIS-image-large",
        "subdir": "trellis_ss_dec",
        "allow_patterns": ["ckpts/ss_dec_conv3d_16l8_fp16.*"],
        "description": "TRELLIS sparse-structure 3D conv decoder (~150 MB)",
    },
    {
        "repo_id": "camenduru/dinov3-vitl16-pretrain-lvd1689m",
        "subdir": "dinov3_vitl16",
        "allow_patterns": None,
        "description": "DINOv3 ViT-L/16 visual conditioning encoder (~1.2 GB)",
    },
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Download TRELLIS.2-4B checkpoints for 8 GB local inference")
    ap.add_argument("--models-root", type=Path, default=REPO_ROOT / "models", help="Destination models directory")
    ap.add_argument("--dry-run", action="store_true", help="Print download plan without fetching files")
    args = ap.parse_args()

    models_root = args.models_root.resolve()
    print(f"Models root: {models_root}", flush=True)
    for idx, t in enumerate(TARGETS, 1):
        dst = models_root / t["subdir"]
        pat = t["allow_patterns"]
        print(f"  [{idx}/{len(TARGETS)}] {t['repo_id']} -> {dst} | {t['description']}", flush=True)
        if pat:
            print(f"        allow_patterns={pat}", flush=True)

    if args.dry_run:
        print("DRY_RUN_OK", flush=True)
        return 0

    from huggingface_hub import snapshot_download

    models_root.mkdir(parents=True, exist_ok=True)
    for idx, t in enumerate(TARGETS, 1):
        dst = models_root / t["subdir"]
        print(f"\n[{idx}/{len(TARGETS)}] Downloading {t['repo_id']} -> {dst} ...", flush=True)
        snapshot_download(
            repo_id=t["repo_id"],
            local_dir=str(dst),
            allow_patterns=t["allow_patterns"],
        )
    print("\nALL_MODELS_DOWNLOADED_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
