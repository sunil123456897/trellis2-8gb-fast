"""Universal 8 GB VRAM Image-to-3D CLI (Lossless Native BF16/FP16 TRELLIS.2-4B).

Works for ANY isolated 3D object: game props, furniture, vehicles, weapons, creatures, or characters.
For full-room architectural interiors, prefer a clean 3D blockout + projection workflow and use this
tool for the individual hero props and characters placed inside the room.

Examples:
  # Standard 1024_cascade PBR GLB on 8 GB VRAM
  python run_3d.py --image prop.png --out-dir outputs/prop --remesh --tex-size 4096

  # Fast texture-only re-roll (~47s) reusing frozen shape geometry
  python run_3d.py --image prop.png --out-dir outputs/prop_v2 \\
      --load-shape-latents outputs/prop/latents_cache.pt --tex-seed 101 --remesh --tex-size 4096

  # Prove 0.00e+00 bit-identity against resident upstream path
  python run_3d.py --verify-bit-exact
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from character.cutout import ensure_clean_rgba

REPO_ROOT = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description="Universal Lossless 8 GB VRAM TRELLIS.2-4B Image-to-3D CLI")
    ap.add_argument("--image", type=Path, default=None, help="Input PNG/JPG (transparent RGBA or solid-bg RGB)")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Output directory")
    ap.add_argument("--name", type=str, default=None, help="Output GLB stem (default: <image_stem>_trellis2_<res>)")
    ap.add_argument(
        "--models-root",
        type=Path,
        default=Path(os.environ.get("TRELLIS2_MODELS_ROOT", str(REPO_ROOT / "models"))),
        help="Directory containing trellis2_4b/, trellis_ss_dec/, dinov3_vitl16/",
    )
    ap.add_argument(
        "--trellis2-root",
        type=Path,
        default=Path(os.environ.get("TRELLIS2_ROOT", str(REPO_ROOT / "third_party" / "TRELLIS.2"))),
        help="Path to microsoft/TRELLIS.2 checkout",
    )
    ap.add_argument("--pipeline-type", choices=["1024_cascade", "1536_cascade"], default="1024_cascade")
    ap.add_argument("--dit-offload", choices=["auto", "none", "block"], default="auto")
    ap.add_argument("--seed", type=int, default=42, help="Shape diffusion seed")
    ap.add_argument("--tex-seed", type=int, default=None, help="Optional independent texture diffusion seed")
    ap.add_argument("--steps", type=int, default=12, help="Flow-matching sampling steps (default: 12)")
    ap.add_argument("--remesh", action="store_true", help="Enable watertight narrow-band dual-contouring remesh")
    ap.add_argument("--remesh-res", type=int, default=1024, help="Narrow-band DC remesh resolution (1024 or 1536)")
    ap.add_argument("--remesh-band", type=float, default=1.0)
    ap.add_argument("--remesh-project", type=float, default=0.0)
    ap.add_argument("--decimate", type=int, default=300000, help="Target triangle count")
    ap.add_argument("--tex-size", type=int, default=2048, choices=[1024, 2048, 4096], help="PBR texture resolution")
    ap.add_argument("--save-latents", action="store_true", help="Save latents_cache.pt for fast re-baking / texture re-rolls")
    ap.add_argument("--load-latents", type=Path, default=None, help="Reuse cached shape+tex latents (~22s)")
    ap.add_argument("--load-shape-latents", type=Path, default=None, help="Reuse frozen shape_slat and re-roll texture (~47s)")
    ap.add_argument("--no-auto-cutout", action="store_true", help="Require input to already be transparent RGBA")
    ap.add_argument("--verify-bit-exact", action="store_true", help="Run 0.00e+00 bit-identity CUDA oracle")
    args = ap.parse_args()

    env = os.environ.copy()
    env["TRELLIS2_ROOT"] = str(args.trellis2_root.resolve())
    env["TRELLIS2_MODELS_ROOT"] = str(args.models_root.resolve())

    cmd = [
        sys.executable,
        "-X",
        "utf8",
        str(REPO_ROOT / "core" / "trellis2_lossless_8gb.py"),
        "--models-root",
        str(args.models_root.resolve()),
        "--out-dir",
        str(args.out_dir.resolve()),
        "--pipeline-type",
        args.pipeline_type,
        "--dit-offload",
        args.dit_offload,
        "--seed",
        str(args.seed),
        "--steps",
        str(args.steps),
        "--decimate",
        str(args.decimate),
        "--tex-size",
        str(args.tex_size),
    ]

    if args.verify_bit_exact:
        cmd.append("--verify-bit-exact")
        if args.image is None and args.load_latents is None:
            return subprocess.run(cmd, env=env).returncode

    if args.image is None and args.load_latents is None:
        ap.error("--image or --load-latents is required unless running --verify-bit-exact")

    if args.image is not None:
        img_in = args.image.resolve()
        if not args.no_auto_cutout:
            img_in = ensure_clean_rgba(img_in, args.out_dir.resolve())
        cmd += ["--image", str(img_in)]

    if args.name:
        cmd += ["--out-name", args.name]
    if args.tex_seed is not None:
        cmd += ["--tex-seed", str(args.tex_seed)]
    if args.remesh:
        cmd += [
            "--remesh",
            "--remesh-res",
            str(args.remesh_res),
            "--remesh-band",
            str(args.remesh_band),
            "--remesh-project",
            str(args.remesh_project),
        ]
    if args.save_latents:
        cmd.append("--save-latents")
    if args.load_latents is not None:
        cmd += ["--load-latents", str(args.load_latents.resolve())]
    if args.load_shape_latents is not None:
        cmd += ["--load-shape-latents", str(args.load_shape_latents.resolve())]

    return subprocess.run(cmd, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
