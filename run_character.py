"""Dedicated Character Studio CLI for 8 GB VRAM GPUs (TRELLIS.2 1024 + Universal GPU Face/PBR Polish).

End-to-end character workflow:
  1. Halo-free RGBA cutout (passes transparent RGBA straight through; cleans solid studio backgrounds)
  2. Lossless 8 GB VRAM TRELLIS.2 (`1024_cascade` + watertight narrow-band remesh + CUDA FP16 4K UV dilation)
  3. Universal 100% GPU face projection, eye gloss & dielectric PBR calibration (~5s, any hair/eye color!)
  4. Optional packed `.blend` export and 6-view + 1:1 Face Macro Blender Cycles studio audit render

Example:
  python run_character.py --image character_front.png --out-dir outputs/hero --name hero --render-audit
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from character.cutout import ensure_clean_rgba
from character.polish_character_face import find_blender

REPO_ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str], label: str, env: dict[str, str]) -> float:
    t0 = time.perf_counter()
    print(f"\n=== [{label}] ===", flush=True)
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Stage '{label}' failed with exit code {res.returncode}")
    dt = round(time.perf_counter() - t0, 2)
    print(f"=== [{label}] OK in {dt:.2f}s ===", flush=True)
    return dt


def main() -> int:
    ap = argparse.ArgumentParser(description="Dedicated Character Studio Pipeline for 8 GB VRAM GPUs")
    ap.add_argument("--image", type=Path, required=True, help="Front-facing character concept PNG (RGBA or solid-bg RGB)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    ap.add_argument("--name", type=str, default="character", help="Base output filename stem")
    ap.add_argument(
        "--models-root",
        type=Path,
        default=Path(os.environ.get("TRELLIS2_MODELS_ROOT", str(REPO_ROOT / "models"))),
    )
    ap.add_argument(
        "--trellis2-root",
        type=Path,
        default=Path(os.environ.get("TRELLIS2_ROOT", str(REPO_ROOT / "third_party" / "TRELLIS.2"))),
    )
    ap.add_argument("--seed", type=int, default=42, help="Shape diffusion seed")
    ap.add_argument("--tex-seed", type=int, default=42, help="Independent texture diffusion seed")
    ap.add_argument("--steps", type=int, default=12, help="Flow-matching sampling steps")
    ap.add_argument("--remesh-res", type=int, default=1024, help="Watertight narrow-band DC remesh resolution (1024 or 1536)")
    ap.add_argument("--remesh-band", type=float, default=1.0)
    ap.add_argument("--remesh-project", type=float, default=0.0)
    ap.add_argument("--decimate", type=int, default=450000)
    ap.add_argument("--tex-size", type=int, default=4096, choices=[1024, 2048, 4096])
    ap.add_argument("--load-shape-latents", type=Path, default=None, help="Reuse frozen shape_slat and re-roll texture (~47s)")
    ap.add_argument("--load-latents", type=Path, default=None, help="Reuse cached shape+tex latents (~22s)")
    ap.add_argument("--blender", type=Path, default=None, help="Optional path to blender executable")
    ap.add_argument("--skip-blend", action="store_true", help="Skip packed .blend export")
    ap.add_argument("--render-audit", action="store_true", help="Render 6-view + 1:1 Face Macro Cycles audit sheet")
    ap.add_argument("--samples", type=int, default=48, help="Cycles samples for --render-audit")
    args = ap.parse_args()

    t_all = time.perf_counter()
    py = sys.executable
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TRELLIS2_ROOT"] = str(args.trellis2_root.resolve())
    env["TRELLIS2_MODELS_ROOT"] = str(args.models_root.resolve())
    timings: dict[str, object] = {}

    # 1. Clean RGBA cutout
    rgba_path = ensure_clean_rgba(args.image.resolve(), out_dir)

    # 2. Lossless 8 GB VRAM TRELLIS.2
    raw_dir = out_dir / "_raw_trellis2"
    raw_stem = f"{args.name}_raw"
    t_cmd = [
        py, "-X", "utf8", str(REPO_ROOT / "core" / "trellis2_lossless_8gb.py"),
        "--models-root", str(args.models_root.resolve()),
        "--image", str(rgba_path),
        "--out-dir", str(raw_dir),
        "--out-name", raw_stem,
        "--pipeline-type", "1024_cascade",
        "--seed", str(args.seed),
        "--tex-seed", str(args.tex_seed),
        "--steps", str(args.steps),
        "--remesh",
        "--remesh-res", str(args.remesh_res),
        "--remesh-band", str(args.remesh_band),
        "--remesh-project", str(args.remesh_project),
        "--decimate", str(args.decimate),
        "--tex-size", str(args.tex_size),
        "--save-latents",
    ]
    if args.load_latents is not None:
        t_cmd += ["--load-latents", str(args.load_latents.resolve())]
    elif args.load_shape_latents is not None:
        t_cmd += ["--load-shape-latents", str(args.load_shape_latents.resolve())]
    timings["trellis2_s"] = _run(t_cmd, "1/3 TRELLIS.2 1024_cascade (Lossless 8 GB)", env)
    raw_glb = raw_dir / f"{raw_stem}.glb"

    # 3. Universal 100% GPU face projection & dielectric PBR polish
    blender_exe = find_blender(args.blender)
    p_cmd = [
        py, "-X", "utf8", str(REPO_ROOT / "character" / "polish_character_face.py"),
        "--in-glb", str(raw_glb),
        "--concept-rgba", str(rgba_path),
        "--out-dir", str(out_dir),
        "--out-name", args.name,
    ]
    if args.skip_blend:
        p_cmd.append("--skip-blend")
    elif blender_exe is not None:
        p_cmd += ["--blender", str(blender_exe)]
    timings["gpu_polish_s"] = _run(p_cmd, "2/3 Universal GPU Face Projection & PBR Polish", env)
    final_glb = out_dir / f"{args.name}.glb"

    # 4. Optional 6-view + 1:1 Face Macro studio audit render
    if args.render_audit:
        if blender_exe is None:
            print("[WARN] Blender executable not found; pass --blender or add blender to PATH to enable --render-audit.", flush=True)
        else:
            timings["render_audit_s"] = _run(
                [
                    str(blender_exe), "--background", "--factory-startup",
                    "--python", str(REPO_ROOT / "character" / "render_audit.py"),
                    "--",
                    "--glb", str(final_glb),
                    "--out-dir", str(out_dir),
                    "--prefix", args.name,
                    "--samples", str(args.samples),
                ],
                "3/3 Blender Cycles 6-View Studio Audit Render",
                env,
            )
            _run(
                [
                    py, "-X", "utf8", str(REPO_ROOT / "character" / "render_audit.py"),
                    "--stitch",
                    "--out-dir", str(out_dir),
                    "--prefix", args.name,
                    "--out-jpg", str(out_dir / f"preview_6views_{args.name}.jpg"),
                    "--macro-jpg", str(out_dir / f"face_macro_{args.name}.jpg"),
                ],
                "3b/3 Stitch 6-View Sheet + Face Macro",
                env,
            )

    timings["total_pipeline_s"] = round(time.perf_counter() - t_all, 2)
    timings["final_glb"] = str(final_glb)
    timings["final_glb_bytes"] = int(final_glb.stat().st_size)
    (out_dir / "pipeline_summary.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print("\nCHARACTER_PIPELINE_COMPLETE:", json.dumps(timings, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
