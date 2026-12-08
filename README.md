# trellis2-8gb-fast

**Bit-exact (`0.00e+00`) lossless 8 GB VRAM runner for [Microsoft TRELLIS.2-4B](https://github.com/microsoft/TRELLIS.2) — with a dedicated universal Character Studio pipeline.**

Run full native `BF16/FP16` `1024_cascade` Image-to-3D generation and 4K PBR GLB baking on consumer **8 GB GPUs** (RTX 3060 / 4060 / 5060, Windows 10/11 & Linux) with **zero quantization**, **zero upstream edits**, and **5×–400× faster loading, UV dilation, and character post-processing**.

<p align="center">
  <img src="assets/showcase_character_6views.jpg" width="72%" alt="6-view Cycles audit render">
  <img src="assets/showcase_character_face.jpg" width="24%" alt="1:1 Face macro">
</p>

---

## Architecture: Two Cleanly Separated Pipelines

1. **Universal 3D Engine (`run_3d.py` + `core/`)** — 100% general lossless 8 GB VRAM `TRELLIS.2-4B` for **any isolated 3D asset**: props, furniture, vehicles, weapons, creatures, or characters. Zero character-specific logic.
2. **Dedicated Character Studio (`run_character.py` + `character/`)** — builds on `core/` for front-facing humanoid/anime characters:
   - Halo-free RGBA cutout (`character/cutout.py`)
   - Welded floating micro-component cleanup & smooth normals
   - Universal 100% GPU 4K face projection (`character/polish_character_face.py`) with automatic `+Z/-Z` orientation, eye-color-agnostic & hair-color-agnostic registration, skin-ring color harmonization, wet eye gloss, and dielectric PBR roughness calibration (`~5 s` on RTX 5060)
   - Optional packed `.blend` export and 6-view + 1:1 Face Macro Cycles studio audit render (`character/render_audit.py`)

> **Note on architectural rooms / full interiors:** `TRELLIS.2` is an object-centric generator normalized to a unit bounding box. For walkable rooms and architecture, keep walls/floors in a clean 3D blockout (or 360° projection) and use `run_3d.py` to generate the individual props and furniture inside the room.

---

## Verified Benchmarks (NVIDIA RTX 5060 · 8 GB VRAM · Windows 10)

All numbers measured on `NVIDIA GeForce RTX 5060` (`8,123 MB` VRAM, Blackwell `sm_120`, `PyTorch 2.10 + CUDA 13.0`):

| Stage / Operation | Upstream / Baseline | `trellis2-8gb-fast` | Speedup | Notes |
|---|---:|---:|---:|---|
| Load all 7 `TRELLIS.2` checkpoints | `55.0 s` | **`7.35 s`** | **7.48×** | Dtype-exact `meta` + direct CUDA `assign=True` + CPU-exact RoPE |
| 4K UV margin dilation (BaseColor + Roughness) | `80.0 s` (CPU `cv2.inpaint`) | **`0.19 s`** | **427.8×** | 16-iter CUDA FP16 `F.avg_pool2d` |
| `to_glb` PBR bake + 4K lossless PNG export | `76.0 s` | **`15.04 s`** | **5.05×** | `fast_to_glb` + `compress_level=1` PNG |
| Character 4K face projection & PBR polish | `108.0 s` (CPU remap/inpaint) | **`5.33 s`** | **20.3×** | 100% CUDA `nvdiffrast` + `F.grid_sample` + FP16 dilate |
| Decoupled texture re-roll (`--load-shape-latents`) | `248.6 s` (full rerun) | **`56.2 s`** | **4.42×** | Reuses frozen `shape_slat`, sweeps `--tex-seed` |
| Full `1024_cascade` + remesh + polish | `248.6 s` | **`105.0 s`** | **2.37×** | Even at 20 steps + `1536` remesh |

### Mathematical Bit-Exactness Oracle (`--verify-bit-exact`)

```text
SLatFlowModel (1.3B BF16) resident vs block_stream max_abs_diff = 0.00000000e+00
SparseUnetVaeDecoder (FP16) resident vs layer_stream max_abs_diff = 0.00000000e+00
SparseStructureFlowModel (1.3B BF16) upstream vs meta_fast_load max_abs_diff = 0.00000000e+00
BIT_EXACT_PASS = True
```

### How It Fits in 8 GB VRAM Losslessly
1. **Strict stage-by-stage checkpoint lifecycle** — loads only the active stage from safetensors and flushes VRAM before the next stage.
2. **Leak-free `SparseTensor` CPU parking** — strips GPU `_spatial_cache` references before moving latents to CPU RAM.
3. **Per-block streamed `SparseUnetVaeDecoder` & `FlexiDualGridVaeDecoder`** — streams blocks in native FP16, parks `subs[i]` on CPU during shape decode, and frees decoder weights before `flexible_dual_grid_to_mesh` (with tiled OOM fallback).
4. **Read-only pinned-CPU async DiT block streaming** — keeps `SLatFlowModel` blocks pinned in host RAM and prefetches 1 block ahead on a dedicated CUDA stream (zero GPU→CPU copy-back; drops DiT weight VRAM from `2.41 GB` to `~0.16 GB` with `0.0` numerical error).
5. **Empty-GPU `fast_to_glb`** — runs CuMesh narrow-band DC remesh, UV unwrap, `nvdiffrast` bake, and CUDA FP16 UV dilation only after all neural weights are unloaded.

---

## Setup with an AI Coding Agent (1-Prompt Auto-Install)

Using **Antigravity, Claude Code, Cursor, Codex, or Gemini CLI**? Paste this prompt into your agent — it will inspect your GPU/OS, install matching CUDA wheels, download the weights, verify `0.00e+00` bit-exactness, and give you tuned commands for your exact hardware:

```text
Set up and verify `trellis2-8gb-fast` on my machine and tune it for my exact hardware. Follow these steps strictly without modifying `third_party/TRELLIS.2`:

1. **Probe my environment first:**
   - Detect OS (Windows / Linux), Python 3.12 path, NVIDIA GPU model, VRAM, driver/CUDA version, and compute capability (`nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv`).
   - Check free disk space (needs >= 20 GB for checkpoints + venv) and check whether Blender 4.x/5.x is installed (`blender --version` or standard Blender Foundation paths).

2. **Prepare repo & isolated virtualenv:**
   - Ensure the `third_party/TRELLIS.2` submodule is initialized (`git submodule update --init --recursive`).
   - Create an isolated Python 3.12 virtualenv (`.venv-trellis2`).
   - Install PyTorch + torchvision matching my GPU architecture (e.g. CUDA 12.4 for Ampere/Ada `sm_86`/`sm_89`, CUDA 12.8/13.0 for Blackwell `sm_120`).
   - Install the required TRELLIS.2 CUDA extensions (`flash-attn`, `flex_gemm`, `cumesh`, `nvdiffrast`, `o_voxel`) using prebuilt wheels for my Python/Torch/CUDA/arch where available, or build them cleanly from source following `third_party/TRELLIS.2/setup.sh`. On Windows, always import `torch` before CUDA extensions and run Python with `-X utf8`.
   - Install `pip install -r requirements.txt`.

3. **Download checkpoints:**
   - Run `python -X utf8 scripts/download_models.py` (or reuse an existing local `models/` directory via `--models-root` / `TRELLIS2_MODELS_ROOT` if I already have `TRELLIS.2-4B` cached).

4. **Verify installation (mandatory gates):**
   - Run `python -X utf8 tests/test_smoke.py` and confirm `ALL_SMOKE_TESTS_PASS`.
   - Run `python -X utf8 run_3d.py --verify-bit-exact` and confirm `BIT_EXACT_PASS = True` (`0.00000000e+00` across all 3 checks).
   - If any wheel or extension fails to import, diagnose and fix the exact mismatch rather than skipping verification.

5. **Give me ready-to-run commands tuned to my VRAM:**
   - <= 8 GB VRAM: `--dit-offload auto` (`1024_cascade`, `remesh-res 1024`, `tex-size 4096`)
   - 12–16 GB VRAM: `--dit-offload auto --block-threshold 60000` (faster DiT without block streaming on typical meshes)
   - >= 24 GB VRAM: `--dit-offload none` (resident DiTs; optionally `--pipeline-type 1536_cascade`)
   - Output exact copy-pasteable commands for both `run_3d.py` (general props/objects) and `run_character.py` (front-facing characters, including `--blender` if Blender was found).
```

---

## Manual Installation

### 1. Clone with the pinned `TRELLIS.2` submodule
```bash
git clone --recursive https://github.com/sunil123456897/trellis2-8gb-fast.git
cd trellis2-8gb-fast
```

### 2. Install PyTorch CUDA + `TRELLIS.2` CUDA extensions
Create a Python 3.12 virtual environment and install PyTorch CUDA plus the compiled extensions required by `TRELLIS.2`:
- `torch`, `torchvision` (CUDA 12.4+ / 13.0 for Blackwell `sm_120`)
- `flash-attn`, `flex_gemm`, `cumesh`, `nvdiffrast`, and `o_voxel` (see `third_party/TRELLIS.2/setup.sh`)

Then install the Python runtime dependencies:
```bash
pip install -r requirements.txt
```

### 3. Download checkpoints (~15.5 GB total)
```bash
python -X utf8 scripts/download_models.py
```
This downloads `microsoft/TRELLIS.2-4B`, the `TRELLIS-image-large` sparse-structure decoder, and `camenduru/dinov3-vitl16-pretrain-lvd1689m` into `models/`. You can also point to an existing models folder via `--models-root` or `TRELLIS2_MODELS_ROOT`.

### 4. Verify 0.00e+00 Bit-Exactness on your GPU
```bash
python -X utf8 run_3d.py --verify-bit-exact
```

---

## Usage

### 1. Universal 3D Asset Generation (`run_3d.py`)
For props, furniture, vehicles, weapons, creatures, or raw characters:
```bash
python -X utf8 run_3d.py \
  --image path/to/object.png \
  --out-dir outputs/my_prop \
  --name my_prop \
  --remesh --remesh-res 1024 --decimate 300000 --tex-size 4096 \
  --save-latents
```

**Fast Texture-Only Re-Roll (~47 s)** on frozen geometry:
```bash
python -X utf8 run_3d.py \
  --image path/to/object.png \
  --out-dir outputs/my_prop_tex2 \
  --load-shape-latents outputs/my_prop/latents_cache.pt \
  --tex-seed 101 --remesh --remesh-res 1024 --tex-size 4096
```

### 2. Dedicated Character Studio (`run_character.py`)
For front-facing humanoid/anime characters (adds universal 4K GPU face projection, eye gloss, dielectric PBR, optional `.blend`, and optional 6-view Cycles audit):
```bash
python -X utf8 run_character.py \
  --image path/to/character_front.png \
  --out-dir outputs/my_character \
  --name my_character \
  --seed 42 --tex-seed 42 --steps 12 --remesh-res 1024 --tex-size 4096 \
  --render-audit
```

You can also run the standalone GPU face & PBR polish (~5 s) on any existing character GLB:
```bash
python -X utf8 character/polish_character_face.py \
  --in-glb raw_character.glb \
  --concept-rgba character_rgba.png \
  --out-dir outputs/polished \
  --out-name hero_polished
```
Inspect `outputs/polished/face_align_overlay.jpg` to verify eye/contour registration visually.

---

## Repository Layout

```text
trellis2-8gb-fast/
├── core/
│   └── trellis2_lossless_8gb.py     # Universal lossless 8 GB VRAM TRELLIS.2 engine
├── character/
│   ├── cutout.py                    # Halo-free studio-bg RGBA cutout
│   ├── polish_character_face.py     # Universal GPU 4K face projection & dielectric PBR (~5 s)
│   └── render_audit.py              # 6-view + 1:1 Face Macro Cycles studio renderer
├── scripts/
│   └── download_models.py           # HuggingFace checkpoint downloader
├── third_party/
│   └── TRELLIS.2/                   # Pinned upstream microsoft/TRELLIS.2 submodule
├── tests/
│   └── test_smoke.py                # Cleanliness, cutout, CUDA dilation, and CLI smoke tests
├── run_3d.py                        # CLI #1: Universal Image-to-3D (any object)
└── run_character.py                 # CLI #2: Dedicated Character Studio
```

---

## Roadmap

- [x] Lossless 8 GB VRAM `TRELLIS.2-4B` (`1024_cascade` / `1536_cascade`) with `0.00e+00` bit-exact oracle
- [x] CUDA FP16 4K UV dilation + fast lossless PNG GLB export
- [x] Decoupled `--load-shape-latents` + `--tex-seed` texture re-roll
- [x] Dedicated universal Character Studio (`polish_character_face.py` + `render_audit.py`)
- [ ] Optional `BLIP-3D 1024³` multi-view & text-to-3D backend (`core/blip3d_lossless_8gb.py`) once upstream releases the `1024³` cascaded checkpoints

## License

This repository's code is released under the [MIT License](LICENSE). The upstream `third_party/TRELLIS.2` submodule and pretrained model weights remain governed by their respective licenses.
