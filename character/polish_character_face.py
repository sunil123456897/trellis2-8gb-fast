"""Universal 100% GPU Character Face Projection & Dielectric PBR Polish (~5s on RTX 5060).

Takes any front-facing humanoid/anime character GLB from TRELLIS.2 + its RGBA concept image and performs:
  1. Welded 3D floating micro-component cleanup & area-weighted smooth vertex normals.
  2. 4K CUDA `nvdiffrast` UV geometry rasterization (world positions, smooth normals, UV coverage mask).
  3. Automatic front-facing axis detection (+Z vs -Z) & universal two-eye registration
     (supports ANY eye color via vivid-iris + dark-pupil symmetry fallback + Sobel edge NCC),
     saving a mandatory alignment verification sheet (`face_align_overlay.jpg`).
  4. Self-adaptive skin/bangs separation (measures the character's own cheek skin tone, so it works
     for any hair color & skin tone) + 100% CUDA visibility-tested 4K face projection (`F.grid_sample`)
     with automatic skin-ring color harmonization.
  5. Universal dielectric PBR roughness calibration (preserves metallic surfaces from TRELLIS.2,
     clamps unrealistic plastic mirror highlights on non-metals, sets porcelain matte-satin skin &
     wet glossy eyes).
  6. 16-iter CUDA FP16 `F.avg_pool2d` 4K UV margin dilation (~200 ms vs ~80 s CPU `cv2.inpaint`).
  7. Fast lossless PNG (`compress_level=1`) GLB export + optional packed `.blend` export via Blender.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import torch
import torch.nn.functional as F
import nvdiffrast.torch as dr
import trimesh
import trimesh.visual


def find_blender(explicit: Optional[Path] = None) -> Optional[Path]:
    """Locate Blender executable from explicit path, PATH, or standard install folders."""
    if explicit is not None:
        return explicit if explicit.is_file() else None
    env_b = os.environ.get("BLENDER_EXE")
    if env_b and Path(env_b).is_file():
        return Path(env_b)
    which_b = shutil.which("blender")
    if which_b:
        return Path(which_b)
    candidates = []
    for base in (
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Blender Foundation",
        Path(os.environ.get("PROGRAMFILES", "")) / "Blender Foundation",
    ):
        if base.is_dir():
            for exe in sorted(base.glob("Blender */blender.exe"), reverse=True):
                candidates.append(exe)
    return candidates[0] if candidates else None


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@torch.no_grad()
def cuda_uv_dilate_fp16(
    img_u8: np.ndarray,
    mask_hw: np.ndarray,
    iters: int = 16,
    fallback_val: Optional[float] = None,
) -> np.ndarray:
    """100% CUDA FP16 iterative 3x3 average-pool UV margin dilation (~200 ms at 4096x4096)."""
    is_2d = img_u8.ndim == 2
    if is_2d:
        tex = torch.from_numpy(img_u8).cuda().unsqueeze(0).unsqueeze(0).to(torch.float16)
    else:
        tex = torch.from_numpy(img_u8).cuda().permute(2, 0, 1).unsqueeze(0).to(torch.float16)
    valid = torch.from_numpy(mask_hw).cuda().unsqueeze(0).unsqueeze(0).to(torch.float16)
    tex = tex * valid
    for _ in range(iters):
        num = F.avg_pool2d(tex, kernel_size=3, stride=1, padding=1)
        den = F.avg_pool2d(valid, kernel_size=3, stride=1, padding=1)
        has_nbr = den > 1e-4
        fill_mask = (valid < 0.5) & has_nbr
        filled = num / den.clamp_min(1e-4)
        tex = torch.where(fill_mask, filled, tex)
        valid = torch.where(fill_mask, torch.ones_like(valid), valid)
    if fallback_val is not None:
        tex = torch.where(valid < 0.5, torch.full_like(tex, float(fallback_val)), tex)
    out = tex.clamp(0.0, 255.0).round().to(torch.uint8)
    res = out[0, 0].cpu().numpy() if is_2d else out[0].permute(1, 2, 0).contiguous().cpu().numpy()
    del tex, valid, out
    return res


def export_glb_fast_png(mesh_obj: trimesh.Trimesh, glb_path: Path) -> None:
    """Export lossless PNG GLB using fast zlib level=1 (~2x faster than default zlib level 6)."""
    orig_save = Image.Image.save

    def _fast_save(self, fp, format=None, **params):
        fmt = (format or "").upper()
        if fmt == "PNG" or (isinstance(fp, (str, Path)) and str(fp).lower().endswith(".png")):
            params.setdefault("compress_level", 1)
            params.pop("optimize", None)
        return orig_save(self, fp, format=format, **params)

    Image.Image.save = _fast_save
    try:
        mesh_obj.export(str(glb_path))
    finally:
        Image.Image.save = orig_save


def clean_geometry_and_smooth_normals(
    v: np.ndarray,
    f: np.ndarray,
    uv: np.ndarray,
    min_comp_ratio: float = 0.0055,
    min_comp_faces: int = 1600,
    already_repaired: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Welded 3D micro-component cleanup + area-weighted welded smooth vertex normals."""
    v = v.astype(np.float32, copy=True)
    f = f.astype(np.int32, copy=True)
    uv = uv.astype(np.float32, copy=True)

    dropped_comps = 0
    dropped_faces = 0
    if not already_repaired:
        _, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True)
        n_unique = int(inv.max()) + 1
        fw = inv[f]
        row = np.concatenate([fw[:, 0], fw[:, 1], fw[:, 2]])
        col = np.concatenate([fw[:, 1], fw[:, 2], fw[:, 0]])
        adj = csr_matrix((np.ones(len(row), dtype=np.int8), (row, col)), shape=(n_unique, n_unique))
        n_cc, labels = connected_components(adj, directed=False)
        face_cc = labels[fw[:, 0]]
        uniq_cc, cnts = np.unique(face_cc, return_counts=True)
        max_faces = int(cnts.max())
        keep_ccs = uniq_cc[cnts >= max(min_comp_faces, int(max_faces * min_comp_ratio))]
        keep_face_mask = np.isin(face_cc, keep_ccs)
        dropped_faces = int((~keep_face_mask).sum())
        dropped_comps = int(n_cc - len(keep_ccs))

        f_kept = f[keep_face_mask]
        used_v = np.unique(f_kept)
        remap = np.full(len(v), -1, dtype=np.int32)
        remap[used_v] = np.arange(len(used_v), dtype=np.int32)
        v_new = v[used_v]
        uv_new = uv[used_v]
        f_new = remap[f_kept]
    else:
        v_new, f_new, uv_new = v, f, uv

    uniq_pos, inv2 = np.unique(np.round(v_new, 5), axis=0, return_inverse=True)
    n_u2 = len(uniq_pos)
    pos_u = np.zeros((n_u2, 3), dtype=np.float64)
    cnt_u = np.bincount(inv2, minlength=n_u2).astype(np.float64)
    for ax in range(3):
        pos_u[:, ax] = np.bincount(inv2, weights=v_new[:, ax], minlength=n_u2) / np.maximum(cnt_u, 1.0)
    fw2 = inv2[f_new]
    p0, p1, p2 = pos_u[fw2[:, 0]], pos_u[fw2[:, 1]], pos_u[fw2[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    vn_u = np.zeros((n_u2, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(vn_u, fw2[:, k], fn)
    vn_u = (vn_u / np.maximum(np.linalg.norm(vn_u, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    vn_new = vn_u[inv2]

    info = {
        "already_repaired": already_repaired,
        "orig_verts": int(len(v)),
        "orig_faces": int(len(f)),
        "dropped_components": dropped_comps,
        "dropped_faces": dropped_faces,
        "clean_verts": int(len(v_new)),
        "clean_faces": int(len(f_new)),
    }
    return v_new, f_new, uv_new, vn_new, info


def render_ortho_front(
    ctx: dr.RasterizeCudaContext,
    v: np.ndarray,
    f: np.ndarray,
    uv: np.ndarray,
    vn: np.ndarray,
    base_color_rgb: np.ndarray,
    res: int = 1024,
    sign_z: float = 1.0,
) -> Dict:
    """Render orthographic front view (RGB, depth Z, smooth normal, mask) on CUDA."""
    ymin, ymax = float(v[:, 1].min()), float(v[:, 1].max())
    xmin, xmax = float(v[:, 0].min()), float(v[:, 0].max())
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    half_span = 0.54 * max(ymax - ymin, xmax - xmin)

    z_front = v[:, 2] * sign_z
    z_min, z_max = float(z_front.min()), float(z_front.max())
    ndc_x = (v[:, 0] - cx) / half_span
    ndc_y = -(v[:, 1] - cy) / half_span
    ndc_z = 0.8 - 1.6 * (z_front - z_min) / max(z_max - z_min, 1e-6)
    pos_clip = np.stack([ndc_x, ndc_y, ndc_z, np.ones_like(ndc_x)], axis=-1).astype(np.float32)

    pos_t = torch.from_numpy(pos_clip).unsqueeze(0).cuda()
    faces_t = torch.from_numpy(f.astype(np.int32)).cuda()
    uv_t = torch.from_numpy(uv.astype(np.float32)).unsqueeze(0).cuda()
    vn_t = torch.from_numpy(vn.astype(np.float32)).unsqueeze(0).cuda()
    zf_t = torch.from_numpy(z_front.astype(np.float32)).unsqueeze(0).unsqueeze(-1).cuda()

    rast, _ = dr.rasterize(ctx, pos_t, faces_t, resolution=[res, res])
    mask = (rast[0, ..., 3] > 0).cpu().numpy()

    uv_interp = dr.interpolate(uv_t, rast, faces_t)[0]
    uv_samp = uv_interp.clone()
    uv_samp[..., 1] = 1.0 - uv_samp[..., 1]
    tex_t = torch.from_numpy(base_color_rgb.astype(np.float32) / 255.0).unsqueeze(0).cuda()
    rgb_t = dr.texture(tex_t, uv_samp, filter_mode="linear")[0]
    rgb = np.clip(rgb_t.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    rgb[~mask] = 0

    depth_front = dr.interpolate(zf_t, rast, faces_t)[0][0, ..., 0].cpu().numpy()
    depth_front[~mask] = -1e9
    norm_front = dr.interpolate(vn_t, rast, faces_t)[0][0].cpu().numpy()
    norm_front = norm_front / np.maximum(np.linalg.norm(norm_front, axis=-1, keepdims=True), 1e-8)

    del pos_t, faces_t, uv_t, vn_t, zf_t, rast, uv_interp, uv_samp, tex_t, rgb_t
    return {
        "rgb": rgb,
        "depth_z": depth_front,
        "normal": norm_front,
        "mask": mask,
        "cx": cx,
        "cy": cy,
        "half_span": half_span,
        "sign_z": sign_z,
        "res": res,
    }


def detect_two_eyes(rgb: np.ndarray, mask: np.ndarray, head_y_range: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Universal two-eye center detector for ANY eye color and ANY hair color.

    Restricts search to the symmetric inner face core (`|x - cx| <= 0.24 * head_w`) so
    side-locks/ears are never mistaken for eyes, and prioritizes dark pupil/lash blobs
    with strong local contrast (universal across all iris hues) plus vivid-iris fallback.
    """
    H, W = rgb.shape[:2]
    y0, y1 = head_y_range
    sub = rgb[y0:y1].astype(np.float32)
    msub = mask[y0:y1]
    r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    ys_m, xs_m = np.where(msub)
    if len(xs_m) < 20:
        raise RuntimeError("Empty head mask in eye band")
    head_w = float(xs_m.max() - xs_m.min())
    cx = float(0.5 * (xs_m.min() + xs_m.max()))
    mid_x = int(round(cx))
    # Strict inner face core excludes outer side-hair & protruding ears (e.g. elf ears!)
    inner_half = max(14, int(0.24 * head_w))
    band_h = y1 - y0
    y_trim_top = int(0.18 * band_h)
    y_trim_bot = max(y_trim_top + 4, int(0.92 * band_h))

    def _pick(score_map: np.ndarray, x_lo: int, x_hi: int, min_peak: float) -> Optional[np.ndarray]:
        patch = score_map[y_trim_top:y_trim_bot, x_lo:x_hi]
        mx = float(patch.max()) if patch.size else 0.0
        if mx < min_peak:
            return None
        bw = (patch > 0.45 * mx).astype(np.uint8)
        n_c, lbl = cv2.connectedComponents(bw, connectivity=8)
        best_c, best_sum = -1, -1.0
        for cid in range(1, n_c):
            s = float(patch[lbl == cid].sum())
            if s > best_sum:
                best_sum = s
                best_c = cid
        if best_c < 1:
            return None
        w = np.where(lbl == best_c, patch, 0.0)
        py, px = np.mgrid[0 : patch.shape[0], 0 : patch.shape[1]]
        tot = float(w.sum())
        return np.array(
            [x_lo + float((px * w).sum() / tot), y0 + y_trim_top + float((py * w).sum() / tot)],
            dtype=np.float64,
        )

    def _valid_pair(le: Optional[np.ndarray], re: Optional[np.ndarray]) -> bool:
        if le is None or re is None:
            return False
        dx = float(re[0] - le[0])
        dy = abs(float(le[1] - re[1]))
        asym = abs((cx - float(le[0])) - (float(re[0]) - cx))
        return (0.10 * head_w <= dx <= 0.48 * head_w) and (dy <= 0.22 * band_h) and (asym <= 0.12 * head_w)

    luma = 0.299 * r + 0.587 * g + 0.114 * b

    # Mode 1 (Universal): Dark pupil / lash blobs inside inner face core (works for EVERY eye & hair color!)
    # Eyes are distinctly darker than skin/hair (luma < 115) and sit cleanly inside the inner face core.
    dark_eye = np.clip(115.0 - luma, 0.0, 115.0) * msub.astype(np.float32)
    le = _pick(dark_eye, max(0, mid_x - inner_half), max(1, mid_x - 6), min_peak=25.0)
    re = _pick(dark_eye, min(W - 1, mid_x + 6), min(W, mid_x + inner_half), min_peak=25.0)
    if _valid_pair(le, re):
        return le, re

    # Mode 2 (Fallback for very light/pastel irises): Relative darkness + edge energy inside inner face core
    center_band = msub & (np.abs(np.arange(W)[None, :] - cx) < 0.24 * head_w)
    skin_ref = float(np.percentile(luma[center_band], 80)) if center_band.sum() > 20 else 200.0
    gray_u8 = np.clip(luma, 0, 255).astype(np.uint8)
    edge = np.hypot(cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3))
    edge_s = cv2.GaussianBlur(edge, (5, 5), 1.2)
    d_score = np.clip(skin_ref - 20.0 - luma, 0.0, 185.0) * (0.35 + 0.65 * (edge_s / (edge_s.max() + 1e-6))) * msub.astype(np.float32)
    le = _pick(d_score, max(0, mid_x - inner_half), max(1, mid_x - 6), min_peak=22.0)
    re = _pick(d_score, min(W - 1, mid_x + 6), min(W, mid_x + inner_half), min_peak=22.0)
    if _valid_pair(le, re):
        return le, re

    raise RuntimeError("Could not detect eyes in inner face core")


def build_similarity_2x3(
    src_p1: np.ndarray,
    src_p2: np.ndarray,
    dst_p1: np.ndarray,
    dst_p2: np.ndarray,
    scale_x_mul: float = 1.0,
    scale_y_mul: float = 1.0,
    dx: float = 0.0,
    dy: float = 0.0,
) -> np.ndarray:
    vs = src_p2 - src_p1
    vd = dst_p2 - dst_p1
    s = np.linalg.norm(vd) / max(np.linalg.norm(vs), 1e-6)
    ang = math.atan2(vd[1], vd[0]) - math.atan2(vs[1], vs[0])
    ca, sa = math.cos(ang), math.sin(ang)
    ms = 0.5 * (src_p1 + src_p2)
    md = 0.5 * (dst_p1 + dst_p2) + np.array([dx, dy])
    sx, sy = s * scale_x_mul, s * scale_y_mul
    M = np.array([[ca * sx, -sa * sy, 0.0], [sa * sx, ca * sy, 0.0]], dtype=np.float64)
    M[:, 2] = md - M[:, :2] @ ms
    return M


def refine_head_affine(
    concept_rgb: np.ndarray,
    concept_a: np.ndarray,
    render_rgb: np.ndarray,
    render_mask: np.ndarray,
    src_eyes: Tuple[np.ndarray, np.ndarray],
    dst_eyes: Tuple[np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, float]:
    """Refine eye-anchored head transform using multi-cue score (Sobel edge NCC + iris chroma + IoU)."""
    H, W = render_rgb.shape[:2]
    md = 0.5 * (dst_eyes[0] + dst_eyes[1])
    edist = float(np.linalg.norm(dst_eyes[1] - dst_eyes[0]))
    rx = int(max(45, edist * 1.45))
    ry_up = int(max(45, edist * 1.25))
    ry_dn = int(max(55, edist * 1.65))
    x0, x1 = max(0, int(md[0] - rx)), min(W, int(md[0] + rx))
    y0, y1 = max(0, int(md[1] - ry_up)), min(H, int(md[1] + ry_dn))

    r_crop = render_rgb[y0:y1, x0:x1]
    rm_crop = render_mask[y0:y1, x0:x1]
    r_gray = cv2.cvtColor(r_crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    r_edge = np.hypot(cv2.Sobel(r_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(r_gray, cv2.CV_32F, 0, 1, ksize=3)) * rm_crop
    r_edge = (r_edge - r_edge.mean()) / (r_edge.std() + 1e-6)
    rc_f = r_crop.astype(np.float32)
    r_chr = np.clip((rc_f.max(-1) - rc_f.min(-1)) - 20.0, 0.0, None) * rm_crop
    use_chr = float(r_chr.max()) > 12.0
    if use_chr:
        r_chr = r_chr / (r_chr.max() + 1e-6)

    best_score = -1e9
    best_cfg = (1.0, 1.0, 0.0, 0.0)
    best_M = build_similarity_2x3(src_eyes[0], src_eyes[1], dst_eyes[0], dst_eyes[1])

    def _eval_cfg(sx: float, sy: float, dx: float, dy: float) -> Tuple[float, np.ndarray]:
        M = build_similarity_2x3(src_eyes[0], src_eyes[1], dst_eyes[0], dst_eyes[1], sx, sy, dx, dy)
        Mc = M.copy()
        Mc[0, 2] -= x0
        Mc[1, 2] -= y0
        wc = cv2.warpAffine(concept_rgb, Mc, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        wa = cv2.warpAffine(concept_a, Mc, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=0) > 128
        c_gray = cv2.cvtColor(wc, cv2.COLOR_RGB2GRAY).astype(np.float32)
        c_edge = np.hypot(cv2.Sobel(c_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(c_gray, cv2.CV_32F, 0, 1, ksize=3)) * wa
        c_edge = (c_edge - c_edge.mean()) / (c_edge.std() + 1e-6)
        ncc = float((r_edge * c_edge).mean())
        inter = float((wa & rm_crop).sum())
        union = float((wa | rm_crop).sum()) + 1e-6
        iou = inter / union
        if use_chr:
            wc_f = wc.astype(np.float32)
            c_chr = np.clip((wc_f.max(-1) - wc_f.min(-1)) - 20.0, 0.0, None) * wa
            c_chr = c_chr / (c_chr.max() + 1e-6)
            chr_corr = float((r_chr * c_chr).sum() / (np.sqrt((r_chr * r_chr).sum() * (c_chr * c_chr).sum()) + 1e-6))
            sc = 0.45 * chr_corr + 0.35 * ncc + 0.20 * iou
        else:
            sc = 0.72 * ncc + 0.28 * iou
        return sc, M

    for sx in (0.96, 1.00, 1.04):
        for sy in (0.96, 1.00, 1.04):
            for dx in (-2.0, 0.0, 2.0):
                for dy in (-2.0, 0.0, 2.0):
                    sc, M = _eval_cfg(sx, sy, dx, dy)
                    if sc > best_score:
                        best_score, best_M, best_cfg = sc, M, (sx, sy, dx, dy)
    bsx, bsy, bdx, bdy = best_cfg
    for dsx in (-0.02, 0.0, 0.02):
        for dsy in (-0.02, 0.0, 0.02):
            for ddx in (-1.0, 0.0, 1.0):
                for ddy in (-1.0, 0.0, 1.0):
                    sc, M = _eval_cfg(bsx + dsx, bsy + dsy, bdx + ddx, bdy + ddy)
                    if sc > best_score:
                        best_score, best_M = sc, M

    return best_M, best_score


def build_face_interior_and_eye_masks(
    warped_concept_rgb: np.ndarray,
    warped_concept_a: np.ndarray,
    dst_eyes: Tuple[np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Self-adaptive (face_mask, eye_gloss_mask) for ANY hair color, skin tone, and eye color."""
    H, W = warped_concept_rgb.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    le, re = dst_eyes
    cx = float(0.5 * (le[0] + re[0]))
    cy = float(0.5 * (le[1] + re[1]))
    ed = float(np.linalg.norm(re - le))

    fc_y = cy + 0.30 * ed
    rx = 0.84 * ed
    ry = 0.84 * ed
    ell_d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - fc_y) / ry) ** 2)
    ell_mask = 1.0 - smoothstep(0.70, 0.98, ell_d)

    rgb_f = warped_concept_rgb.astype(np.float32)
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    in_eye_box = (
        (np.abs(xx - le[0]) < 0.42 * ed) & (yy > le[1] - 0.50 * ed) & (yy < le[1] + 0.34 * ed)
    ) | (
        (np.abs(xx - re[0]) < 0.42 * ed) & (yy > re[1] - 0.50 * ed) & (yy < re[1] + 0.34 * ed)
    )
    glabella_box = (np.abs(xx - cx) < 0.32 * ed) & (yy > cy - 0.44 * ed) & (yy < cy - 0.08 * ed)
    mouth_box = (np.abs(xx - cx) < 0.28 * ed) & (yy > cy + 0.40 * ed) & (yy < cy + 0.84 * ed)

    # Measure THIS character's own cheek/nose skin median so bangs exclusion works for ANY hair color!
    cheek_sample = (
        (np.abs(xx - cx) < 0.48 * ed)
        & (yy > cy + 0.14 * ed)
        & (yy < cy + 0.52 * ed)
        & (~in_eye_box)
        & (~mouth_box)
        & (warped_concept_a > 200)
    )
    if cheek_sample.sum() > 50:
        skin_med = np.median(rgb_f[cheek_sample], axis=0)
    else:
        skin_med = np.array([235.0, 210.0, 198.0], dtype=np.float32)

    skin_dist = np.linalg.norm(rgb_f - skin_med[None, None, :], axis=-1)
    is_hair_perimeter = (
        (skin_dist > 44.0)
        & ((yy < cy - 0.38 * ed) | (np.abs(xx - cx) > 0.66 * ed))
        & (~in_eye_box)
        & (~glabella_box)
        & (~mouth_box)
    )

    hair_excl = cv2.dilate(is_hair_perimeter.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(np.float32)
    hair_excl = cv2.GaussianBlur(hair_excl, (7, 7), 2.0)

    a_erode = cv2.erode((warped_concept_a > 200).astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1).astype(np.float32)
    a_erode = cv2.GaussianBlur(a_erode, (9, 9), 2.5)

    face_mask = np.clip(ell_mask * (1.0 - hair_excl) * a_erode, 0.0, 1.0)
    feature_boost = cv2.GaussianBlur((in_eye_box | glabella_box | mouth_box).astype(np.float32), (7, 7), 1.6)
    face_mask = np.clip(np.maximum(face_mask, feature_boost * (1.0 - 0.65 * hair_excl) * a_erode), 0.0, 1.0)

    # Universal wet eye gloss mask (vivid iris of any hue + dark pupil + bright sclera)
    is_iris = ((chroma > 22.0) | (luma < 95.0)) & (skin_dist > 32.0) & in_eye_box
    is_sclera = (luma > 205.0) & (chroma < 28.0) & in_eye_box
    eye_gloss = cv2.GaussianBlur((is_iris | is_sclera).astype(np.float32), (5, 5), 1.2)

    return face_mask.astype(np.float32), np.clip(eye_gloss, 0.0, 1.0).astype(np.float32)


def export_blend_with_blender(glb_path: Path, blend_path: Path, blender_exe: Path) -> None:
    """Import final GLB into Blender, pack textures, verify clean import, and save .blend."""
    py_code = f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=r"{glb_path}")
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
assert meshes, "No mesh imported!"
for o in meshes:
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=r"{blend_path}")
print(f"BLEND_SAVE_OK meshes={{len(meshes)}} verts={{len(meshes[0].data.vertices)}} faces={{len(meshes[0].data.polygons)}}")
"""
    res = subprocess.run([str(blender_exe), "--background", "--python-expr", py_code], capture_output=True, text=True)
    if res.returncode != 0 or "BLEND_SAVE_OK" not in res.stdout:
        raise RuntimeError(f"Blender .blend export failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
    for line in res.stdout.splitlines():
        if "BLEND_SAVE_OK" in line:
            print(line, flush=True)


def main() -> int:
    t_wall = time.perf_counter()
    timings: Dict[str, float] = {}
    ap = argparse.ArgumentParser(description="Universal 100% GPU Character Face Projection & PBR Polish")
    ap.add_argument("--in-glb", type=Path, required=True, help="Input TRELLIS.2 GLB")
    ap.add_argument("--concept-rgba", type=Path, required=True, help="Clean RGBA front-view character concept PNG")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    ap.add_argument("--out-name", type=str, default="character_polished", help="Output filename stem")
    ap.add_argument("--min-comp-ratio", type=float, default=0.0055)
    ap.add_argument("--min-comp-faces", type=int, default=1600)
    ap.add_argument("--already-repaired", action="store_true")
    ap.add_argument("--blender", type=Path, default=None, help="Optional path to blender executable for .blend export")
    ap.add_argument("--skip-blend", action="store_true", help="Skip packed .blend export")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load GLB + textures
    t0 = time.perf_counter()
    print(f"[1/6] Loading {args.in_glb} ...", flush=True)
    sc = trimesh.load(str(args.in_glb))
    m = list(sc.geometry.values())[0] if isinstance(sc, trimesh.Scene) else sc
    v_raw = np.asarray(m.vertices, dtype=np.float32)
    f_raw = np.asarray(m.faces, dtype=np.int32)
    uv_raw = np.asarray(m.visual.uv, dtype=np.float32)
    mat = m.visual.material
    bc_img = mat.baseColorTexture.convert("RGBA")
    bc_rgba = np.array(bc_img)
    tex_h, tex_w = bc_rgba.shape[:2]

    mr_tex = getattr(mat, "metallicRoughnessTexture", None)
    if mr_tex is not None:
        mr_arr = np.array(mr_tex.convert("RGB").resize((tex_w, tex_h), Image.Resampling.BILINEAR))
        orig_rough_u8 = mr_arr[:, :, 1].copy()
        orig_metal_u8 = mr_arr[:, :, 2].copy()
    else:
        orig_rough_u8 = np.full((tex_h, tex_w), 172, dtype=np.uint8)
        orig_metal_u8 = np.zeros((tex_h, tex_w), dtype=np.uint8)
    timings["load_glb_s"] = round(time.perf_counter() - t0, 3)

    # 2. Welded component cleanup + smooth normals
    t0 = time.perf_counter()
    print("[2/6] Cleaning floating micro-components & computing smooth normals ...", flush=True)
    v, f, uv, vn, clean_info = clean_geometry_and_smooth_normals(
        v_raw, f_raw, uv_raw,
        min_comp_ratio=args.min_comp_ratio,
        min_comp_faces=args.min_comp_faces,
        already_repaired=args.already_repaired,
    )
    print(f"  GEO_CLEAN: {json.dumps(clean_info)}", flush=True)
    timings["geo_prep_s"] = round(time.perf_counter() - t0, 3)

    # 3. Rasterize 4K UV geometry buffers on CUDA
    t0 = time.perf_counter()
    print(f"[3/6] Rasterizing {tex_w}x{tex_h} UV geometry buffers via nvdiffrast CUDA ...", flush=True)
    ctx = dr.RasterizeCudaContext()
    uv_clip = np.stack([uv[:, 0] * 2.0 - 1.0, (1.0 - uv[:, 1]) * 2.0 - 1.0, np.zeros(len(uv)), np.ones(len(uv))], axis=-1).astype(np.float32)
    uv_clip_t = torch.from_numpy(uv_clip).unsqueeze(0).cuda()
    faces_t = torch.from_numpy(f).cuda()
    v_t = torch.from_numpy(v).unsqueeze(0).cuda()
    vn_t = torch.from_numpy(vn).unsqueeze(0).cuda()

    rast_uv = torch.zeros((1, tex_h, tex_w, 4), device="cuda", dtype=torch.float32)
    for i in range(0, f.shape[0], 100000):
        rc, _ = dr.rasterize(ctx, uv_clip_t, faces_t[i : i + 100000], resolution=[tex_h, tex_w])
        mk = rc[..., 3:4] > 0
        rc[..., 3:4] += i
        rast_uv = torch.where(mk, rc, rast_uv)

    uv_mask = (rast_uv[0, ..., 3] > 0).cpu().numpy()
    pos_uv = dr.interpolate(v_t, rast_uv, faces_t)[0][0].cpu().numpy()
    norm_uv = dr.interpolate(vn_t, rast_uv, faces_t)[0][0].cpu().numpy()
    norm_uv = norm_uv / np.maximum(np.linalg.norm(norm_uv, axis=-1, keepdims=True), 1e-8)
    del uv_clip_t, faces_t, v_t, vn_t, rast_uv
    torch.cuda.empty_cache()

    bc_rgb = bc_rgba[:, :, :3].copy()
    timings["uv_raster_s"] = round(time.perf_counter() - t0, 3)

    # 4. Orthographic front view & universal eye-anchored registration
    t0 = time.perf_counter()
    print("[4/6] Rendering 1024x1024 ortho front view & registering concept art ...", flush=True)
    ortho = render_ortho_front(ctx, v, f, uv, vn, bc_rgb, res=1024, sign_z=1.0)
    ry_all, _ = np.where(ortho["mask"])
    r_y0, r_y1 = int(ry_all.min()), int(ry_all.max())
    r_h = r_y1 - r_y0
    try:
        dst_eyes = detect_two_eyes(ortho["rgb"], ortho["mask"], (r_y0 + int(0.075 * r_h), r_y0 + int(0.155 * r_h)))
    except RuntimeError:
        print("  +Z eyes not found -> flipping front camera to -Z", flush=True)
        ortho = render_ortho_front(ctx, v, f, uv, vn, bc_rgb, res=1024, sign_z=-1.0)
        ry_all, _ = np.where(ortho["mask"])
        r_y0, r_y1 = int(ry_all.min()), int(ry_all.max())
        r_h = r_y1 - r_y0
        dst_eyes = detect_two_eyes(ortho["rgb"], ortho["mask"], (r_y0 + int(0.075 * r_h), r_y0 + int(0.155 * r_h)))

    con_im = Image.open(args.concept_rgba).convert("RGBA")
    con_arr = np.array(con_im)
    con_rgb = con_arr[:, :, :3]
    con_a = con_arr[:, :, 3]
    cy_all, _ = np.where(con_a > 128)
    c_y0, c_y1 = int(cy_all.min()), int(cy_all.max())
    c_h = c_y1 - c_y0
    src_eyes = detect_two_eyes(con_rgb, con_a > 128, (c_y0 + int(0.075 * c_h), c_y0 + int(0.155 * c_h)))
    print(f"  Concept eyes: L={src_eyes[0].round(1).tolist()} R={src_eyes[1].round(1).tolist()}", flush=True)
    print(f"  3D front eyes: L={dst_eyes[0].round(1).tolist()} R={dst_eyes[1].round(1).tolist()}", flush=True)

    M_head, head_score = refine_head_affine(con_rgb, con_a, ortho["rgb"], ortho["mask"], src_eyes, dst_eyes)
    print(f"  Head registration score={head_score:.4f}", flush=True)

    warped_head_rgb = cv2.warpAffine(con_rgb, M_head, (1024, 1024), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0))
    warped_head_a = cv2.warpAffine(con_a, M_head, (1024, 1024), flags=cv2.INTER_LINEAR, borderValue=0)
    face_mask_1024, eye_gloss_1024 = build_face_interior_and_eye_masks(warped_head_rgb, warped_head_a, dst_eyes)

    # Save mandatory alignment gate image `face_align_overlay.jpg`
    md = 0.5 * (dst_eyes[0] + dst_eyes[1])
    ed = float(np.linalg.norm(dst_eyes[1] - dst_eyes[0]))
    hx0, hx1 = max(0, int(md[0] - 2.0 * ed)), min(1024, int(md[0] + 2.0 * ed))
    hy0, hy1 = max(0, int(md[1] - 2.2 * ed)), min(1024, int(md[1] + 2.0 * ed))
    r_f = ortho["rgb"][hy0:hy1, hx0:hx1]
    c_f = warped_head_rgb[hy0:hy1, hx0:hx1]
    blend_f = (0.5 * r_f.astype(np.float32) + 0.5 * c_f.astype(np.float32)).astype(np.uint8)
    er = cv2.Canny(cv2.cvtColor(r_f, cv2.COLOR_RGB2GRAY), 40, 120)
    ec = cv2.Canny(cv2.cvtColor(c_f, cv2.COLOR_RGB2GRAY), 40, 120)
    edge_vis = np.zeros_like(r_f)
    edge_vis[:, :, 0] = er
    edge_vis[:, :, 1] = ec
    edge_vis[:, :, 2] = ec
    fm_crop = face_mask_1024[hy0:hy1, hx0:hx1, None]
    mask_vis = np.clip(c_f.astype(np.float32) * (0.35 + 0.65 * fm_crop), 0, 255).astype(np.uint8)

    tile = 256
    ov = Image.new("RGB", (tile * 5, tile), (20, 20, 24))
    draw = ImageDraw.Draw(ov)
    for idx, (lbl, img_np) in enumerate([
        ("3D Front Face", r_f),
        ("Registered Concept", c_f),
        ("50/50 Blend", blend_f),
        ("Edges (R=3D, C=2D)", edge_vis),
        ("Adaptive Face Mask", mask_vis),
    ]):
        ov.paste(Image.fromarray(img_np).resize((tile, tile), Image.Resampling.LANCZOS), (idx * tile, 0))
        draw.rectangle([idx * tile + 4, 4, idx * tile + 156, 22], fill=(12, 12, 16))
        draw.text((idx * tile + 8, 7), lbl, fill=(245, 245, 245))
    align_path = out_dir / "face_align_overlay.jpg"
    ov.save(align_path, quality=92)
    print(f"  Saved alignment gate check: {align_path}", flush=True)
    timings["register_s"] = round(time.perf_counter() - t0, 3)

    # 5. 100% GPU Z-Buffered 4K UV Face Projection & Universal PBR Roughness Polish
    t0 = time.perf_counter()
    print("[5/6] Baking 100% GPU 4K face projection & dielectric PBR calibration ...", flush=True)
    con_2x_im = con_im.convert("RGB").resize((con_im.width * 2, con_im.height * 2), Image.Resampling.LANCZOS)
    con_2x_im = con_2x_im.filter(ImageFilter.UnsharpMask(radius=1.0, percent=65, threshold=2))
    con_2x = np.array(con_2x_im).astype(np.float32)

    r_skin = ortho["rgb"].astype(np.float32)
    c_skin = warped_head_rgb.astype(np.float32)
    ring = (face_mask_1024 > 0.15) & (face_mask_1024 < 0.85) & ortho["mask"] & (c_skin.mean(-1) > 150) & (r_skin.mean(-1) > 120)
    if ring.sum() > 80:
        med_r = np.median(r_skin[ring], axis=0)
        med_c = np.median(c_skin[ring], axis=0)
        skin_gain_exact = np.clip(med_r / np.maximum(med_c, 1.0), 0.85, 1.08)
    else:
        skin_gain_exact = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    sign_z = float(ortho["sign_z"])
    cx_o, cy_o, hs_o = float(ortho["cx"]), float(ortho["cy"]), float(ortho["half_span"])
    res_o = float(ortho["res"])
    fg_idx = np.where(uv_mask)

    def _ss_t(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
        t = ((x - e0) / max(e1 - e0, 1e-6)).clamp(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    def _gs_t(src_np: np.ndarray, px_t: torch.Tensor, py_t: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
        is_2d = src_np.ndim == 2
        if is_2d:
            h, w = src_np.shape
            src_t = torch.from_numpy(src_np.astype(np.float32, copy=False)).cuda().unsqueeze(0).unsqueeze(0)
            c = 1
        else:
            h, w, c = src_np.shape
            src_t = torch.from_numpy(src_np.astype(np.float32, copy=False)).cuda().permute(2, 0, 1).unsqueeze(0).contiguous()
        n = int(px_t.numel())
        row_w = 4096
        rows = (n + row_w - 1) // row_w
        pad = rows * row_w - n
        gx = (px_t / max(float(w - 1), 1.0)) * 2.0 - 1.0
        gy = (py_t / max(float(h - 1), 1.0)) * 2.0 - 1.0
        if pad > 0:
            gx = F.pad(gx, (0, pad), value=-2.0)
            gy = F.pad(gy, (0, pad), value=-2.0)
        grid = torch.stack([gx, gy], dim=-1).view(1, rows, row_w, 2)
        sampled = F.grid_sample(src_t, grid, mode=mode, padding_mode="zeros", align_corners=True)
        out = sampled[0].permute(1, 2, 0).reshape(-1, c)[:n]
        return out[:, 0] if is_2d else out

    with torch.no_grad():
        P_t = torch.from_numpy(pos_uv[fg_idx]).cuda()
        N_t = torch.from_numpy(norm_uv[fg_idx]).cuda()
        fg_t = torch.from_numpy(bc_rgb[fg_idx].astype(np.float32)).cuda()
        fg_rough_t = torch.from_numpy(orig_rough_u8[fg_idx].astype(np.float32)).cuda()
        fg_metal_t = torch.from_numpy(orig_metal_u8[fg_idx].astype(np.float32)).cuda()

        px_t = ((P_t[:, 0] - cx_o) / hs_o * 0.5 + 0.5) * (res_o - 1.0)
        py_t = (-(P_t[:, 1] - cy_o) / hs_o * 0.5 + 0.5) * (res_o - 1.0)
        pz_t = P_t[:, 2] * sign_z
        nf_t = N_t[:, 2] * sign_z
        in_b = (px_t >= 1.0) & (px_t <= res_o - 2.0) & (py_t >= 1.0) & (py_t <= res_o - 2.0)

        z_buf = _gs_t(ortho["depth_z"], px_t, py_t, mode="nearest")
        w_face = _gs_t(face_mask_1024, px_t, py_t, mode="bilinear")
        w_eye = _gs_t(eye_gloss_1024, px_t, py_t, mode="bilinear")

        M_head_inv = cv2.invertAffineTransform(M_head)
        sx_t = (float(M_head_inv[0, 0]) * px_t + float(M_head_inv[0, 1]) * py_t + float(M_head_inv[0, 2])) * 2.0
        sy_t = (float(M_head_inv[1, 0]) * px_t + float(M_head_inv[1, 1]) * py_t + float(M_head_inv[1, 2])) * 2.0
        sh_t = _gs_t(con_2x, sx_t, sy_t, mode="bicubic").clamp(0.0, 255.0)

        vis_f = (in_b & ((z_buf - pz_t) < 0.0032) & (z_buf > -1e8)).float()
        w_nf = _ss_t(0.35, 0.68, nf_t)
        alpha_face_t = w_face * w_nf * vis_f
        eye_w_vis_t = w_eye * w_nf * vis_f

        # Soft skin-ring color harmonization (leaves eyes untouched)
        gain_t = torch.from_numpy((0.45 * skin_gain_exact + 0.55).astype(np.float32)).cuda()[None, :]
        is_non_eye = (w_eye < 0.2).unsqueeze(-1)
        sh_t = torch.where(is_non_eye, (sh_t * gain_t).clamp(0.0, 255.0), sh_t)

        fg_blended_t = fg_t * (1.0 - alpha_face_t.unsqueeze(-1)) + sh_t * alpha_face_t.unsqueeze(-1)

        # Universal dielectric PBR roughness polish:
        # 1) Preserve true metals (metallic >= 64), clamp unrealistic plastic gloss on non-metals to >= 0.48
        is_dielectric = fg_metal_t < 64.0
        fg_rough_t = torch.where(is_dielectric, fg_rough_t.clamp(min=122.0, max=235.0), fg_rough_t)
        # 2) Porcelain matte-satin face skin (0.64) + crisp wet eye gloss (0.16)
        fg_rough_t = fg_rough_t * (1.0 - alpha_face_t) + 164.0 * alpha_face_t
        fg_rough_t = fg_rough_t * (1.0 - eye_w_vis_t) + 41.0 * eye_w_vis_t
        # Ensure projected face/eyes stay strictly dielectric (metallic = 0)
        fg_metal_t = fg_metal_t * (1.0 - alpha_face_t)

        n_face_tx = int((alpha_face_t > 0.5).sum().item())
        n_eye_tx = int((eye_w_vis_t > 0.3).sum().item())

        bc_out_u8 = bc_rgb.copy()
        bc_out_u8[fg_idx] = fg_blended_t.clamp(0.0, 255.0).round().to(torch.uint8).cpu().numpy()
        rough_u8 = np.full((tex_h, tex_w), 172, dtype=np.uint8)
        rough_u8[fg_idx] = fg_rough_t.clamp(35.0, 238.0).round().to(torch.uint8).cpu().numpy()
        metal_u8 = np.zeros((tex_h, tex_w), dtype=np.uint8)
        metal_u8[fg_idx] = fg_metal_t.clamp(0.0, 255.0).round().to(torch.uint8).cpu().numpy()
        del P_t, N_t, fg_t, fg_rough_t, fg_metal_t, px_t, py_t, pz_t, nf_t, sh_t, fg_blended_t
        torch.cuda.empty_cache()

    timings["gpu_project_s"] = round(time.perf_counter() - t0, 3)

    # 100% CUDA FP16 UV margin dilation (~200 ms vs ~80 s CPU cv2.inpaint!)
    t0 = time.perf_counter()
    bc_out_u8 = cuda_uv_dilate_fp16(bc_out_u8, uv_mask, iters=16)
    rough_u8 = cuda_uv_dilate_fp16(rough_u8, uv_mask, iters=12, fallback_val=172.0)
    metal_u8 = cuda_uv_dilate_fp16(metal_u8, uv_mask, iters=12, fallback_val=0.0)
    torch.cuda.synchronize()
    timings["gpu_dilate_s"] = round(time.perf_counter() - t0, 3)

    alpha_full = np.full((tex_h, tex_w, 1), 255, dtype=np.uint8)
    bc_final_rgba = np.concatenate([bc_out_u8, alpha_full], axis=-1)
    mr_final_rgb = np.stack([np.zeros_like(rough_u8), rough_u8, metal_u8], axis=-1)

    print(
        f"  Projected face texels (>0.5): {n_face_tx:,} | eye gloss texels: {n_eye_tx:,} | "
        f"gpu_dilate={timings['gpu_dilate_s']*1000:.1f} ms",
        flush=True,
    )

    # 6. Export perfected GLB & optional packed .blend
    t0 = time.perf_counter()
    print("[6/6] Exporting polished PBR GLB ...", flush=True)
    pbr_mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(bc_final_rgba, mode="RGBA"),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(mr_final_rgb, mode="RGB"),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    out_mesh = trimesh.Trimesh(
        vertices=v,
        faces=f,
        vertex_normals=vn,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=pbr_mat),
    )

    glb_out = out_dir / f"{args.out_name}.glb"
    export_glb_fast_png(out_mesh, glb_out)
    timings["glb_export_s"] = round(time.perf_counter() - t0, 3)
    timings["polish_core_total_s"] = round(time.perf_counter() - t_wall, 3)
    print(
        f"GLB_EXPORT_OK {glb_out} ({glb_out.stat().st_size} B, verts={len(v)}, faces={len(f)}) "
        f"in {timings['polish_core_total_s']:.2f}s",
        flush=True,
    )

    blender_exe = None if args.skip_blend else find_blender(args.blender)
    if blender_exe is not None:
        t0 = time.perf_counter()
        blend_out = out_dir / f"{args.out_name}.blend"
        export_blend_with_blender(glb_out, blend_out, blender_exe)
        timings["blend_export_s"] = round(time.perf_counter() - t0, 3)
        print(f"BLEND_EXPORT_OK {blend_out} ({blend_out.stat().st_size} B)", flush=True)

    timings["wall_total_s"] = round(time.perf_counter() - t_wall, 3)
    (out_dir / "polish_telemetry.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print(f"POLISH_TIMINGS: {json.dumps(timings)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
