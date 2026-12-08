"""6-View + 1:1 Macro Face Audit Renderer for 3D Characters (Blender Cycles + PIL Stitcher).

Usage:
  1) Render views in Blender (auto-selects OptiX -> CUDA -> CPU):
     blender --background --factory-startup --python character/render_audit.py -- \
         --glb <in.glb> --out-dir <dir> --prefix <name> --samples 48
  2) Stitch 3x2 contact sheet (1278x852) + 512x512 1:1 face macro in Python:
     python -X utf8 character/render_audit.py --stitch \
         --out-dir <dir> --prefix <name> --out-jpg <sheet.jpg> --macro-jpg <macro.jpg>
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

VIEW_LABELS = [
    "1. Front Full",
    "2. Front 3/4 R",
    "3. Back 3/4 L",
    "4. Face Macro Front",
    "5. Face Macro 3/4 R",
    "6. Face Macro 3/4 L",
]


def run_stitch(argv: list[str]) -> int:
    from PIL import Image, ImageDraw

    ap = argparse.ArgumentParser()
    ap.add_argument("--stitch", action="store_true")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out-jpg", required=True)
    ap.add_argument("--macro-jpg", required=True)
    ap.add_argument("--keep-temp", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    imgs = []
    for i in range(6):
        p = out_dir / f"_audit_{args.prefix}_{i}.png"
        if not p.is_file():
            raise FileNotFoundError(f"Missing rendered view: {p}")
        imgs.append(Image.open(p).convert("RGB"))

    macro_im = imgs[3].resize((512, 512), Image.Resampling.LANCZOS)
    Path(args.macro_jpg).parent.mkdir(parents=True, exist_ok=True)
    macro_im.save(args.macro_jpg, quality=94)

    tile = 426
    sheet = Image.new("RGB", (tile * 3, tile * 2), (26, 27, 30))
    draw = ImageDraw.Draw(sheet)
    for idx, (im, label) in enumerate(zip(imgs, VIEW_LABELS)):
        r, c = divmod(idx, 3)
        x0, y0 = c * tile, r * tile
        sheet.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0))
        draw.rectangle([x0 + 6, y0 + 6, x0 + 186, y0 + 26], fill=(18, 19, 22))
        draw.text((x0 + 12, y0 + 10), label, fill=(242, 244, 248))

    Path(args.out_jpg).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out_jpg, quality=92)

    if not args.keep_temp:
        for i in range(6):
            p = out_dir / f"_audit_{args.prefix}_{i}.png"
            if p.is_file():
                p.unlink()

    print(
        f"STITCH_OK sheet={args.out_jpg} ({Path(args.out_jpg).stat().st_size} B, {sheet.size}) | "
        f"macro={args.macro_jpg} ({Path(args.macro_jpg).stat().st_size} B, {macro_im.size})",
        flush=True,
    )
    return 0


def run_blender(argv: list[str]) -> int:
    import bpy
    from mathutils import Vector

    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--samples", type=int, default=48)
    args = ap.parse_args(argv)

    glb_path = os.path.abspath(args.glb)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    used_gpu = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type == dev_type]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = d.type == dev_type
                    scene.cycles.device = "GPU"
                    used_gpu = True
                    break
            except Exception:
                continue
    except Exception:
        pass
    if not used_gpu:
        scene.cycles.device = "CPU"

    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 640
    scene.render.resolution_y = 640
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.14, 0.15, 0.18, 1.0)
        bg.inputs[1].default_value = 1.0

    bpy.ops.import_scene.gltf(filepath=glb_path)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    assert meshes, f"No mesh objects imported from {glb_path}"

    bpy.context.view_layer.update()
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    total_verts = 0
    total_faces = 0
    for o in meshes:
        total_verts += len(o.data.vertices)
        total_faces += len(o.data.polygons)
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            mins.x = min(mins.x, wc.x); mins.y = min(mins.y, wc.y); mins.z = min(mins.z, wc.z)
            maxs.x = max(maxs.x, wc.x); maxs.y = max(maxs.y, wc.y); maxs.z = max(maxs.z, wc.z)

    center = (mins + maxs) * 0.5
    size = maxs - mins
    radius = max(size.length * 0.5, 0.1)
    height = max(size.z, 0.1)

    bpy.ops.mesh.primitive_circle_add(
        vertices=96,
        radius=12.0 * radius,
        fill_type="NGON",
        location=(center.x, center.y, mins.z - 0.0005),
    )
    floor_obj = bpy.context.active_object
    floor_obj.name = "StudioFloor"
    floor_mat = bpy.data.materials.new("StudioFloorMat")
    floor_mat.use_nodes = True
    f_bsdf = floor_mat.node_tree.nodes.get("Principled BSDF")
    if f_bsdf:
        f_bsdf.inputs["Base Color"].default_value = (0.11, 0.12, 0.145, 1.0)
        f_bsdf.inputs["Roughness"].default_value = 0.96
        if "Specular IOR Level" in f_bsdf.inputs:
            f_bsdf.inputs["Specular IOR Level"].default_value = 0.03
    floor_obj.data.materials.append(floor_mat)

    def add_light(name: str, loc: Vector, energy: float, lsize: float, target: Vector, color=(1.0, 1.0, 1.0)):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.shape = "DISK"
        ldata.energy = energy
        ldata.size = lsize
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()

    add_light("Key", center + Vector((2.1 * radius, -2.5 * radius, 2.0 * radius)), 220.0 * radius * radius, 1.8 * radius, center, (1.0, 0.98, 0.94))
    add_light("Fill", center + Vector((-2.4 * radius, -2.0 * radius, 1.4 * radius)), 75.0 * radius * radius, 1.8 * radius, center, (0.88, 0.93, 1.0))
    add_light("FrontSoft", center + Vector((0.0, -2.5 * radius, 0.65 * radius)), 42.0 * radius * radius, 1.1 * radius, center + Vector((0, 0, height * 0.3)), (1.0, 0.99, 0.98))
    add_light("Rim", center + Vector((0.4 * radius, 2.6 * radius, 1.9 * radius)), 195.0 * radius * radius, 1.5 * radius, center, (0.95, 0.98, 1.0))

    cam_data = bpy.data.cameras.new("AuditCam")
    cam_obj = bpy.data.objects.new("AuditCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    dist = radius * 2.75
    face_tgt = Vector((center.x, center.y, mins.z + height * 0.855))
    macro_r = height * 0.72
    ang = math.radians(30.0)

    views = [
        (center + Vector((0.0, -dist, height * 0.05)), center, 50.0),
        (center + Vector((dist * 0.68, -dist * 0.73, height * 0.10)), center, 50.0),
        (center + Vector((-dist * 0.68, dist * 0.73, height * 0.12)), center, 50.0),
        (face_tgt + Vector((0.0, -macro_r, height * 0.005)), face_tgt, 85.0),
        (face_tgt + Vector((macro_r * math.sin(ang), -macro_r * math.cos(ang), height * 0.015)), face_tgt, 85.0),
        (face_tgt + Vector((-macro_r * math.sin(ang), -macro_r * math.cos(ang), height * 0.015)), face_tgt, 85.0),
    ]

    for idx, (loc, tgt, lens) in enumerate(views):
        cam_data.lens = lens
        cam_obj.location = loc
        cam_obj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = os.path.join(out_dir, f"_audit_{args.prefix}_{idx}.png")
        bpy.ops.render.render(write_still=True)

    print(
        f"AUDIT_RENDER_OK {out_dir} | prefix={args.prefix} | "
        f"meshes={len(meshes)} verts={total_verts} faces={total_faces} "
        f"size=({size.x:.3f}, {size.y:.3f}, {size.z:.3f})",
        flush=True,
    )
    return 0


def main() -> int:
    if "--stitch" in sys.argv:
        return run_stitch(sys.argv[1:])
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return run_blender(argv)


if __name__ == "__main__":
    raise SystemExit(main())
