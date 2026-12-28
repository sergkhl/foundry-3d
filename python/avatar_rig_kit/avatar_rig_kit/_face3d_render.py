"""Blender-only EEVEE diagnostic plates and contact sheets for face QA."""

from __future__ import annotations

import math
import os
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from ._face3d_texture import encode_png, read_image_u8

# Tiny 5x7 uppercase/symbol bitmap font for dependency-free sheet labels.
FONT_5X7 = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00100", "00100"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    ",": ("00000", "00000", "00000", "00000", "00000", "00100", "01000"),
}


def write_png_rgb(path, rgb):
    Path(path).write_bytes(encode_png(rgb[::-1]))


def draw_label(img: np.ndarray, text: str, x: int = 8, y: int = 8, scale: int = 2) -> None:
    """Draw readable banner label onto an (H, W, 3) uint8 tile."""
    h, w, _ = img.shape
    s = text.upper()[:42]
    bar_h = 7 * scale + 10
    y0, y1 = max(0, y - 4), min(h, y - 4 + bar_h)
    img[y0:y1, :, :] = (img[y0:y1, :, :].astype(np.uint16) * 30 // 100).astype(np.uint8)
    cx = x
    for ch in s:
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for ry, row in enumerate(glyph):
            for rx, bit in enumerate(row):
                if bit == "1":
                    py0, py1 = y + ry * scale, y + (ry + 1) * scale
                    px0, px1 = cx + rx * scale, cx + (rx + 1) * scale
                    if 0 <= py0 < h and 0 <= px0 < w:
                        img[py0 : min(py1, h), px0 : min(px1, w)] = (242, 245, 250)
        cx += 6 * scale
        if cx + 6 * scale >= w:
            break


def load_png_rgb(path):
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        return read_image_u8(image)[::-1]
    finally:
        bpy.data.images.remove(image)


def _studio(tile_px, quick, precheck=False):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 8 if quick else 16
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = tile_px
    scene.render.resolution_y = tile_px
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"

    # Neutral bright studio lighting so face details & subtle creases read cleanly
    world = bpy.data.worlds.new("QAWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.20, 0.22, 0.26, 1.0)
        bg.inputs[1].default_value = 0.9

    for obj in list(scene.objects):
        if obj.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(obj, do_unlink=True)

    lights = (
        [("Key", (62, 0, 32), 2.8), ("Fill", (78, 0, -34), 1.1), ("Rim", (110, 0, 155), 0.7)]
        if precheck
        else [
            ("QA_Key", (68, 0, 18), 2.3),
            ("QA_Fill", (78, 0, -28), 1.5),
            ("QA_Rim", (115, 0, 160), 0.7),
        ]
    )
    for name, rot_deg, energy in lights:
        ld = bpy.data.lights.new(name, "SUN")
        ld.energy = energy
        ld.use_shadow = False
        lo = bpy.data.objects.new(name, ld)
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lo)

    cam_d = bpy.data.cameras.new("QACam")
    cam_d.lens = 85.0
    cam = bpy.data.objects.new("QACam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam

    return scene, cam, cam_d


def render_sheets(mesh_obj, base_info: dict, out_dir: str, tile_px: int = 512, quick: bool = False):
    """Render three labelled 4x4 sheets of expressions, visemes and eye poses."""
    scene, cam, cam_d = _studio(tile_px, quick)

    def aim(pos, target, lens=85.0):
        cam_d.lens = lens
        cam.location = Vector(pos)
        cam.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()

    # Create hide-masks via Mask modifier vertex groups (hair/glasses hiding without altering mesh!)
    parts = base_info["parts"]
    n_verts = len(mesh_obj.data.vertices)
    all_idx = set(range(n_verts))
    hide_glasses_set = set(parts["glasses"])
    hide_hair_glasses_set = set(parts["glasses"] + parts["hairpins"] + parts["hair_ears"])
    face_shell_only_set = set(parts["head_shell"])

    vg_noglasses = mesh_obj.vertex_groups.new(name="_qa_keep_noglasses")
    vg_noglasses.add(sorted(all_idx - hide_glasses_set), 1.0, "REPLACE")
    vg_nohair = mesh_obj.vertex_groups.new(name="_qa_keep_nohair")
    vg_nohair.add(sorted(all_idx - hide_hair_glasses_set), 1.0, "REPLACE")
    vg_shell = mesh_obj.vertex_groups.new(name="_qa_keep_shell")
    vg_shell.add(sorted(face_shell_only_set), 1.0, "REPLACE")

    mask_mod = mesh_obj.modifiers.new("_qa_mask", "MASK")
    mask_mod.show_render = False
    mask_mod.show_viewport = False

    sk = mesh_obj.data.shape_keys

    def set_pose(weights: dict[str, float]):
        if sk:
            for kb in sk.key_blocks:
                if kb.name != "Basis":
                    kb.value = float(weights.get(kb.name, 0.0))

    tmp_tile = os.path.join(out_dir, "_tile_tmp.png")
    hf = base_info["head_frame"]
    hcx, fy = hf["head_cx"], hf["front_y"]
    fz, ez, mz = hf["face_z"], hf["eye_z"], hf["mouth_z"]
    t_head = (hcx, fy + 0.075, fz)
    cam_front = (hcx, fy - 0.52, fz)
    cam_3q = (hcx + 0.34, fy - 0.44, fz + 0.018)
    cam_side = (hcx + 0.64, fy + 0.075, fz)
    cam_eye_l = (hcx + 0.050, fy - 0.24, ez)
    cam_mouth = (hcx, fy - 0.21, mz)

    def shoot(
        label: str, weights: dict[str, float], view: str = "front", mask_mode: str = "none"
    ) -> np.ndarray:
        set_pose(weights)
        if body := base_info.get("body_obj"):
            body.hide_render = mask_mode in {"nohair", "shell"}
        if mask_mode == "none":
            mask_mod.show_render = False
        elif mask_mode == "noglasses":
            mask_mod.vertex_group = vg_noglasses.name
            mask_mod.show_render = True
        elif mask_mode == "nohair":
            mask_mod.vertex_group = vg_nohair.name
            mask_mod.show_render = True
        elif mask_mode == "shell":
            mask_mod.vertex_group = vg_shell.name
            mask_mod.show_render = True

        if view == "front":
            aim(cam_front, t_head, 85.0)
        elif view == "3q":
            aim(cam_3q, t_head, 85.0)
        elif view == "side":
            aim(cam_side, t_head, 85.0)
        elif view == "eye_l":
            aim(cam_eye_l, (hcx + 0.050, fy + 0.035, ez), 110.0)
        elif view == "mouth":
            aim(cam_mouth, (hcx, fy + 0.025, mz), 110.0)

        bpy.context.view_layer.update()
        scene.render.filepath = tmp_tile
        bpy.ops.render.render(write_still=True)
        img = load_png_rgb(tmp_tile)
        draw_label(img, label, scale=2 if tile_px >= 480 else 1)
        return img

    sheets_spec = [
        (
            "qa_neutral_and_eyes.png",
            [
                ("NEUTRAL FRONT", {}, "front", "none"),
                ("NEUTRAL 3/4", {}, "3q", "none"),
                ("NEUTRAL SIDE", {}, "side", "none"),
                ("NEUTRAL SHELL (SCLERA/LIP)", {}, "front", "shell"),
                ("BLINK BOTH FRONT", {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0}, "front", "none"),
                ("BLINK BOTH 3/4", {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0}, "3q", "none"),
                ("BLINK BOTH NO-GLASSES", {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0}, "front", "noglasses"),
                ("WINK LEFT (L=1)", {"eyeBlinkLeft": 1.0}, "front", "none"),
                ("EYE WIDE L+R", {"eyeWideLeft": 1.0, "eyeWideRight": 1.0}, "front", "none"),
                ("EYE SQUINT L+R", {"eyeSquintLeft": 1.0, "eyeSquintRight": 1.0}, "front", "none"),
                ("GAZE LEFT (OUT-L IN-R)", {"eyeLookOutLeft": 1.0, "eyeLookInRight": 1.0}, "front", "none"),
                ("GAZE RIGHT (IN-L OUT-R)", {"eyeLookInLeft": 1.0, "eyeLookOutRight": 1.0}, "front", "none"),
                ("GAZE UP L+R", {"eyeLookUpLeft": 1.0, "eyeLookUpRight": 1.0}, "front", "none"),
                ("GAZE DOWN L+R", {"eyeLookDownLeft": 1.0, "eyeLookDownRight": 1.0}, "front", "none"),
                (
                    "GAZE LEFT NO-GLASSES",
                    {"eyeLookOutLeft": 1.0, "eyeLookInRight": 1.0},
                    "front",
                    "noglasses",
                ),
                ("CLOSEUP EYE-L GAZE OUT", {"eyeLookOutLeft": 1.0}, "eye_l", "noglasses"),
            ],
        ),
        (
            "qa_mouth_and_visemes.png",
            [
                ("JAWOPEN 1.0 FRONT", {"jawOpen": 1.0}, "front", "none"),
                ("JAWOPEN 1.0 3/4", {"jawOpen": 1.0}, "3q", "none"),
                ("JAWOPEN 1.0 SIDE", {"jawOpen": 1.0}, "side", "none"),
                ("CLOSEUP MOUTH JAWOPEN", {"jawOpen": 0.9}, "mouth", "none"),
                (
                    "VOWEL A (OPEN WIDE)",
                    {"jawOpen": 0.75, "mouthLowerDownLeft": 0.25, "mouthLowerDownRight": 0.25},
                    "front",
                    "none",
                ),
                (
                    "VOWEL I (WIDE SMALL)",
                    {
                        "mouthSmileLeft": 0.55,
                        "mouthSmileRight": 0.55,
                        "mouthStretchLeft": 0.35,
                        "mouthStretchRight": 0.35,
                        "jawOpen": 0.15,
                    },
                    "front",
                    "none",
                ),
                (
                    "VOWEL U (PUCKER)",
                    {"mouthPucker": 0.85, "mouthFunnel": 0.35, "jawOpen": 0.18},
                    "front",
                    "none",
                ),
                (
                    "VOWEL E (MID OPEN)",
                    {
                        "jawOpen": 0.45,
                        "mouthSmileLeft": 0.35,
                        "mouthSmileRight": 0.35,
                        "mouthStretchLeft": 0.25,
                        "mouthStretchRight": 0.25,
                    },
                    "front",
                    "none",
                ),
                ("VOWEL O (ROUND)", {"mouthFunnel": 0.85, "jawOpen": 0.55}, "front", "none"),
                (
                    "SMILE (L+R=1)",
                    {
                        "mouthSmileLeft": 1.0,
                        "mouthSmileRight": 1.0,
                        "cheekSquintLeft": 0.6,
                        "cheekSquintRight": 0.6,
                    },
                    "front",
                    "none",
                ),
                (
                    "FROWN (L+R=1)",
                    {
                        "mouthFrownLeft": 1.0,
                        "mouthFrownRight": 1.0,
                        "browDownLeft": 0.5,
                        "browDownRight": 0.5,
                    },
                    "front",
                    "none",
                ),
                (
                    "GRIN (TEETH)",
                    {
                        "jawOpen": 0.45,
                        "mouthSmileLeft": 0.9,
                        "mouthSmileRight": 0.9,
                        "mouthUpperUpLeft": 0.5,
                        "mouthUpperUpRight": 0.5,
                        "mouthLowerDownLeft": 0.4,
                        "mouthLowerDownRight": 0.4,
                    },
                    "front",
                    "none",
                ),
                ("MOUTH PUCKER 1.0", {"mouthPucker": 1.0}, "front", "none"),
                ("MOUTH FUNNEL 1.0", {"mouthFunnel": 1.0}, "front", "none"),
                ("MOUTH SHRUG U+L", {"mouthShrugUpper": 1.0, "mouthShrugLower": 1.0}, "front", "none"),
                ("TONGUE OUT + JAW", {"jawOpen": 0.65, "tongueOut": 1.0}, "mouth", "none"),
            ],
        ),
        (
            "qa_brows_cheeks_combos.png",
            [
                ("BROW INNER UP", {"browInnerUp": 1.0}, "front", "none"),
                ("BROW OUTER UP L+R", {"browOuterUpLeft": 1.0, "browOuterUpRight": 1.0}, "front", "none"),
                ("BROW DOWN L+R", {"browDownLeft": 1.0, "browDownRight": 1.0}, "front", "none"),
                (
                    "BROWS UP (NO HAIR)",
                    {"browInnerUp": 1.0, "browOuterUpLeft": 1.0, "browOuterUpRight": 1.0},
                    "front",
                    "nohair",
                ),
                ("BROWS ANGRY (NO HAIR)", {"browDownLeft": 1.0, "browDownRight": 1.0}, "front", "nohair"),
                ("CHEEK PUFF 1.0", {"cheekPuff": 1.0}, "front", "none"),
                ("NOSE SNEER L+R", {"noseSneerLeft": 1.0, "noseSneerRight": 1.0}, "front", "none"),
                ("JAW+MOUTH LEFT (+X)", {"jawLeft": 0.6, "mouthLeft": 1.0}, "front", "none"),
                ("JAW+MOUTH RIGHT (-X)", {"jawRight": 0.6, "mouthRight": 1.0}, "front", "none"),
                (
                    "HAPPY ANIME SMILE",
                    {
                        "eyeBlinkLeft": 0.35,
                        "eyeBlinkRight": 0.35,
                        "eyeSquintLeft": 0.9,
                        "eyeSquintRight": 0.9,
                        "mouthSmileLeft": 0.95,
                        "mouthSmileRight": 0.95,
                        "jawOpen": 0.32,
                    },
                    "front",
                    "none",
                ),
                (
                    "SURPRISED",
                    {
                        "eyeWideLeft": 1.0,
                        "eyeWideRight": 1.0,
                        "browInnerUp": 0.85,
                        "browOuterUpLeft": 0.85,
                        "browOuterUpRight": 0.85,
                        "jawOpen": 0.72,
                        "mouthFunnel": 0.4,
                    },
                    "front",
                    "none",
                ),
                (
                    "ANGRY",
                    {
                        "browDownLeft": 1.0,
                        "browDownRight": 1.0,
                        "eyeSquintLeft": 0.65,
                        "eyeSquintRight": 0.65,
                        "noseSneerLeft": 0.75,
                        "noseSneerRight": 0.75,
                        "mouthFrownLeft": 0.75,
                        "mouthFrownRight": 0.75,
                    },
                    "front",
                    "none",
                ),
                (
                    "SMUG WINK (R BLINK)",
                    {"eyeBlinkRight": 1.0, "mouthSmileLeft": 0.85, "browOuterUpLeft": 0.7},
                    "front",
                    "none",
                ),
                (
                    "WORRIED / SAD",
                    {
                        "browInnerUp": 1.0,
                        "mouthFrownLeft": 0.8,
                        "mouthFrownRight": 0.8,
                        "mouthLowerDownLeft": 0.2,
                        "mouthLowerDownRight": 0.2,
                    },
                    "front",
                    "none",
                ),
                ("MOUTH ROLL U+L", {"mouthRollUpper": 1.0, "mouthRollLower": 1.0}, "front", "none"),
                (
                    "MOUTH PRESS + DIMPLE",
                    {
                        "mouthPressLeft": 1.0,
                        "mouthPressRight": 1.0,
                        "mouthDimpleLeft": 0.8,
                        "mouthDimpleRight": 0.8,
                    },
                    "front",
                    "none",
                ),
            ],
        ),
    ]

    written = []
    for fname, tiles in sheets_spec:
        canvas = np.full((tile_px * 4, tile_px * 4, 3), 24, dtype=np.uint8)
        for idx, (lbl, w, view, mm) in enumerate(tiles):
            r, c = divmod(idx, 4)
            tile = shoot(lbl, w, view=view, mask_mode=mm)
            canvas[r * tile_px : (r + 1) * tile_px, c * tile_px : (c + 1) * tile_px] = tile
        out_path = os.path.join(out_dir, fname)
        write_png_rgb(out_path, canvas)
        written.append(out_path)

    if os.path.exists(tmp_tile):
        os.remove(tmp_tile)
    set_pose({})
    if body := base_info.get("body_obj"):
        body.hide_render = False
    return written


def render_precheck(mesh_obj, base_info, imgs, out_dir, tile_px, quick=False):
    """Raking light exposes tangent-map scars and roughness rings."""
    scene, cam, cam_d = _studio(tile_px, quick, precheck=True)
    cam_d.lens = 95.0
    me = mesh_obj.data
    orig_mat = me.materials[0]
    hf = base_info["head_frame"]
    cam.location = Vector((hf["head_cx"], hf["front_y"] - 0.44, hf["face_z"] + 0.008))
    cam.rotation_euler = (
        (Vector((hf["head_cx"], hf["front_y"] + 0.055, hf["face_z"] + 0.008)) - cam.location)
        .to_track_quat("-Z", "Y")
        .to_euler()
    )

    parts = base_info["parts"]
    all_idx = set(range(len(me.vertices)))
    hide_acc = set(parts["glasses"] + parts["hairpins"] + parts["hair_ears"])
    vg_face = mesh_obj.vertex_groups.new(name="_pc_face")
    vg_face.add(sorted(all_idx - hide_acc), 1.0, "REPLACE")
    vg_shell = mesh_obj.vertex_groups.new(name="_pc_shell")
    vg_shell.add(sorted(set(parts["head_shell"])), 1.0, "REPLACE")

    mask_mod = mesh_obj.modifiers.new("_pc_mask", "MASK")
    mask_mod.show_render = True
    mask_mod.show_viewport = True

    def make_emit_mat(name: str, image, channel: int | None = None, gain: float = 1.0):
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        if image is not None:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = image
            if channel is None:
                nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
            else:
                sep = nt.nodes.new("ShaderNodeSeparateColor")
                nt.links.new(tex.outputs["Color"], sep.inputs["Color"])
                sock = ("Red", "Green", "Blue")[channel]
                if gain != 1.0:
                    mul = nt.nodes.new("ShaderNodeMath")
                    mul.operation = "MULTIPLY"
                    mul.inputs[1].default_value = gain
                    nt.links.new(sep.outputs[sock], mul.inputs[0])
                    nt.links.new(mul.outputs["Value"], emit.inputs["Color"])
                else:
                    nt.links.new(sep.outputs[sock], emit.inputs["Color"])
        return m

    def make_clay_mat(name: str, normal_img=None):
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.76, 0.74, 0.72, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.55
        bsdf.inputs["Metallic"].default_value = 0.0
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        if normal_img is not None:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = normal_img
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        return m

    mat_albedo = make_emit_mat("_pc_albedo", imgs["base_color"])
    mat_clay = make_clay_mat("_pc_clay", None)
    mat_clay_nrm = make_clay_mat("_pc_clay_nrm", imgs["normal"])
    mat_rgh = make_emit_mat("_pc_rgh", imgs["roughness"], channel=1 if imgs["orm"] else 0)
    mat_mtl = make_emit_mat("_pc_mtl", imgs["metallic"], channel=2 if imgs["orm"] else 0, gain=2.5)

    panels = [
        ("1. PBR FACE (NO GLASSES/HAIR)", orig_mat, vg_face.name),
        ("2. ALBEDO ONLY (SHELL)", mat_albedo, vg_shell.name),
        ("3. CLAY GEO ONLY (NO NORMAL)", mat_clay, vg_shell.name),
        ("4. CLAY + NORMAL MAP", mat_clay_nrm, vg_shell.name),
        ("5. ROUGHNESS MAP (SHELL)", mat_rgh, vg_shell.name),
        ("6. METALLIC MAP X2.5 (SHELL)", mat_mtl, vg_shell.name),
    ]

    tmp_tile = os.path.join(out_dir, "_precheck_tile.png")
    canvas = np.full((tile_px * 2, tile_px * 3, 3), 24, dtype=np.uint8)
    for idx, (lbl, mat, vg_name) in enumerate(panels):
        r, c = divmod(idx, 3)
        me.materials[0] = mat
        mask_mod.vertex_group = vg_name
        bpy.context.view_layer.update()
        scene.render.filepath = tmp_tile
        bpy.ops.render.render(write_still=True)
        img = load_png_rgb(tmp_tile)
        draw_label(img, lbl, scale=2 if tile_px >= 480 else 1)
        canvas[r * tile_px : (r + 1) * tile_px, c * tile_px : (c + 1) * tile_px] = img

    if os.path.exists(tmp_tile):
        os.remove(tmp_tile)
    plate_path = os.path.join(out_dir, "precheck_6panel.png")
    write_png_rgb(plate_path, canvas)
    me.materials[0] = orig_mat
    return plate_path
