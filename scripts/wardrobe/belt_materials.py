"""Metric UV charts, a packed linear four-weight map and the harness finishes."""

from __future__ import annotations

import struct
import zlib

import bpy
import numpy as np

DIM = 2048
ATLAS = "Explorer_Field_Belt_Tint_RGBA.png"
# Dye slot, sRGB reflectance, roughness and metal fraction. Stitches,
# welts and shaded leather stay in the same family as their substrate.
FINISHES = {
    "Saddle": ("G", "8c5132", 0.49, 0.0),
    "Oiled": ("G", "643923", 0.49, 0.0),
    "Russet": ("G", "a4643f", 0.49, 0.0),
    "Harness": ("G", "9e7557", 0.52, 0.0),
    "Lining": ("G", "502c1c", 0.66, 0.0),
    "Burnish": ("G", "42261a", 0.36, 0.0),
    "Flax": ("G", "e0b88a", 0.75, 0.0),
    "Brass": ("B", "c9924b", 0.33, 0.84),
    "Gilt": ("B", "f5d38c", 0.255, 0.91),
    "Rim": ("B", "b07b47", 0.32, 0.88),
    "Blackened": ("A", "24292e", 0.42, 0.78),
    "Iron": ("A", "4b535c", 0.34, 0.79),
    "Alloy": ("A", "969faa", 0.29, 0.82),
    "Silver": ("A", "d6d9d6", 0.26, 0.88),
    "Enamel": ("R", "142533", 0.39, 0.13),
    "Glass": ("R", "16485a", 0.18, 0.34),
    "Window": ("R", "34d3e8", 0.21, 0.18),
}
DYES = {
    "R": ("Sample glass and enamel", 0, 160),
    "G": ("Saddle leather and stitching", 160, 1440),
    "B": ("Brass and compass accents", 1440, 1680),
    "A": ("Steel and gunmetal fittings", 1680, DIM),
}


def channel(finish):
    return FINISHES[finish][0]


def stripe(island):
    slots = {channel(name) for name in np.unique(island.finishes)}
    if len(slots) != 1:
        raise ValueError(f"Chart crosses tint channels {slots}")
    return slots.pop()


def unwrap(parts):
    """Pack independent, padded islands into four dye lanes without stacking."""
    sets = {k: [] for k in DYES}
    for p in parts:
        p.freeze()
        for island in p.charts:
            uv = island.uv
            w, h = uv.max((0, 1))
            if w > h:
                island.uv = np.stack([uv[..., 1], w - uv[..., 0]], -1)
                w, h = h, w
            sets[stripe(island)].append((float(w), float(h), island))
    scales = {}
    for key, items in sets.items():
        if not items:
            raise ValueError("Unused belt dye " + key)
        _, left, right = DYES[key]
        # Columns, ordered by short edge. Reserve a gutter for every
        # chart and a wider one at the lane boundaries.
        items.sort(key=lambda q: (-q[0], -q[1]))

        def place(scale, left=left, right=right, items=items, save=False):
            x = left + 5
            y = 5.0
            line = 0.0
            for w, h, c in items:
                ww, hh = w * scale + 2.1, h * scale + 2.1
                if y + hh > DIM - 5:
                    x += line
                    line = 0.0
                    y = 5.0
                if x + ww > right - 5 or y + hh > DIM - 5:
                    return False
                if save:
                    c.packed = (np.array([x + 1.05, y + 1.05]) + c.uv * scale) / DIM
                y += hh
                line = max(line, ww)
            return True

        lo, hi = 0.0, 24.0
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            if place(mid):
                lo = mid
            else:
                hi = mid
        if lo < 0.1 or not place(lo, save=True):
            raise ValueError("UV atlas full " + key)
        scales[key] = round(lo, 5)
    return scales


def png_chunk(name, payload):
    return struct.pack(">I", len(payload)) + name + payload + struct.pack(">I", zlib.crc32(name + payload))


def mask_image():
    # Write bytes directly, including RGB where alpha is zero. A color
    # save through the display transform would premultiply these weights.
    row = bytearray(4 * DIM)
    for i, (_, lo, hi) in enumerate(DYES.values()):
        row[4 * lo + i : 4 * hi : 4] = bytes([255]) * (hi - lo)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", DIM, DIM, 8, 6, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress((b"\0" + bytes(row)) * DIM, 9))
        + png_chunk(b"IEND", b"")
    )
    image = bpy.data.images.new(ATLAS, 1, 1, alpha=True)
    image.source = "FILE"
    image.filepath_raw = "//" + ATLAS
    image.alpha_mode = "CHANNEL_PACKED"
    image.colorspace_settings.name = "Non-Color"
    image.pack(data=png, data_len=len(png))
    return image


def linear(hex_color):
    c = np.frombuffer(bytes.fromhex(hex_color), np.uint8).astype(float) / 255
    return np.where(c < 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def node(tree, kind, x, y, label=""):
    item = tree.nodes.new(kind)
    item.location = (x, y)
    item.label = label
    return item


def palette():
    """One shared group lets an artist recolor all matching surfaces at once."""
    group = bpy.data.node_groups.new("Field harness | RGBA dye multipliers", "ShaderNodeTree")
    group.interface.new_socket(name="Dye", in_out="OUTPUT", socket_type="NodeSocketColor")
    out = node(group, "NodeGroupOutput", 610, 180)
    uv = node(group, "ShaderNodeUVMap", -1270, 220)
    uv.uv_map = "UVMap"
    tex = node(group, "ShaderNodeTexImage", -1050, 220, "Four independent linear weights")
    tex.image = mask_image()
    tex.interpolation = "Closest"
    link = group.links.new
    link(uv.outputs[0], tex.inputs[0])
    split = node(group, "ShaderNodeSeparateColor", -720, 220)
    link(tex.outputs["Color"], split.inputs["Color"])
    combined = None
    for i, (key, (text, _, _)) in enumerate(DYES.items()):
        y = 520 - i * 300
        color = node(group, "ShaderNodeRGB", -490, y, key + " - " + text)
        color.width = 212
        color.outputs[0].default_value = (1, 1, 1, 1)
        factor = node(group, "ShaderNodeVectorMath", -220, y)
        factor.operation = "SCALE"
        link(color.outputs[0], factor.inputs[0])
        link(split.outputs[i] if i < 3 else tex.outputs["Alpha"], factor.inputs["Scale"])
        if combined is not None:
            add = node(group, "ShaderNodeVectorMath", i * 178 - 145, y + 170)
            add.operation = "ADD"
            link(factor.outputs[0], add.inputs[0])
            link(combined, add.inputs[1])
            combined = add.outputs[0]
        else:
            combined = factor.outputs[0]
    link(combined, out.inputs[0])
    return group


def materials():
    shared = palette()
    result = {}
    for name, (slot, hex_code, roughness, metal) in FINISHES.items():
        mat = bpy.data.materials.new("Harness | " + slot + " | " + name)
        mat["tintChannel"] = slot
        mat["finish"] = name
        rgb = linear(hex_code)
        mat.diffuse_color = (*rgb, 1)
        mat.metallic = metal
        mat.roughness = roughness
        tree = mat.node_tree
        link = tree.links.new
        shader = tree.nodes["Principled BSDF"]
        shader.location = (300, 300)
        tree.nodes["Material Output"].location = (650, 300)
        shader.inputs["Roughness"].default_value = roughness
        shader.inputs["Metallic"].default_value = metal
        group = node(tree, "ShaderNodeGroup", -820, 540, "Edit the shared dye group")
        group.node_tree = shared
        product = node(tree, "ShaderNodeVectorMath", -575, 540, name + " reflectance")
        product.operation = "MULTIPLY"
        product.inputs[1].default_value = rgb
        link(group.outputs["Dye"], product.inputs[0])
        color = product.outputs[0]
        if slot != "R":
            leather = slot == "G"
            uv = node(tree, "ShaderNodeTexCoord", -1130, -15)
            noise = node(
                tree, "ShaderNodeTexNoise", -862, -20, "Pebbled grain" if leather else "Satin finish"
            )
            link(uv.outputs["Object"], noise.inputs["Vector"])
            noise.inputs["Scale"].default_value = 980.0 if leather else 2780.0
            noise.inputs["Detail"].default_value = 3.4
            noise.inputs["Roughness"].default_value = 0.655
            bump = node(tree, "ShaderNodeBump", 0, -160)
            bump.inputs["Strength"].default_value = 0.45 if leather else 0.18
            bump.inputs["Distance"].default_value = 0.000195 if leather else 0.000023
            link(noise.outputs[0], bump.inputs["Height"])
            link(bump.outputs[0], shader.inputs["Normal"])
            value = node(tree, "ShaderNodeMapRange", -340, -30)
            for key, v in (("To Min", roughness - 0.08), ("To Max", roughness + 0.08)):
                value.inputs[key].default_value = v
            link(noise.outputs["Fac"], value.inputs["Value"])
            link(value.outputs[0], shader.inputs["Roughness"])
            if leather:
                dye = node(tree, "ShaderNodeTexNoise", -866, -370, "Oil absorption")
                link(uv.outputs["Object"], dye.inputs["Vector"])
                dye.inputs["Scale"].default_value = 79
                dye.inputs["Detail"].default_value = 5.0
                remap = node(tree, "ShaderNodeMapRange", -560, -380)
                remap.inputs["To Min"].default_value = 0.64
                remap.inputs["To Max"].default_value = 1.32
                link(dye.outputs["Fac"], remap.inputs[0])
                shift = node(tree, "ShaderNodeVectorMath", -76, 520)
                shift.operation = "SCALE"
                link(color, shift.inputs[0])
                link(remap.outputs[0], shift.inputs["Scale"])
                color = shift.outputs[0]
                shader.inputs["Coat Weight"].default_value = 0.082 if name != "Flax" else 0.0
                shader.inputs["Coat Roughness"].default_value = 0.41
        if name == "Window":
            link(color, shader.inputs["Emission Color"])
            shader.inputs["Emission Strength"].default_value = 2.0
        if name in ("Glass", "Enamel"):
            shader.inputs["Coat Weight"].default_value = 0.38
            shader.inputs["Coat Roughness"].default_value = 0.14
        link(color, shader.inputs["Base Color"])
        result[name] = mat
    return result
