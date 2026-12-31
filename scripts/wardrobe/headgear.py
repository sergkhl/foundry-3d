"""Rigid head fits and neutral calibration of the existing helmet shell."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit._gltf import (
    ARRAY_BUFFER,
    ELEMENT_ARRAY_BUFFER,
    Document,
    read_glb_chunks,
    write_glb_chunks,
)
from avatar_rig_kit.armpit_qa import _ktx_rgba8
from finish import ceramic_blocks
from patterns import DYES, LIB, PALETTE, TIERS, tint_name
from PIL import Image


def head_fits():
    data = json.loads((LIB / "wearables/protagonist-hair/manifest.json").read_text())
    clearance = data["metadata"]["stylesClearance"]["hair_swept_part"]
    return {
        "protagonist-human": {"scale": [1, 1, 1], "offsetM": [0, 0, 0]},
        **clearance["headFits"],
    }


def srgb_to_linear(x):
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def tint(albedo, weights, colors=PALETTE):
    """Reference output of AvatarMaterial's garment-rgba branch, before lighting."""
    rgb = srgb_to_linear(albedo[:, :, :3] / 255)
    y = rgb @ np.asarray([0.2126, 0.7152, 0.0722], np.float32)
    luma = np.minimum(1, (1.06 * y / (y + 0.06)) ** 0.55)
    dyes = srgb_to_linear(np.asarray([list(bytes.fromhex(h)) for h in colors]) / 255)
    mask = weights.astype(np.float32) / 255
    total = mask.sum(2, keepdims=True)
    tinted = (mask @ dyes) / np.maximum(total, 1e-5)
    result = rgb + np.minimum(1, total) * (luma[:, :, None] * tinted - rgb)
    return np.rint(255 * linear_to_srgb(result.clip(0, 1))).astype(np.uint8)


def orient_shell(vertices, faces):
    """Orient disconnected cap islands after matching the UV perimeter."""
    _, remap = np.unique(np.rint(vertices * 1e6), axis=0, return_inverse=True)
    edges = {}
    neighbors = [[] for _ in faces]
    for i, tri in enumerate(remap[faces].tolist()):
        for a, b in zip(tri, tri[1:] + tri[:1], strict=True):
            edge = tuple(sorted((a, b)))
            if edge in edges:
                j, direction = edges[edge]
                flip = direction == (a < b)
                neighbors[i].append((j, flip))
                neighbors[j].append((i, flip))
            else:
                edges[edge] = (i, a < b)
    winding = np.zeros(len(faces), bool)
    seen = set()
    for seed in range(len(faces)):
        if seed in seen:
            continue
        queue = [seed]
        component = []
        seen.add(seed)
        while queue:
            idx = queue.pop()
            component.append(idx)
            for other, flip in neighbors[idx]:
                desired = bool(winding[idx]) ^ flip
                if other in seen:
                    tools.require(winding[other] == desired, "Non-orientable shell")
                    continue
                winding[other] = desired
                seen.add(other)
                queue.append(other)
        if winding[component].mean() > 0.5:
            winding[component] = ~winding[component]
    return winding


def helmet(source, albedo, work):
    """Repack the vent end caps, preserving positions and the complete visor."""
    old = tools.read_glb(source)
    raw = Document()
    raw.data["nodes"] = old.data["nodes"]
    raw.data["scenes"] = old.data["scenes"]
    raw.data["materials"] = [{"name": m["name"]} for m in old.data["materials"]]
    for m in old.data["meshes"]:
        name = m["name"]
        attrs, f, _ = tools.read_primitive(old, name)
        if name == "Helmet_Shell":
            reverse = orient_shell(attrs["POSITION"].astype(float), f)
            points = np.unique(f[reverse])
            tools.require(not np.intersect1d(f[~reverse], points).size, "Expected separate vent normals")
            f = f.copy()
            f[reverse] = f[reverse, ::-1]
            for key in ("NORMAL", "TANGENT"):
                attrs[key] = attrs[key].copy()
            attrs["NORMAL"][points] *= -1
            attrs["TANGENT"][points, 3] *= -1
        a = {
            key: raw.add(array, f"VEC{array.shape[1]}", target=ARRAY_BUFFER, bounds=key == "POSITION")
            for key, array in attrs.items()
        }
        prim = {
            "attributes": a,
            "indices": raw.add(f, "SCALAR", 5123, target=ELEMENT_ARRAY_BUFFER),
            "material": m["primitives"][0]["material"],
        }
        raw.data["meshes"].append({"name": name, "primitives": [prim]})
    with TemporaryDirectory(dir=work) as tmp:
        draft, target = Path(tmp) / "shell.glb", Path(tmp) / "compressed.glb"
        raw.write(draft)
        tools.run_gltf_asset_pack(
            "pack", "--input", draft, "--output", target, "--preset", "studio-uastc-lossless"
        )
        doc = Document(*read_glb_chunks(target))
    for k in ("materials", "textures", "samplers"):
        if k in old.data:
            doc.data[k] = old.data[k]
    for field in ("extensionsUsed", "extensionsRequired"):
        doc.data[field].append("KHR_texture_basisu")
    doc.data["images"] = []
    for i, image in enumerate(old.data["images"]):
        payload = albedo if image["name"] == "helmet_albedo" else tools.image_bytes(old, i)
        doc.data["images"].append({**image, "bufferView": doc.view(payload)})
    doc.data["buffers"][0]["byteLength"] = len(doc.binary)
    return doc


def prepare_equipment(work, key):
    source = LIB / "wearables" / key
    folder = work / "wearables" / key
    folder.mkdir(parents=True, exist_ok=True)
    for tier in TIERS:
        path = key.replace("-", "_") + "_" + tier + ".glb"
        maps = work / "maps" / key / tier
        maps.mkdir(parents=True, exist_ok=True)
        doc = Document(*read_glb_chunks(source / path))
        preview = None
        if key == "explorer-helmet":
            name = tint_name("helmet", tier)
            shutil.copyfile(source / name, folder / name)
            mask = _ktx_rgba8((source / name).read_bytes())
            # Compute from the unchanged weights on every rebuild. This avoids
            # cumulative loss and keeps silver, HUD and seams independent.
            grey = np.rint((mask.astype(float) @ [43, 240, 218, 135]) / mask.sum(axis=2).clip(1)).astype(
                np.uint8
            )
            grey[ceramic_blocks(mask[:, :, 1])] = 240
            rgb = np.repeat(grey[:, :, None], 3, axis=2)
            Image.fromarray(rgb).save(maps / "albedo.png")
            Image.fromarray(mask).save(maps / "tint.png")
            tools.run_toktx(
                maps / "albedo.ktx2",
                maps / "albedo.png",
                codec="etc1s",
                qlevel=255,
                clevel=5,
                oetf="srgb",
                extra_args=("--2d",),
            )
            tools.ktx_validate(maps / "albedo.ktx2")
            doc = helmet(source / path, (maps / "albedo.ktx2").read_bytes(), work)
            write_glb_chunks(folder / path, doc.data, doc.binary)
            preview = tint(rgb, mask)
        else:
            shutil.copyfile(source / path, folder / path)
        if tier == "desktop":
            if key == "explorer-helmet":
                for i, image in enumerate(doc.data["images"]):
                    if image["name"] in ("visor_hud", "helmet_puck_light"):
                        Image.fromarray(_ktx_rgba8(tools.image_bytes(doc, i))).save(
                            maps / (image["name"] + ".png")
                        )
            for i, label in enumerate(("albedo", "nrm", "orm")):
                arr = _ktx_rgba8(tools.image_bytes(doc, i))[:, :, :3]
                Image.fromarray(arr).save(maps / (label + ".png"))
                if i == 0 and preview is None:
                    preview = arr
            Image.fromarray(preview).save(maps / "preview.png")


def preview_maps(work, items):
    for item in items:
        folder = work / "maps" / item / "desktop"
        albedo = np.asarray(Image.open(folder / "albedo.png"))
        mask = np.asarray(Image.open(folder / "tint.png"))
        Image.fromarray(tint(albedo, mask, DYES[item])).save(folder / "preview.png")
