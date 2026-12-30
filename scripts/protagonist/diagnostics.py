"""Make the three bounded Cycles sheets from the installed desktop packages.

Run only after the fast CLI checks, full build verification and repository
gates. All variants come from the wire data, including the morph deltas,
tint-free reference skin and the actual idle frame rather than proxy poses.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from avatar_motion_rig.clip_npz import load_clip_npz
from avatar_rig_kit._tooling import image_bytes, read_glb, read_primitive, unit
from avatar_rig_kit.armpit_qa import _ktx_rgba8, quat_xyzw_to_matrix
from avatar_rig_kit.pis_weights import Skeleton, _rotation, skin_vertices, unpack_weights
from avatar_rig_kit.trait_basis import read_trait_basis
from build import blender
from export import json_file
from geometry import normals
from library import LIBRARY, digest
from PIL import Image, ImageDraw, ImageFont
from portrait import SMILE
from portrait_qa import front_faces

BASES = ("masculine", "feminine")
FULL = [("Front / A-pose", 610), ("Three-quarter / idle 00", 614), ("Profile", 306), ("Face / neutral", 668)]
COMPARE = [
    ("Neutral", {}, {}),
    ("Smile", SMILE, {}),
    ("Blink", {"eyeBlinkLeft": 1, "eyeBlinkRight": 1}, {}),
    ("Jaw open", {"jawOpen": 1}, {}),
    *(
        (name.title(), {}, {"faceArchetype_" + name: 1})
        for name in ("angular", "soft", "sculpted", "heroic", "delicate")
    ),
    ("Mature", {}, {"age": 1}),
    ("Slim", {}, {"build": -1}),
    ("Broad", {}, {"build": 1}),
]


def assets(base):
    entry = json.loads((LIBRARY / "bases" / ("protagonist-" + base) / "manifest.json").read_text())
    result = {}
    for item in entry["files"]:
        if item["tier"] not in ("shared", "desktop"):
            continue
        path = LIBRARY / item["path"]
        if digest(path) != item["sha256"]:
            raise ValueError(f"Unverified library data {path.name}")
        result[item["role"]] = path
    return result


def matrices(sk, clip, frame=None):
    r = np.repeat(np.eye(3)[None], len(sk.names), axis=0)
    offset = np.zeros(3)
    if frame is None:
        # Both binds have a straight transverse arm. Include the clavicle
        # in the 32 degree abduction and flex only in depth at the elbow.
        clavicle = -7
        abduction = 32
        for side, sign in (("left", 1), ("right", -1)):
            r[sk.names.index(side + "Shoulder")] = _rotation("Z", clavicle * sign)
            r[sk.names.index(side + "UpperArm")] = _rotation("Z", (abduction - 90 - clavicle) * sign)
            r[sk.names.index(side + "LowerArm")] = _rotation("Y", -12 * sign)
            r[sk.names.index(side + "Hand")] = _rotation("Z", -14.0 * sign) @ _rotation("X", 24)
            r[sk.names.index(side + "Foot")] = _rotation("Y", sign * 10)
            for finger, curl in zip(("Index", "Middle", "Ring", "Little"), (6, 9, 12, 14), strict=True):
                for joint, gain in (("Proximal", 0.69), ("Intermediate", 1), ("Distal", 0.61)):
                    r[sk.names.index(side + finger + joint)] = _rotation("Z", -sign * curl * gain)
    else:
        for name, rot in zip(clip.bone_names, quat_xyzw_to_matrix(clip.rot_xyzw[frame]), strict=True):
            r[sk.names.index(name)] = rot
        offset = clip.hips_pos[frame] - sk.rest[sk.names.index("hips"), :3, 3]
    m = sk.transforms(r)
    m[:, :3, 3] += offset
    return m


def pose(meshes, sk, basis, m, expression, values):
    data = {}
    shapes = []
    positions = []
    faces = []
    rest = []
    start = 0
    for name, (attrs, tri, morphs) in meshes.items():
        w = unpack_weights(attrs["JOINTS_0"], attrs["WEIGHTS_0"], len(sk.names))
        v = attrs["POSITION"]
        q = basis.apply(name, v, values).astype(float)
        if name == "Head":
            for key, strength in expression.items():
                q += morphs[key] * strength
        p = skin_vertices(q, w, m)
        data[name + "_v"] = p
        shapes.append(name)
        positions.append(q)
        rest.append(v)
        faces.append(tri.astype(int) + start)
        start += len(v)
    # Blend shaded normals in the same skin matrices as the runtime. Refit
    # normals only for edited geometry, smoothing across UV and zone splits.
    n = None
    if values or expression:
        _, idx, inv = np.unique(np.vstack(rest), axis=0, return_index=True, return_inverse=True)
        weld = inv.ravel()
        n = normals(np.vstack(positions)[idx], weld[np.vstack(faces)])[weld]
    start = 0
    for name in shapes:
        attrs = meshes[name][0]
        length = len(attrs["POSITION"])
        normal = attrs["NORMAL"] if n is None else n[start : start + length]
        local = m[attrs["JOINTS_0"], :3, :3]
        rotation = np.einsum("na,naij->nij", attrs["WEIGHTS_0"], local)
        data[name + "_n"] = unit(np.einsum("nij,nj->ni", rotation, normal))
        start += length
    return data


def prepare(base, folder):
    folder.mkdir(exist_ok=True, parents=True)
    refs = assets(base)
    doc = read_glb(refs["runtime_glb"])
    sk = Skeleton.from_gltf(doc, skin=0)
    clip = load_clip_npz(refs["idle_npz"])
    basis = read_trait_basis(refs["trait_basis_bin"])
    meshes = {name: read_primitive(doc, name) for name in ("Body", "Head")}
    streams = {}
    for key, (a, f, _) in meshes.items():
        streams[key + "_f"] = f
        streams[key + "_uv"] = a["TEXCOORD_0"][f.ravel()]
    np.savez(folder / "layout.npz", **streams)
    for i, entry in enumerate(doc.data["images"]):
        part, channel = entry["name"].split("_")
        tag = {"albedo": "Albedo", "nrm": "Normal", "orm": "ORM"}[channel]
        pixels = _ktx_rgba8(image_bytes(doc, i))
        Image.fromarray(pixels[:, :, :3]).save(folder / f"{part.title()}_{tag}.png", compress_level=1)
    a = matrices(sk, clip)
    idle = matrices(sk, clip, 0)
    neutral = pose(meshes, sk, basis, a, {}, {})
    np.savez(folder / "neutral.npz", **neutral)
    np.savez(folder / "idle.npz", **pose(meshes, sk, basis, idle, {}, {}))
    height = float(neutral["Head_v"][:, 1].max())
    scale = height / 1.76
    center_y = height * 0.502
    h = height * 1.089
    views = [
        ("neutral", 0, 1.15, center_y, 0, h),
        ("idle", 35, 1.3, 1.281 * scale, 0.018 * scale, 0.675 * scale),
        ("neutral", -90, 1.15, center_y, 0.015 * scale, h),
        ("neutral", -15.2, 0.0, height - 0.191 * scale, 0.018 * scale, 0.414 * scale),
    ]
    panels = []
    for j, (pose_id, yaw, pitch, y, z, span) in enumerate(views):
        panels.append(
            {
                "id": f"detail_{j}",
                "pose": pose_id,
                "size": [FULL[j][1], 948],
                "yaw": yaw,
                "pitch": pitch,
                "x": 0.105 * scale if pose_id == "idle" else 0,
                "y": y,
                "z": z,
                "span": span,
            }
        )
    for j, (_, exp, values) in enumerate(COMPARE):
        id_ = f"compare_{j}"
        build = "build" in values
        scope = idle if build else a
        np.savez(folder / (id_ + ".npz"), **pose(meshes, sk, basis, scope, exp, values))
        span = (1.17 if build else 0.30) * scale
        panels.append(
            {
                "id": id_,
                "pose": id_,
                "size": [242, 338],
                "yaw": 0,
                "pitch": 0.0,
                "y": height + 0.019 * scale - span / 2,
                "z": 0.017 * scale,
                "span": span,
            }
        )
    json_file(folder / "camera.json", panels)


def font(size, bold=False):
    for family in (
        "Arial Bold.ttf" if bold else "Arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def check_oral_lighting(folder):
    """Measure the final Cycles pixels on visible dental and oral triangles.

    A correctly painted arch can be occluded or in complete shadow. Use
    the packed atlas islands to identify the inserts, then intersect their
    masks with the foremost surface at each comparison camera pixel.
    """
    layout = np.load(folder / "layout.npz")
    faces = layout["Head_f"]
    x, y = layout["Head_uv"].reshape(-1, 3, 2).mean(1).T * 1024
    islands = {
        "MaxillaryArch": (x >= 600) & (x < 721) & (y > 771),
        "MandibularArch": (x >= 721) & (x < 838) & (y > 771),
        "Tongue": (x >= 838) & (y > 860) & ((x < 932) | (y < 933)),
        "MouthCavity": np.hypot(x - 484.35, y - 885.76) < 93,
    }
    views = {item["id"]: item for item in json.loads((folder / "camera.json").read_text())}
    report = {}
    for index, (label, _, _) in enumerate(COMPARE):
        if label not in ("Smile", "Jaw open"):
            continue
        view = views[f"compare_{index}"]
        if view["pitch"] or view["yaw"]:
            raise ValueError("The oral projection requires a frontal comparison")
        origin = [view.get("x", 0), view["y"], view["z"]]
        points = np.load(folder / (view["pose"] + ".npz"))["Head_v"]
        hit = front_faces(points, faces, origin, view["size"], view["span"])
        frame = np.asarray(Image.open(folder / (view["id"] + ".png")).convert("RGB"))
        parts = {}
        for part, island in islands.items():
            if label == "Smile" and part != "MaxillaryArch":
                continue
            rgb = frame[(hit >= 0) & island[hit]]
            if len(rgb) < 16:
                raise ValueError(f"{label} hides {part}")
            red, green, blue = rgb.mean(0)
            if part.endswith("Arch") and min(red, green, blue) < 60:
                raise ValueError(f"{label} leaves {part} in shadow")
            if part == "Tongue" and (red < 40 or red - green < 20):
                raise ValueError("Missing visible tongue colour")
            if part == "MouthCavity" and (red < 6 or red < 1.25 * green):
                raise ValueError("Black or uncoloured oral cavity")
            parts[part] = {"pixels": len(rgb), "meanRGB": rgb.mean(0).round(2).tolist()}
        report[label] = parts
    json_file(folder / "oral_lighting.json", report)


INK = (27, 31, 34)
PAPER = (242, 242, 238)


def assemble(work, out):
    out.mkdir(exist_ok=True, parents=True)
    for base in BASES:
        gutter = 4
        width = sum(x[1] for x in FULL) + 3 * gutter
        canvas = Image.new("RGB", (width, 1008), PAPER)
        draw = ImageDraw.Draw(canvas)
        start = 0
        for j, (text, w) in enumerate(FULL):
            frame = Image.open(work / base / f"detail_{j}.png").convert("RGB")
            if frame.size != (w, 948):
                raise ValueError("Panel resolution mismatch")
            canvas.paste(frame, (start, 60))
            label = (base.title() + "    /    " if j == 0 else "") + text
            draw.text((start + 16, 30), label, fill=INK, font=font(23, bold=True), anchor="lm")
            start += w + gutter
        canvas.save(out / ("protagonist_" + base + "_4view.png"))
    w = (242 + 3) * len(COMPARE) - 3
    canvas = Image.new("RGB", (w, 758), PAPER)
    draw = ImageDraw.Draw(canvas)
    for row, base in enumerate(BASES):
        for i, (label, _, _) in enumerate(COMPARE):
            x, y = i * 245, row * 379
            text = (base.title() + " / " if i == 0 else "") + label
            draw.text((x + 121, y + 20), text, fill=INK, font=font(17, bold=True), anchor="mm")
            canvas.paste(Image.open(work / base / f"compare_{i}.png").convert("RGB"), (x, y + 41))
    canvas.save(out / "protagonist_bases_arkit_and_traits.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    for base in BASES:
        prepare(base, work / base)
        blender("studio.py", work / base)
        check_oral_lighting(work / base)
    assemble(work, args.out)


if __name__ == "__main__":
    main()
