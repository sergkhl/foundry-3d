"""Prepare the decoded delivery geometry and assemble the four Cycles inspection sheets."""

import argparse
import sys
from pathlib import Path

import numpy as np
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit._gltf import read_glb_chunks
from avatar_rig_kit.armpit_qa import _ktx_rgba8
from avatar_rig_kit.hair_card_gen._geometry import unit
from avatar_rig_kit.hair_card_gen.atlas_baker import GROOM_MAPS
from avatar_rig_kit.hair_card_gen.binding import bind_hair
from avatar_rig_kit.hair_card_gen.styles import STYLES
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "protagonist"))
import diagnostics as stage
from complexions import LOOKS, prepare_complexions

LIBRARY = tools.FOUNDRY_ROOT / "assets-library"
HAIR = LIBRARY / "wearables/protagonist-hair"
NAMES = ("Swept part", "Textured crop", "Feathered layers", "Bound knot", "Curly crown", "Coily locs")
PIGMENTS = [
    (0.21, 0.112, 0.075),
    (0.15, 0.080, 0.055),
    (0.29, 0.122, 0.069),
    (0.18, 0.082, 0.051),
    (0.18, 0.082, 0.044),
    (0.12, 0.060, 0.039),
]
HAIR_SIZE = (536, 590)
GEAR_SIZE = (530, 502)
FACE_SIZE = (684, 716)
VIEWS = (
    ("Front", 0, 2, (0, 49, -2), 386),
    ("Three-quarter", -38, 4, (0, 49, -2), 386),
    ("Rear", 138, 7, (0, 49, -10), 386),
    ("Temple detail", 44, 5, (55, 115, 60), 133),
    ("Mobile profile", 86, 2, (0, 49, -6), 386),
)
GEAR = (
    ("Goggles / front", -32, 6, (0, 73, 11), 316),
    ("Strap / rear", 116, 9, (0, 82, -11), 303),
    ("Helmet / visor", 39, 2, (0, 56, 16), 385),
    ("Helmet / nape", -138, -10, (0, 55, -15), 362),
)
DETAILS = (
    ("Portrait", 0, 0, (0, 50, 40), 255),
    ("Expression", 0, 0, (0, 50, 54), 223),
    ("Mark detail", 0, 0, (0, 70, 95), 97),
    ("Lip and cheek", -20, -2, (-16, 21, 106), 95),
)


def save(path, data):
    Image.fromarray(np.ascontiguousarray(data)).save(path, compress_level=1)


def prepare_shared(work):
    for name in GROOM_MAPS:
        save(work / (name + ".png"), _ktx_rgba8((HAIR / f"{name}.ktx2").read_bytes()))
    for group in ("forehead-goggles", "explorer-helmet"):
        path = LIBRARY / "wearables" / group / (group.replace("-", "_") + "_desktop.glb")
        doc = tools.read_glb(path)
        for i, image in enumerate(doc.data["images"]):
            key = image["name"].replace("_normal", "_nrm")
            pixels = _ktx_rgba8(tools.image_bytes(doc, i))
            save(work / f"{key}.png", pixels if key == "visor_hud" else pixels[:, :, :3])


def prepare_base(work, base, *, face):
    folder = work / base
    folder.mkdir(exist_ok=True)
    refs = stage.assets(base)
    doc = tools.read_glb(refs["runtime_glb"])
    sk = stage.Skeleton.from_gltf(doc, skin=0)
    basis = stage.read_trait_basis(refs["trait_basis_bin"])
    meshes = {key: tools.read_primitive(doc, key) for key in ("Head", "Body")}
    transforms = stage.matrices(sk, None)
    maps = {
        item["name"]: _ktx_rgba8(tools.image_bytes(doc, i))[:, :, :3]
        for i, item in enumerate(doc.data["images"])
    }
    for key, texels in maps.items():
        save(folder / f"{key}.png", texels)

    def pose(tag, expression, values):
        geometry = stage.pose(meshes, sk, basis, transforms, expression, values)
        for key, (a, f, _) in meshes.items():
            np.savez(
                folder / f"{key}_{tag}.npz",
                p=geometry[key + "_v"],
                n=geometry[key + "_n"],
                uv=a["TEXCOORD_0"],
                f=f,
            )

    pose("rest", {}, {})
    if face:
        prepare_complexions(folder, refs, maps, pose)
    return sk


def prepare_style(work, base, skeleton, style, tier, poses):
    path = HAIR / f"{style}_{tier}.glb"
    doc = tools.read_glb(path)
    bound = bind_hair(doc, skeleton, "protagonist-" + base)
    a = bound.attributes
    clear = doc.data["meshes"][0]["extras"]["clearance"]
    for pose in poses:
        pos = a["POSITION"] if pose == "rest" else a["POSITION"] + bound.morphs[pose]
        np.savez(
            work / base / f"{style}_{tier}_{pose}.npz",
            p=pos,
            n=a["NORMAL"],
            f=bound.faces,
            uv=a["TEXCOORD_0"],
            color=a["COLOR_0"],
            _PROXY_NORMAL=a["_PROXY_NORMAL"],
            dU=a["TANGENT"][:, :3],
            dV=bound.bitangent,
        )
    if style == STYLES[0] and tier == "desktop":
        for group in ("forehead-goggles", "explorer-helmet"):
            path = LIBRARY / "wearables" / group / (group.replace("-", "_") + "_desktop.glb")
            doc = tools.read_glb(path)
            offset = clear["foreheadOffsetM"] if group == "forehead-goggles" else 0.0
            for mesh in doc.data["meshes"]:
                name = mesh["name"]
                a, f, _ = tools.read_primitive(doc, name)
                np.savez(
                    work / base / f"{name}.npz",
                    p=bound.socket(a["POSITION"], offset),
                    n=unit(a["NORMAL"] / bound.scale),
                    f=f,
                    uv=a["TEXCOORD_0"],
                )
    return bound.scale


def panels(work, base, groups, indices, sample_count, resolution):
    skeleton = prepare_base(work, base, face="face" in groups)
    pivot = skeleton.rest[skeleton.names.index("head"), :3, 3]
    spec = []
    fit_scale = None
    for i, style in enumerate(STYLES):
        if i not in indices and i != 0 and not ("face" in groups and i in (1, 3)):
            continue
        poses = ["rest"] + (["hatTuck", "goggleTuck"] if "gear" in groups else [])
        fit_scale = prepare_style(work, base, skeleton, style, "desktop", poses)
        if "hair" in groups:
            prepare_style(work, base, skeleton, style, "mobile", ["rest"])

    def camera(name, frame, item, panel_size, style_id, *, pose="rest", mobile=False, face="rest"):
        _, yaw, pitch, at, span = item
        if name == "hair" and style_id == 3 and frame[-1] != "3":
            at = (at[0], at[1] + 12, at[2])
            span += 12
        if name == "gear" and pose == "goggleTuck":
            if style_id in (2, 5):
                at = (at[0], 43, at[2])
                span = 402
            elif style_id in (0, 3, 4):
                at = (at[0], at[1] + 9, at[2])
                span += 39
        tier = "mobile" if mobile else "desktop"
        style = STYLES[style_id]
        hair = f"{style}_{tier}_{pose}"
        objects = {}
        for part in ("Head", "Body"):
            key = f"{part}_{face}"
            mat = part.lower() if face == "rest" else key.lower()
            objects[base + key] = (f"{base}/{key}.npz", mat)
        objects[base + hair] = (f"{base}/{hair}.npz", style)
        if pose == "goggleTuck":
            objects[base + "goggles"] = (f"{base}/Forehead_Goggles.npz", "goggles")
        if pose == "hatTuck":
            objects[base + "shell"] = (f"{base}/Helmet_Shell.npz", "helmet")
            objects[base + "visor"] = (f"{base}/Helmet_Visor.npz", "visor")
        spec.append(
            {
                "base": base,
                "objects": objects,
                "id": f"{name}_{base}_{frame}",
                "yaw": yaw,
                "pitch": pitch,
                "target": (pivot + np.asarray(at) * fit_scale * 0.001).tolist(),
                "span": span * 0.001 * fit_scale[1],
                "pigment": PIGMENTS[style_id],
                "size": [round(resolution * x) for x in panel_size],
                "samples": sample_count if name != "face" else round(sample_count * 1.5),
            }
        )

    if "hair" in groups:
        for i in indices:
            for j, item in enumerate(VIEWS):
                camera("hair", f"{i}_{j}", item, HAIR_SIZE, i, mobile=j == 4)
    if "gear" in groups:
        for i in indices:
            for j, item in enumerate(GEAR):
                if ((i + j) % 2 == 0) == (base == "masculine"):
                    camera("gear", f"{i}_{j}", item, GEAR_SIZE, i, pose="goggleTuck" if j < 2 else "hatTuck")
    if "face" in groups:
        for variant in range(3):
            for j, item in enumerate(DETAILS):
                if j == 1:
                    item = item[0], (18, -26, 8)[variant], 1, item[3], item[4]
                if j == 2:
                    item = (
                        item[0],
                        (22, -33, 0)[variant],
                        2,
                        ((32, 92, 94), (-45, 46, 94), (0, 59, 112))[variant],
                        93,
                    )
                camera(
                    "face",
                    f"{variant}_{j}",
                    item,
                    FACE_SIZE,
                    1 if j == 1 else 3,
                    face=f"tone{variant}_{int(j > 0)}",
                )
    return spec


INK = "#111B21"
PAPER = "#F2F2EC"
ICE = "#92CBCC"
SMOKE = "#B4C2C5"
GOLD = "#E8BD84"


def plate(work, out, filename, title, subtitle, columns, rows, *, footer=None):
    """Keep the rendered frames at native size, with labels entirely outside them."""
    x0, gap, top, label = 38, 9, 184, 62
    width, height = Image.open(work / "frames" / (rows[0][2][0] + ".png")).size
    total = x0 * 2 + len(columns) * (width + gap) - gap
    extra = (total - 2 * x0 - 2 * gap) // 3 // 3
    bottom = top + (height + label) * len(rows)
    sheet = Image.new("RGB", (total, bottom + (167 + 2 * extra if footer else 38)), INK)
    draw = ImageDraw.Draw(sheet)

    def text(x, y, value, size, color=SMOKE, bold=False, align="lm"):
        draw.text((x, y), value, font=stage.font(size, bold=bold), fill=color, anchor=align)

    text(x0, 49, title, 46, PAPER, True)
    text(total - x0, 50, "FOUNDRY 3D    /    WAVE 02", 24, ICE, True, "rm")
    text(x0, 98, subtitle, 24)
    draw.line((x0, 128, total - x0, 128), fill="#40575B", width=2)
    for col, (name, *_) in enumerate(columns):
        text(x0 + col * (width + gap), 160, name, 24, ICE, True)
    for row, (name, note, frames) in enumerate(rows):
        y = top + row * (height + label)
        text(x0, y + 30, f"{row + 1:02d}", 23, GOLD, True)
        text(x0 + 62, y + 30, name, 28, PAPER, True)
        text(total - x0, y + 30, note, 22, SMOKE, False, "rm")
        for col, frame in enumerate(frames):
            with Image.open(work / "frames" / f"{frame}.png") as im:
                if im.size != (width, height):
                    raise ValueError(f"Unexpected frame resolution: {frame}")
                if np.std(np.asarray(im)[::8, ::8, :3]) < 12:
                    raise ValueError(f"Empty Cycles panel: {frame}")
                sheet.paste(im.convert("RGB"), (x0 + col * (width + gap), y + label))
    if footer:
        text(x0, bottom + 50, "Shared Cycles atlas", 30, PAPER, True)
        text(
            total - x0,
            bottom + 50,
            "01   Roots      02 / 03   Mid locks      04   Broken tips      05   Wisps      06   Flyaways",
            22,
            ICE,
            False,
            "rm",
        )
        for i, (label_, texture) in enumerate(footer):
            x = x0 + (i % 3) * (extra * 3 + gap)
            y = bottom + 106 + (i // 3) * (extra + 37)
            text(x, y - 15, label_, 20)
            sheet.paste(texture.convert("RGB").resize((extra * 3, extra), Image.Resampling.LANCZOS), (x, y))
    sheet.save(out / filename, compress_level=4)
    print(filename, sheet.size, flush=True)


def assemble(work, out, groups, bases):
    if "hair" in groups:
        for base in bases:
            rows = []
            for i, style in enumerate(STYLES):
                doc, _ = read_glb_chunks(HAIR / f"{style}_desktop.glb")
                counts = doc["meshes"][0]["extras"]["layout"]["profiles"]
                parts = {"v": "cambered", "tube": "tubular", "flat": "fine ribbons", "cross": "crossed"}
                note = "   /   ".join(f"{count} {parts[key]}" for key, count in counts.items())
                rows.append((NAMES[i], note, [f"hair_{base}_{i}_{j}" for j in range(len(VIEWS))]))
            plate(
                work,
                out,
                f"wave2_hair_6styles_{base}.png",
                f"Hair study   /   {base.title()}",
                "Blender 5.3 Cycles    /    Shared six-lane atlas    /    Untucked bind    /    First four views use desktop geometry",
                VIEWS,
                rows,
            )
    if "gear" in groups:
        rows = []
        for i in range(6):
            chosen = [stage.BASES[(i + j) % 2] for j in range(len(GEAR))]
            frames = [f"gear_{base}_{i}_{j}" for j, base in enumerate(chosen)]
            rows.append((NAMES[i], "   /   ".join(s.title() for s in chosen), frames))
        albedo = Image.open(work / "hair_albedo.png")
        depth = Image.open(work / "hair_depth.png")
        background = Image.new("RGB", albedo.size, INK)
        background.paste(albedo, mask=albedo.getchannel("A"))
        atlas = [
            ("Albedo   /   sRGB with coverage", background),
            ("Opacity   /   strand coverage", albedo.getchannel("A")),
            ("Flow   /   signed RG", Image.open(work / "hair_flow.png")),
            ("Relief   /   R", depth.getchannel("R")),
            ("Ambient visibility   /   G", depth.getchannel("G")),
            ("Strand ID   /   B", depth.getchannel("B")),
        ]
        plate(
            work,
            out,
            "wave2_hair_tucks_and_atlas.png",
            "Equipment fit   /   Head sockets",
            "Blender 5.3 Cycles    /    Forehead goggles with goggleTuck = 1    /    Explorer helmet with hatTuck = 1    /    Desktop",
            GEAR,
            rows,
            footer=atlas,
        )
    if "face" in groups:
        rows = []
        for base in stage.BASES:
            for i, ((look, *_), mark, action) in enumerate(
                zip(
                    LOOKS,
                    ("Brow scar", "Cheek scar", "Nose bridge band"),
                    ("Brow lift", "Smile and squint", "Frown"),
                    strict=True,
                )
            ):
                frames = [f"face_{base}_{i}_{j}" for j in range(len(DETAILS))]
                rows.append((f"{base.title()}    /    {look}", f"{action}    /    {mark}", frames))
        plate(
            work,
            out,
            "wave2_face_details_and_marks.png",
            "Face study   /   Pigment and relief",
            "Blender 5.3 Cycles    /    Sculpted Head normals + micro-pores    /    Age and expression creases    /    256 px resident decal    /    Mark V offset +44/512",
            DETAILS,
            rows,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--groups", nargs="+", choices=("hair", "gear", "face"), default=["hair", "gear", "face"]
    )
    parser.add_argument("--bases", nargs="+", choices=stage.BASES, default=stage.BASES)
    parser.add_argument("--styles", nargs="+", type=int, choices=range(6), default=list(range(6)))
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--scale", type=float, default=1)
    parser.add_argument("--assemble-only", action="store_true")
    parser.add_argument("--frames-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    work = out / "cycles"
    (work / "frames").mkdir(exist_ok=True, parents=True)
    if not args.assemble_only:
        prepare_shared(work)
        spec = []
        for base in args.bases:
            spec.extend(panels(work, base, args.groups, args.styles, args.samples, args.scale))
        tools.write_json(work / "panels.json", spec)
        tools.run_blender_script(HERE / "render.py", [work, args.device], offline=True)
    if not args.frames_only:
        assemble(work, out, args.groups, args.bases)


if __name__ == "__main__":
    main()
