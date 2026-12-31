"""Render the installed wardrobe and measured cloth traces in Blender Cycles."""

import argparse
import json
from pathlib import Path

import numpy as np
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit.armpit_qa import _ktx_rgba8
from avatar_rig_kit.hair_card_gen.atlas_baker import GROOM_MAPS
from avatar_rig_kit.hair_card_gen.binding import bind_hair
from headgear import tint
from motion import motion_poses
from patterns import BASES, DYES, GARMENTS, GEAR, LIB, Form, mount
from photometry import measure as measure_plates
from PIL import Image, ImageDraw, ImageFont
from verify import quick

HERE = Path(__file__).resolve().parent
HAIR_DIR = LIB / "wearables/protagonist-hair"

CLOAK = "survey-cloak"
SUIT = "ceramic-suit"
DAY = ("tshirt", "field-pants", "boots")
OUTFITS = {
    "everyday": DAY,
    "survey": (*DAY, CLOAK),
    "jacket": ("tech-jacket", *DAY[1:]),
    "ceramic": (SUIT,),
    "gear": (SUIT, CLOAK),
}
HAIR = {"masculine": "hair_swept_part", "feminine": "hair_feathered_layers"}
VIEWS = ("Front", "Three-quarter", "Rear", "Side")
STILLS = ("idle:f0", "walk:f13", "run:f36")
GROUPS = (*BASES[:2], "closeup", "gear")
FILENAMES = {
    "masculine": "wave3_wardrobe_masculine",
    "feminine": "wave3_wardrobe_feminine",
    "closeup": "wave3_cloak_and_ceramic_closeup",
    "gear": "wave3_gear_goggles_helmet",
}


def save(path, pixels):
    Image.fromarray(np.ascontiguousarray(pixels)).save(path, compress_level=1)


def prepare_shared(work):
    for name in GROOM_MAPS:
        save(work / (name + ".png"), _ktx_rgba8((HAIR_DIR / (name + ".ktx2")).read_bytes()))
    for gear in GEAR:
        file = gear.replace("-", "_") + "_desktop.glb"
        doc = tools.read_glb(LIB / "wearables" / gear / file)
        for i, image in enumerate(doc.data["images"]):
            if gear == GEAR[1] and i < 3:
                continue
            name = image["name"].replace("_normal", "_nrm")
            data = _ktx_rgba8(tools.image_bytes(doc, i))
            save(work / (name + ".png"), data if name == "visor_hud" else data[:, :, :3])


def save_maps(directory, name, doc, mask, dyes):
    for i, channel in enumerate(("albedo", "nrm", "orm")):
        pixels = _ktx_rgba8(tools.image_bytes(doc, i))[:, :, :3]
        if i == 0:
            weights = _ktx_rgba8(mask.read_bytes())
            if name in (SUIT, "helmet"):
                save(directory / f"{name}_mask.png", weights)
            pixels = tint(pixels, weights, dyes)
        save(directory / f"{name}_{channel}.png", pixels)


def posed(a, f, m):
    weights = a["WEIGHTS_0"]
    blend = np.einsum("na,naij->nij", weights, m[a["JOINTS_0"], :3])
    p = np.einsum("nij,nj->ni", blend[:, :, :3], a["POSITION"]) + blend[:, :, 3]
    n = tools.unit(np.einsum("nij,nj->ni", blend[:, :, :3], a["NORMAL"]))
    return {"p": p, "n": n, "f": f, "uv": a["TEXCOORD_0"]}


def turn(m, p):
    return p @ m[:3, :3].T + m[:3, 3]


def panel_normals(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    n = np.zeros_like(p)
    weighted = np.cross(b - a, c - a)
    for col in f.T:
        np.add.at(n, col, weighted)
    return tools.unit(n)


class Photograph:
    """Posed exports share the runtime vertex/index streams and texture UVs."""

    def __init__(self, work, b, entries):
        self.b, self.work = b, work
        self.folder = work / b.base
        self.folder.mkdir(exist_ok=True)
        self.motion = dict(motion_poses(b))
        self.sim = np.fromfile(work.parent / "checks" / (b.base + ".f32"), dtype="<f4").reshape(2, -1, 256, 3)
        self.style = HAIR[b.base]
        self.cache = {}
        self.geometries = {}
        self.gear = {}
        self.cuts = {}
        self.hair = bind_hair(tools.read_glb(HAIR_DIR / (self.style + "_desktop.glb")), b.sk, b.asset)
        for part in ("Head", "Body"):
            self.geometries[part] = tools.read_primitive(b.doc, part)[:2]
        for i, image in enumerate(b.doc.data["images"]):
            save(self.folder / (image["name"] + ".png"), _ktx_rgba8(tools.image_bytes(b.doc, i))[:, :, :3])
        for item, (_, mesh) in GARMENTS.items():
            fit = entries["explorer-" + item]["metadata"]["fitFiles"][b.asset]["desktop"]
            doc = tools.read_glb(LIB / fit["glb"])
            self.cuts[item] = json.loads((LIB / fit["deleteGroup"]).read_text())["triangle_indices"]
            self.geometries[item] = tools.read_primitive(doc, mesh)[:2]
            if item == CLOAK:
                self.geometries["Cloak_Panel"] = tools.read_primitive(doc, "Cloak_Panel")[:2]
            if b.base == BASES[0]:
                save_maps(work, item, doc, LIB / fit["tintMask"], DYES[item])
        for gear in GEAR:
            entry = entries[gear]
            roles = {f["role"]: LIB / f["path"] for f in entry["files"] if f["tier"] == "desktop"}
            doc = tools.read_glb(roles["goggles_glb" if gear == GEAR[0] else "helmet_glb"])
            for mesh in doc.data["meshes"]:
                name = mesh["name"]
                a, f, _ = tools.read_primitive(doc, name)
                p = mount(b, gear, a["POSITION"], entry["metadata"])
                fit = entry["metadata"]["headFits"][b.asset]
                self.gear[name] = (p, tools.unit(a["NORMAL"] / fit["scale"]), f, a["TEXCOORD_0"])
            if gear == GEAR[1] and b.base == BASES[0]:
                save_maps(work, "helmet", doc, roles["tint_ktx2"], DYES[gear])

    def prepare(self, outfit, frame, accessory="", sim=1):
        key = (outfit, frame, accessory, sim)
        if key in self.cache:
            return self.cache[key]
        b = self.b
        m = self.motion[frame]
        skull = m[b.j["head"]]
        parts = OUTFITS[outfit]
        props = {}
        files = {}
        for name in ("Head", "Body", *parts):
            a, f = self.geometries[name]
            if name == "Body":
                use = np.ones(len(f), bool)
                for item in parts:
                    use[self.cuts[item]] = False
                f = f[use]
            props[name] = (posed(a, f, m), name.lower())
        if CLOAK in parts:
            a, f = self.geometries["Cloak_Panel"]
            v = self.sim[sim, list(self.motion).index(frame)]
            props["Cloak_Panel"] = ({"p": v, "n": panel_normals(v, f), "uv": a["TEXCOORD_0"], "f": f}, CLOAK)
        a = self.hair.attributes
        hair = a["POSITION"]
        if accessory:
            hair = hair + self.hair.morphs["goggleTuck" if accessory == "goggles" else "hatTuck"]
            for name, (p, n, f, uv) in self.gear.items():
                if name.startswith("Helmet_") == (accessory == "goggles"):
                    continue
                material = "helmet" if name == "Helmet_Shell" else accessory
                props[name] = ({"p": turn(skull, p), "n": n @ skull[:3, :3].T, "f": f, "uv": uv}, material)
        rotation = skull[:3, :3].T
        strand = {
            "p": turn(skull, hair),
            "n": a["NORMAL"] @ rotation,
            "uv": a["TEXCOORD_0"],
            "f": self.hair.faces,
            "color": a["COLOR_0"],
            "_PROXY_NORMAL": a["_PROXY_NORMAL"] @ rotation,
            "dU": a["TANGENT"][:, :3] @ rotation,
            "dV": self.hair.bitangent @ rotation,
        }
        props[self.style] = (strand, self.style)
        boot = props["boots" if "boots" in parts else SUIT][0]["p"]
        shift = np.array([0, -boot[:, 1].min(), 0])
        for name, (geometry, material) in props.items():
            geometry["p"] = geometry["p"] + shift
            tag = "_".join((outfit, frame.replace(":", "_"), accessory or "bare", str(sim), name))
            file = self.folder / (tag + ".npz")
            np.savez(file, **geometry)
            files[name] = (file.relative_to(self.work).as_posix(), material)
        points = np.vstack([geo["p"] for geo, _ in props.values()])
        head = turn(skull, b.pivots[b.j["head"]]) + shift
        chest = turn(m[b.j["upperChest"]], b.pivots[b.j["upperChest"]]) + shift
        self.cache[key] = (files, points, head, chest)
        return self.cache[key]

    def shot(self, group, row, col, outfit, yaw, *, frame=STILLS[0], accessory="", sim=1, full=False):
        b = self.b
        files, points, head, chest = self.prepare(outfit, frame, accessory, sim)
        pitch = 3
        if group in BASES or full:
            size = (536, 840) if group in BASES else (720, 655)
            span = b.pick(1.957, 1.859)
            at = np.array([0, span * 0.464, 0])
            # The hem reaches behind the shoulder centreline. Fit the side and
            # three-quarter frames to projected bounds, keeping the scale.
            right = np.array([np.cos(np.radians(yaw)), 0, -np.sin(np.radians(yaw))])
            extent = points @ right
            at += right * (extent.max() + extent.min()) * 0.5
            span = max(span, np.ptp(extent) * 1.09 * size[1] / size[0])
        elif group == "gear":
            size = (680, 660)
            span = b.pick(0.565, 0.512)
            at = head + [0, -0.036, 0]
            pitch = 5
        else:
            size = (720, 655)
            span = b.pick(0.721, 0.662)
            at = chest * 0.77 + head * 0.23 + [-0.065, 0, 0.008]
            pitch = 6
        return {
            "id": f"{group}_{row}_{col}",
            "group": group,
            "row": row,
            "col": col,
            "base": b.base,
            "objects": files,
            "pitch": pitch,
            "yaw": yaw,
            "span": span,
            "target": at.tolist(),
            "size": size,
            "pigment": (0.265, 0.12, 0.064) if b.fem else (0.195, 0.11, 0.076),
        }

    def series(self, groups):
        base = self.b.base
        if base in groups:
            for row, outfit in enumerate(("everyday", "survey", "jacket", "ceramic")):
                for col, yaw in enumerate((0, -38, 180, -90)):
                    yield self.shot(base, row, col, outfit, yaw)
        if "closeup" in groups:
            for offset, outfit in enumerate(("ceramic", "survey")):
                row = self.b.fem * 2 + offset
                for col, frame in enumerate(STILLS):
                    yield self.shot("closeup", row, col, outfit, -41, frame=frame)
                yield self.shot(
                    "closeup", row, 3, outfit, -136 if offset else -42, full=True, frame=STILLS[-1], sim=0
                )
        if "gear" in groups:
            for col, (accessory, yaw) in enumerate(
                (("goggles", -24), ("visor20", -24), ("visor90", -24), ("visor90", -135))
            ):
                yield self.shot("gear", int(self.b.fem), col, "gear", yaw, accessory=accessory)


def prepare(output, groups, samples, scale):
    entries = json.loads((LIB / "catalog.json").read_text())["assets"]
    work = output / "studio"
    (work / "frames").mkdir(exist_ok=True, parents=True)
    prepare_shared(work)
    spec = []
    for base in BASES[:2]:
        model = Photograph(work, Form(base, "desktop"), entries)
        for frame in model.series(groups):
            frame["samples"] = samples
            frame["size"] = [round(k * scale) for k in frame["size"]]
            spec.append(frame)
    (work / "shots.json").write_text(json.dumps(spec, indent=2) + "\n")
    return work


def font(size, *, bold=False, mono=False):
    names = (
        ["Menlo.ttc", "DejaVuSansMono.ttf"]
        if mono
        else [
            "Supplemental/Arial Bold.ttf" if bold else "Supplemental/Arial.ttf",
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        ]
    )
    for name in names:
        try:
            path = (Path("/System/Library/Fonts") / name) if not name.startswith("Deja") else name
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def description(group):
    if group in BASES:
        return (
            "Wardrobe / " + group.title(),
            "Lowered-arm idle   /   " + HAIR[group].removeprefix("hair_").replace("_", " ").title(),
            VIEWS,
            ("Everyday", "Survey cloak", "Tech jacket", "Ceramic suit"),
            "Desktop delivery   /   XPBD drape   /   Broadcast White on ceramic",
        )
    if group == "closeup":
        return (
            "Shoulder fit and cloak motion",
            "Three-quarter detail   /   Calf and heel clearance",
            ("Idle 00", "Walk 13", "Run 36", "Run 36 / Full figure"),
            ("Masculine / Ceramic", "Masculine / Cloak", "Feminine / Ceramic", "Feminine / Cloak"),
            "Broadcast White   /   XPBD in detail views   /   Spring fallback in full figures",
        )
    return (
        "Headgear / Broadcast White",
        "Ceramic suit and survey cloak   /   Socket_Head",
        ("Goggles", "Clear visor / 0.20", "Dark HUD / 0.90", "Rear clearance"),
        ("Masculine", "Feminine"),
        "Swept part and feathered layers   /   Goggle and helmet tuck morphs",
    )


def assemble(output, group):
    title, subtitle, columns, rows, footer = description(group)
    frames = output / "studio/frames"
    with Image.open(frames / f"{group}_0_0.png") as sample:
        w, h = sample.size
    scale = w / (536 if group in BASES else 720 if group == "closeup" else 680)

    def measure(n):
        return max(1, round(n * scale))

    gap, pad = measure(6), measure(38)
    header, row_header, bottom = map(measure, [178, 51, 74])
    width = 4 * w + 2 * pad + 3 * gap
    height = header + len(rows) * (h + row_header) + bottom
    paper, ink, faint, accent = "#15212c", "#f1f3f2", "#c1cbd0", "#e5c37a"
    sheet = Image.new("RGB", (width, height), paper)
    draw = ImageDraw.Draw(sheet)

    def label(x, y, words, size, color=ink, anchor="lm", **kwargs):
        draw.text((x, y), words, color, font=font(measure(size), **kwargs), anchor=anchor)

    label(pad, measure(37), "FOUNDRY 3D    /    EXPLORER    /    03A", 21, accent, mono=True)
    label(
        width - pad, measure(37), f"{GROUPS.index(group) + 1:02d}   /   04", 21, faint, anchor="rm", mono=True
    )
    label(pad, measure(95), title, 49, bold=True)
    label(width - pad, measure(97), subtitle, 26, faint, anchor="rm")
    draw.line((pad, measure(135), width - pad, measure(135)), fill="#41505a", width=measure(2))
    for col, name in enumerate(columns):
        label(pad + col * (w + gap) + w / 2, measure(163), name, 24, faint, anchor="mm")
    for row, name in enumerate(rows):
        y = header + row * (h + row_header)
        label(pad, y + row_header // 2, f"{row + 1:02d}", 22, accent, mono=True)
        label(pad + measure(52), y + row_header // 2, name, 25, bold=True)
        for col in range(len(columns)):
            with Image.open(frames / f"{group}_{row}_{col}.png") as tile:
                tools.require(tile.size == (w, h), "Mixed render sizes")
                sheet.paste(tile, (pad + col * (w + gap), y + row_header))
    label(pad, height - bottom // 2, footer, 21, faint)
    label(
        width - pad,
        height - bottom // 2,
        "BLENDER CYCLES   /   PACKED GLB",
        20,
        accent,
        anchor="rm",
        mono=True,
    )
    final = output / (FILENAMES[group] + ".png")
    sheet.save(final, compress_level=6)
    print(final.name, sheet.size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", choices=GROUPS, nargs="+", default=GROUPS)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--scale", type=float, default=1)
    parser.add_argument("--device", choices=("CPU", "METAL", "CUDA", "OPTIX", "HIP"), default="CPU")
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    quick(output)
    if not args.assemble:
        work = prepare(output, args.groups, args.samples, args.scale)
        tools.run_blender_script(HERE / "cycles.py", [work, args.device], offline=True)
    for group in args.groups:
        assemble(output, group)
    measure_plates(output / "studio")


if __name__ == "__main__":
    main()
