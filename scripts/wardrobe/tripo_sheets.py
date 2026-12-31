"""Build three diagnostic sheets from the installed GLBs and motion traces.

Use --qa with the check directory passed to tripo_build.py. The resulting
pages live in its parent. A frame always uses the installed skin matrices
and the same decoded colour, roughness and tangent normals as the asset.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit.armpit_qa import _ktx_rgba8
from diagnostic import GROOM_MAPS, HAIR_DIR, STILLS, Photograph, font, posed, save
from fix1_sheets import full
from patterns import BASES, LIB, Form, base_dir
from PIL import Image, ImageDraw
from tripo_cut import RECTS

HERE = Path(__file__).resolve().parent
FITS = BASES[:2]
TURNS = ("Front", "3/4", "Rear", "Side")
OUTFITS = (
    ("everyday", "Everyday", "Cotton T-shirt, field trousers and ranger boots"),
    ("survey", "Survey Cloak", "Everyday layers with the simulated cloak"),
    ("jacket", "Tech Jacket", "Utility jacket, field trousers and ranger boots"),
    ("ceramic", "Ceramic Suit", "Broadcast White"),
)
CLOSE = ("Front", "3/4", "Rear", "Side", "Walk 13", "Run 36")
DETAIL = (
    "Compass and canisters",
    "Pouch and welt pocket",
    "Collar and buckles",
    "Instep and tread at Walk 13",
)
PAGES = ("wardrobe_masculine", "wardrobe_feminine", "boots_pants_closeup")
FIGURE = (644, 1040)
LOWER = (634, 1060)
MACRO = (957, 654)


def frame_bounds(points, yaw, pitch, size):
    a, b = np.radians([yaw, pitch])
    x = np.array([np.cos(a), 0, -np.sin(a)])
    y = np.array([-np.sin(a) * np.sin(b), np.cos(b), -np.cos(a) * np.sin(b)])
    flat = points @ np.stack([x, y]).T
    lo, hi = flat.min(0), flat.max(0)
    width, height = hi - lo
    center = (lo + hi) * 0.5
    return (center[0] * x + center[1] * y).tolist(), max(height, width * size[1] / size[0]) * 1.092


def lower(model, frame):
    """Isolate the two connected layers, without an occluding top or hands."""
    clip, index = frame.split(":f")
    b = model.b
    with np.load(base_dir(b.base) / "clips" / (clip + ".npz")) as raw:
        travel = float(raw["hips_pos"][int(index), 1]) - b.hip / 1000
    meshes = {}
    files = {}
    for name in ("field-pants", "boots"):
        attrs, f = model.geometries[name]
        g = posed(attrs, f, model.motion[frame])
        g["p"][:, 1] += travel
        target = model.folder / f"pair_{clip}_{index}_{name}.npz"
        np.savez(target, **g)
        files[name] = [target.relative_to(model.work).as_posix(), name]
        meshes[name] = g
    return meshes, files


def closeups(model):
    base = model.b.base
    data = {frame: lower(model, frame) for frame in STILLS}
    for i, (frame, angle, pitch) in enumerate(
        (
            (STILLS[0], 0, 4),
            (STILLS[0], -38, 5),
            (STILLS[0], 180, 4),
            (STILLS[0], -90, 3),
            (STILLS[1], -46, 6),
            (STILLS[2], 42, 5),
        )
    ):
        g, files = data[frame]
        points = np.vstack([m["p"] for m in g.values()])
        target, span = frame_bounds(points, angle, pitch, LOWER)
        yield {
            "id": f"{base}_lower_{i}",
            "group": "pair",
            "base": base,
            "objects": files,
            "pose": frame,
            "target": target,
            "span": span,
            "size": LOWER,
            "yaw": angle,
            "pitch": pitch,
        }
    g, _ = data[STILLS[0]]
    pants = g["field-pants"]
    uv = pants["uv"][pants["f"]].mean(1) * 1024

    def center(key):
        l, t, r, b = RECTS[key]
        select = ((uv > [l, t]) & (uv < [r, b])).all(1)
        q = pants["p"][np.unique(pants["f"][select])]
        return (q.min(0) + q.max(0)) * 0.5

    boots = g["boots"]["p"]
    right = boots[boots[:, 0] < 0]
    mid = 0.5 * (right.min(0) + right.max(0))
    # View the load-bearing heel and raised forefoot together. Use the
    # original vertex ordering to select the moving ankle and toe box.
    step = data[STILLS[1]][0]["boots"]["p"][(boots[:, 0] < 0) & (boots[:, 1] < 0.185)]
    target, foot_span = frame_bounds(step, -80, 2, MACRO)
    dial = center("dial")
    pouch = center("case")
    for i, (at, span, yaw, pitch) in enumerate(
        (
            (dial + [0.056, -0.055, 0], 0.245, 12, 7),
            (pouch + [0.049, -0.009, -0.009], 0.249, -142, 7),
            (mid + [0.015, 0.112, -0.024], 0.330, -64, 7),
            (np.array(target), foot_span * 1.07, -80, 2),
        )
    ):
        pose = STILLS[1] if i == 3 else STILLS[0]
        yield {
            "id": f"{base}_detail_{i}",
            "group": "detail",
            "base": base,
            "objects": data[pose][1],
            "pose": pose,
            "target": at.tolist(),
            "span": span,
            "size": MACRO,
            "yaw": yaw,
            "pitch": pitch,
        }


def prepare(work):
    catalog = json.loads((LIB / "catalog.json").read_text())["assets"]
    (work / "frames").mkdir(exist_ok=True, parents=True)
    for name in GROOM_MAPS:
        save(work / (name + ".png"), _ktx_rgba8((HAIR_DIR / (name + ".ktx2")).read_bytes()))
    shots = []
    for base in FITS:
        model = Photograph(work, Form(base, "desktop"), catalog)
        shots.extend(closeups(model))
        for i, (outfit, *_) in enumerate(OUTFITS):
            for j in range(4):
                shot = full(model, base, i, j, outfit, STILLS[0], FIGURE)
                shot["pose"] = STILLS[0]
                shots.append(shot)
    for shot in shots:
        shot["samples"] = 48
    (work / "shots.json").write_text(json.dumps(shots, indent=2) + "\n")
    print("Prepared", len(shots), "frames", flush=True)


def layout(page):
    if page < 2:
        base = FITS[page]
        for row, (_key, name, caption) in enumerate(OUTFITS):
            yield name, caption, FIGURE, [(f"{base}_{row}_{j}", label) for j, label in enumerate(TURNS)]
    else:
        for base in FITS:
            yield (
                base.title(),
                "Idle 00   /   Walk 13   /   Run 36",
                LOWER,
                [(f"{base}_lower_{j}", label) for j, label in enumerate(CLOSE)],
            )
            yield (
                base.title() + " details",
                "Waist, hardware, shaft and outsole",
                MACRO,
                [(f"{base}_detail_{j}", label) for j, label in enumerate(DETAIL)],
            )


def compose(work, page):
    """Use each camera frame at native dimensions, with labels outside the image."""
    rows = list(layout(page))
    unit = 1.27 if page == 2 else 1

    def px(n):
        return round(n * unit)

    gap = 12
    margin, header, line, legend, foot = map(px, (43, 158, 70, 51, 78))

    def total(row):
        return len(row[3]) * (row[2][0] + gap) - gap

    width = total(rows[0])
    tools.require(all(total(r) == width for r in rows), "Incompatible row widths")
    height = header + foot + sum(line + legend + r[2][1] for r in rows)
    paper = "#101820"
    grey = "#b8c9d2"
    light = "#f4f6f7"
    accent = "#9fd8cf"
    brass = "#e0b971"
    rule = "#425460"
    sheet = Image.new("RGB", (2 * margin + width, height), paper)
    pen = ImageDraw.Draw(sheet)

    def label(x, y, text, pt, colour=light, *, bold=False, mono=False, anchor="lm"):
        pen.text((x, y), text, fill=colour, font=font(px(pt), bold=bold, mono=mono), anchor=anchor)

    right = width + margin
    label(margin, px(41), "FOUNDRY 3D    /    WAVE 3    /    FIELD COLLECTION", 22, brass, mono=True)
    label(right, px(41), f"CYCLES METAL    /    {page + 1:02} OF 03", 22, accent, mono=True, anchor="rm")
    title = ("Masculine wardrobe", "Feminine wardrobe", "Field trousers, harness and boots")[page]
    label(margin, px(102), title, 57, bold=True)
    label(
        right,
        px(105),
        "Desktop    /    Default build    /    " + ("Field layers only" if page == 2 else "Idle 00"),
        29,
        grey,
        anchor="rm",
    )
    y = header
    for idx, (name, note, (w, h), cells) in enumerate(rows):
        pen.line((margin, y, right, y), fill=rule, width=2)
        label(margin, y + px(36), f"{idx + 1:02}", 25, brass, mono=True)
        label(margin + px(56), y + px(36), name, 34, bold=True)
        label(right, y + px(36), note, 27, grey, anchor="rm")
        y += line
        for j, (key, caption) in enumerate(cells):
            x = margin + j * (w + gap)
            with Image.open(work / "frames" / (key + ".png")) as panel:
                tools.require(panel.size == (w, h), "Unexpected diagnostic dimensions for " + key)
                sheet.paste(panel, (x, y))
            label(x, y + h + px(24), caption, 24, bold=True)
        y += h + legend
    pen.line((margin, y, right, y), fill=rule, width=2)
    footer = (
        "Tripo PBR    /    Sculpted field belt    /    Four dye channels"
        if page == 2
        else ("Fitted field trousers and boots    /    XPBD survey cloak    /    Broadcast White ceramic")
    )
    label(margin, y + px(37), footer, 23, grey)
    label(right, y + px(37), "BLENDER 5.3    /    48 SAMPLES", 21, accent, mono=True, anchor="rm")
    path = work.parent.parent / ("wave3_final_" + PAGES[page] + ".png")
    sheet.save(path, compress_level=4)
    print(path.name, sheet.size, flush=True)
    sheet.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", type=Path, required=True)
    steps = ("prepare", "render", "sheets")
    parser.add_argument("--steps", nargs="+", choices=steps, default=steps)
    args = parser.parse_args()
    work = args.qa.resolve() / "studio"
    if "prepare" in args.steps:
        prepare(work)
    if "render" in args.steps:
        # Bound the resident path state on unified-memory machines even
        # when the driver reports the entire address space as available.
        env = {
            **os.environ,
            "CYCLES_CONCURRENT_STATES_MAX": "131072",
            "CYCLES_CONCURRENT_STATES_MIN": "32768",
            "CYCLES_CONCURRENT_STATES_BASELINE": "65536",
        }
        tools.run_blender_script(HERE / "tripo_metal.py", [work], offline=True, threads=4, env=env)
    if "sheets" in args.steps:
        shots = json.loads((work / "shots.json").read_text())
        rendered = json.loads((work / "metal.json").read_text())
        tools.require([r["shot"] for r in rendered] == [s["id"] for s in shots], "Missing Metal renders")
        for page in range(3):
            compose(work, page)


if __name__ == "__main__":
    main()
