"""Four Cycles inspection sheets for the first wardrobe repair pass.

Use a verified output directory containing checks/ and wave3_metrics.json.
The four sheets are written beside that directory. Only the belt sheet uses
editable geometry. The other three show the delivered desktop GLBs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from avatar_rig_kit import _tooling as tools
from diagnostic import STILLS, Photograph, font, prepare_shared
from patterns import BASES, LIB, Form
from photometry import measure
from PIL import Image, ImageDraw
from verify import quick

HERE = Path(__file__).resolve().parent
FITS = BASES[:2]
ANGLES = (0, -38, 180, -90)
TURNS = ("Front", "3/4", "Rear", "Side")
BELT = ("front", "oblique", "side", "rear")
DETAILS = ("clasp", "strap", "vials", "pouch")
STAGES = ("prepare", "figures", "belt", "sheets")
PAGES = (
    ("cloak_and_everyday", "Survey cloak and everyday wear", "Idle 00 and Run 36    /    XPBD"),
    ("ceramic_suit", "Ceramic suit", "Broadcast White    /    #f5f4f0"),
    ("headgear_hair", "Headgear and hair", "Clear 0.20    /    Dark HUD 0.90"),
    ("field_belt", "Field belt and sample carrier", "Two editable fits    /    4-channel dye map"),
)
GROUPS = ("day", "suit", "gear", "belt")
GEAR_VIEWS = (
    (("goggles", 0, 4), ("goggles", -50, 4), ("goggles", 50, 4), ("goggles", 0, 22)),
    (("visor20", 0, 4), ("visor20", -41, 4), ("visor20", 41, 4), ("visor20", -90, 1)),
    (("visor90", 0, 4), ("visor90", -38, 4), ("visor90", -136, 7), ("visor90", 180, 9)),
)


def full(model, group, row, col, outfit, frame, size):
    """Fit both axes after projection, including the raised heel and free hem."""
    yaw = ANGLES[col]
    shot = model.shot(group, row, col, outfit, yaw, frame=frame, full=True)
    _, points, _, _ = model.prepare(outfit, frame)
    angle, pitch = np.radians([yaw, shot["pitch"]])
    horizontal = np.array([np.cos(angle), 0, -np.sin(angle)])
    vertical = np.array([-np.sin(angle) * np.sin(pitch), np.cos(pitch), -np.cos(angle) * np.sin(pitch)])
    xy = points @ np.stack([horizontal, vertical]).T
    low, high = xy.min(0), xy.max(0)
    right, up = (low + high) * 0.5
    span = max((high[0] - low[0]) * size[1] / size[0] * 1.102, (high[1] - low[1]) * 1.095)
    if frame == STILLS[0]:
        span = max(span, model.b.pick(1.956, 1.86))
    at = right * horizontal + up * vertical
    shot.update(target=at.tolist(), span=span, size=size)
    return shot


def series(model):
    offset = int(model.b.fem)
    for row, (outfit, frame) in enumerate(
        (
            ("survey", STILLS[0]),
            ("survey", STILLS[2]),
            ("everyday", STILLS[0]),
            ("jacket", STILLS[0]),
        )
    ):
        for col in range(4):
            yield full(model, "day", row + 4 * offset, col, outfit, frame, (728, 1120))
    # Keep the lifted foot visible from the other side of the stride.
    # These four views also expose the edge joins below the shoulder.
    for col, (angle, pitch, at, span) in enumerate(
        (
            (-37, 4, (-0.086, 1.342, 0.058), 0.775),
            (-156, 6, (-0.045, 1.325, -0.082), 0.728),
            (-61, 3, (-0.112, 1.139, 0.107), 0.953),
            (-110, -36, (0.092, 0.733, -0.555), 1.14),
        )
    ):
        shot = model.shot("day", 10 + offset, col, "survey", angle, frame=STILLS[0 if col < 2 else 2])
        target = (np.array(at) * model.b.h).tolist()
        shot.update(size=(728, 728), pitch=pitch, target=target, span=span * model.b.h)
        if col == 3:
            shot["underHem"] = True
        yield shot
    # Torso-scale views show the stitch line, stand and the actual
    # overlap with the existing waistband, at the same pose as above.
    for col, (outfit, angle, height, span) in enumerate(
        (
            ("everyday", -31, 1.236, 0.74),
            ("everyday", -104, 1.094, 0.551),
            ("jacket", -28, 1.247, 0.785),
            ("jacket", -149, 1.341, 0.665),
        )
    ):
        shot = model.shot("day", 8 + offset, col, outfit, angle)
        shot.update(size=(728, 728), target=[-0.032, height * model.b.h, 0.016], span=span * model.b.h)
        yield shot
    for col in range(4):
        yield full(model, "suit", offset, col, "ceramic", STILLS[0], (978, 1392))
    for col, frame in enumerate((*STILLS, STILLS[0])):
        yaw = -41 if col < 3 else -147
        shot = model.shot("suit", 2 + offset, col, "ceramic", yaw, frame=frame)
        _, _, head, chest = model.prepare("ceramic", frame)
        bias = -0.046 if col < 3 else 0
        target = chest * 0.77 + head * 0.23 + [bias, 0, 0.008]
        shot.update(size=(978, 864), target=target.tolist(), span=model.b.pick(0.664, 0.611))
        yield shot
    for col, angle in enumerate((-36, -133)):
        shot = model.shot("suit", 4, 2 * offset + col, "ceramic", angle)
        shot.update(
            size=(978, 864),
            pitch=5,
            target=[0, model.b.pick(0.272, 0.255), 0.003],
            span=model.b.pick(0.65, 0.625),
        )
        yield shot
    for i, group in enumerate(GEAR_VIEWS):
        for col, (tag, yaw, pitch) in enumerate(group):
            shot = model.shot("gear", 2 * i + offset, col, "gear", yaw, accessory=tag)
            _, _, head, chest = model.prepare("gear", STILLS[0], tag)
            clearance = i == 2 and col >= 2
            if clearance:
                target = head + (chest - head) * 0.31
                span = model.b.pick(0.671, 0.616)
            else:
                target = head + [0, model.b.pick(0.042, 0.039), 0]
                span = model.b.pick(0.411, 0.383)
            shot.update(size=(860, 804), span=span, pitch=pitch, target=target.tolist())
            yield shot


def prepare(work, samples, scale=1.0):
    (work / "frames").mkdir(parents=True, exist_ok=True)
    prepare_shared(work)
    entries = json.loads((LIB / "catalog.json").read_text())["assets"]
    shots = []
    for base in FITS:
        model = Photograph(work, Form(base, "desktop"), entries)
        for shot in series(model):
            shot["samples"] = samples
            shot["size"] = [round(p * scale) for p in shot["size"]]
            shots.append(shot)
    expected = {key for group in GROUPS[:3] for _, _, cells in rows(group) for key, _ in cells}
    tools.require(
        len(shots) == len(expected) and {shot["id"] for shot in shots} == expected, "Missing inspection views"
    )
    (work / "shots.json").write_text(json.dumps(shots, indent=2, allow_nan=False) + "\n")
    return shots


def panel(work, key):
    with Image.open(work / "frames" / (key + ".png")) as frame:
        return frame.convert("RGB")


def rows(group):
    """Row heading, small caption and a list of labelled inspection frames."""

    def poses(idx, labels):
        return [(f"{group}_{idx}_{i}", label) for i, label in enumerate(labels)]

    if group == "day":
        for k, (title, caption) in enumerate(
            (
                ("Survey cloak   /   Idle 00", "Open front, shoulder seam and vertical drape"),
                ("Survey cloak   /   Run 36", "Arm swing and rear foot clearance"),
                ("Cotton T-shirt   /   Idle 00", "Drop shoulder, single hem and waistband overlap"),
                ("Tech jacket   /   Idle 00", "Woven body, satin panels and raised zipper"),
            )
        ):
            yield title, caption, poses(k, TURNS) + poses(k + 4, TURNS)
        labels = ("Lapel and seam", "Hood folds", "Arm opening", "Calf and heel")
        yield "Cloak details", "Idle 00 and Run 36", poses(10, labels) + poses(11, labels)
        labels = ("T-shirt fit", "Cuff and hem", "Zip and collar", "Back yoke")
        yield "Construction", "T-shirt and jacket   /   Idle 00", poses(8, labels) + poses(9, labels)
    elif group == "suit":
        for i, base in enumerate(FITS):
            yield base.title(), "Idle 00", poses(i, TURNS)
        for i, base in enumerate(FITS):
            yield (
                base.title() + "   /   Articulation",
                "Collar, chest, armhole and back plates",
                poses(2 + i, ("Idle 00", "Walk 13", "Run 36", "Rear 3/4   -   Idle 00")),
            )
        yield (
            "Greaves and boots",
            "Knee articulation, calf guards and heel quarters",
            poses(
                4,
                (
                    "Masculine   /   3/4",
                    "Masculine   /   Rear 3/4",
                    "Feminine   /   3/4",
                    "Feminine   /   Rear 3/4",
                ),
            ),
        )
    elif group == "gear":
        for k, (title, labels) in enumerate(
            (
                ("Forehead goggles", ("Front", "Right temple", "Left temple", "Upper rims")),
                ("Helmet   /   Clear 0.20", ("Front", "Right cheek", "Left cheek", "Profile")),
                ("Helmet   /   Dark HUD 0.90", ("Front", "3/4", "Hood clearance", "Rear")),
            )
        ):
            for i, style in enumerate(("Masculine   /   Swept Part", "Feminine   /   Feathered Layers")):
                yield title, style, poses(k * 2 + i, labels)
    else:
        for base in FITS:
            keys = [f"belt_{base}_{name}" for name in BELT]
            yield (
                base.title(),
                "Waist silhouette",
                list(zip(keys, ("Front", "3/4", "Left side", "Rear"), strict=True)),
            )
        labels = ("Compass buckle", "Buckle and eyelets", "Sample canisters", "Stitched pouch")
        yield (
            "Hardware and finishing",
            "Masculine fit",
            [("belt_masculine_" + name, label) for name, label in zip(DETAILS, labels, strict=True)],
        )


def sheet(destination, work, number):
    """Use the unaltered pixels at native size, with external text and dividers."""
    group = GROUPS[number]
    name, title, subtitle = PAGES[number]
    table = list(rows(group))
    heights = []
    for _, _, cells in table:
        with Image.open(work / "frames" / (cells[0][0] + ".png")) as first:
            width, height = first.size
            heights.append(height)
    ncols = len(table[0][2])
    unit = width / 920 * (1.32 if ncols == 8 else 1.0)

    def px(k):
        return round(k * unit)

    margin, gap, split, header, heading, legend, footer = map(px, (49, 12, 35, 168, 79, 61, 76))
    size = (
        2 * margin + ncols * width + (ncols - 1) * gap + (split if ncols == 8 else 0),
        header + len(table) * (heading + legend) + sum(heights) + footer,
    )
    paper = "#101820"
    white = "#f2f5f7"
    grey = "#bac9d2"
    highlight = "#e4bf80"
    accent = "#80cfce"
    result = Image.new("RGB", size, paper)
    draw = ImageDraw.Draw(result)

    def say(x, y, words, pt, tone=white, *, anchor="lm", bold=False, mono=False):
        fam = font(px(pt), bold=bold, mono=mono)
        draw.text((x, y), words, fill=tone, anchor=anchor, font=fam)

    right = size[0] - margin
    say(margin, px(43), "FOUNDRY 3D     /     WAVE 3     /     FIX PASS 01", 23, highlight, mono=True)
    say(margin, px(109), title, 61, bold=True)
    say(right, px(44), f"CYCLES     /     {number + 1:02}   OF   04", 23, accent, anchor="rm", mono=True)
    say(right, px(112), subtitle, 31, grey, anchor="rm")
    y = header
    for row, ((label, caption, cells), height) in enumerate(zip(table, heights, strict=True)):
        draw.line((margin, y, right, y), fill="#394954", width=max(px(2), 1))
        say(margin, y + px(42), f"{row + 1:02}", 26, highlight, mono=True)
        say(margin + px(64), y + px(41), label, 36, bold=True)
        say(right, y + px(41), caption, 30, grey, anchor="rm")
        y += heading
        for col, (key, view) in enumerate(cells):
            x = margin + col * (width + gap) + (split if col >= 4 else 0)
            block = panel(work, key)
            tools.require(block.size == (width, height), "Invalid size for " + key)
            result.paste(block, (x, y))
            block.close()
            here = y + height + px(29)
            if ncols == 8:
                say(
                    x,
                    here,
                    "MASCULINE" if col < 4 else "FEMININE",
                    21,
                    accent if col < 4 else highlight,
                    mono=True,
                )
                say(x + px(156), here, view, 26, bold=True)
            else:
                say(x, here, view, 27, bold=True)
        y += height + legend
    draw.line((margin, y, right, y), fill="#394954", width=max(px(2), 1))
    purpose = (
        "Desktop GLBs   /   Simulated 16 x 16 panel   /   Existing field pants and boots",
        "Desktop GLBs   /   Shared neutral lights   /   Channel G ceramic",
        "Desktop GLBs   /   Idle 00   /   Full goggleTuck and hatTuck",
        "Standalone Blender source   /   R glass and enamel    G leather    B brass    A steel",
    )[number]
    say(margin, y + px(38), purpose, 25, grey)
    say(right, y + px(38), "BLENDER 5.3", 22, accent, anchor="rm", mono=True)
    path = destination / ("wave3_fix1_" + name + ".png")
    result.save(path, compress_level=4)
    result.close()
    print("Saved", path.name, size, flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory with certified data, e.g. qa/fix1"
    )
    parser.add_argument("--samples", type=int, default=56)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--threads", type=int, default=7)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    args = parser.parse_args()
    output = args.output.resolve()
    work = output / "looks"
    report = quick(output)
    stamp = work / "delivery.sha256"
    if "prepare" in args.stages:
        prepare(work, args.samples, args.scale)
        stamp.write_text(report["inputsSHA256"] + "\n")
    tools.require(stamp.read_text().strip() == report["inputsSHA256"], "Rebuild the studio for this delivery")
    if "figures" in args.stages:
        tools.run_blender_script(HERE / "cycles.py", [work, args.device], threads=args.threads, offline=True)
    if "belt" in args.stages:
        tools.run_blender_script(
            HERE / "build_field_belt.py",
            [
                "--render",
                work / "frames",
                "--samples",
                str(args.samples),
                "--width",
                str(round(1220 * args.scale)),
            ],
            threads=args.threads,
            offline=True,
        )
    if "sheets" in args.stages:
        quick(output)
        measure(work)
        for n in range(len(PAGES)):
            sheet(output.parent, work, n)


if __name__ == "__main__":
    main()
