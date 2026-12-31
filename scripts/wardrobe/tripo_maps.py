"""Transfer the delighted PBR layers and the sculpt finishes to two game atlases.

This step runs with the project's Python environment. Ambient visibility is
a linear ORM channel and never darkens the colour texture. The four tint
weights are data, including the fourth byte on transparent texels.
"""

import json

import numpy as np
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit._tooling import require, smooth, unit
from avatar_rig_kit.cage_baker import encode_linear_uastc_tint_mask
from headgear import tint
from patterns import DYES
from PIL import Image
from tripo_cut import RECTS

BOOTS = ("upper", "sole", "tread", "binding")
PANTS = (
    "leg",
    "seat",
    "band",
    "sling",
    "dial",
    "case",
    "gusset",
    "vial",
    "lid",
    "side",
    "stabilizer",
    "strap-edge",
    "hanger",
    "bracket",
)


def sample(layer, uv):
    """Bilinear sample at glTF image coordinates, no colour conversion."""
    if layer.ndim == 2:
        layer = layer[:, :, None]
    h, w = layer.shape[:2]
    p = (uv * np.array([w, h], dtype="f4") - 0.5).clip([0, 0], [w - 1.001, h - 1.001])
    x, y = np.floor(p).astype(int).T
    u, v = (p - np.floor(p)).astype("f4").T
    a, b = u[:, None], v[:, None]
    return (1 - b) * ((1 - a) * layer[y, x] + a * layer[y, x + 1]) + b * (
        (1 - a) * layer[y + 1, x] + a * layer[y + 1, x + 1]
    )


def bytes8(x):
    return np.rint(np.clip(x, 0, 255)).astype(np.uint8)


def relief(n, strength):
    """Prevent tangents from flipping at an undercut in the sculpt."""
    n = n.copy()
    n[:, 2] = np.maximum(n[:, 2], 0.32)
    n[:, :2] *= np.broadcast_to(strength, len(n))[:, None]
    return unit(n)


def combine(weights, grey, ao, rough, metal, normal):
    w = weights / np.maximum(1.0e-8, weights.sum(1, keepdims=True))
    return bytes8(np.column_stack((w * 255, grey, ao, rough, metal, 127.5 * (1 + normal))))


def calf_straps(x, y, xyz, base, rm):
    """Locate the strap courses and follow the curved toe bridge.

    The outlines below are measured on the common 1024-unit chart. The
    projected metallic channel separates the buckle frames from their
    tongues. The distressed seam follows the original leather edge.
    """
    height = xyz[:, 1]
    rings = np.minimum(abs(height - 729.4), abs(height - 557))
    calf = smooth(33, 28.5, rings)
    # The two sides meet the welt behind the arch.
    u, top, bottom = np.array(
        [
            [156, 940, 944],
            [167, 857, 949],
            [175, 805, 940],
            [190, 754, 879],
            [204, 719, 825],
            [220, 684, 794],
            [235, 665, 756],
            [250, 648, 734],
            [280, 627, 707],
            [310, 613, 688],
            [340, 603, 676],
            [370, 598, 670],
            [406, 596, 667],
            [445, 598, 669],
            [475, 603, 676],
            [505, 612, 689],
            [535, 626, 706],
            [565, 648, 735],
            [580, 663, 758],
            [595, 683, 792],
            [610, 709, 833],
            [625, 751, 890],
            [640, 805, 933],
            [654, 858, 950],
            [667, 940, 944],
        ]
    ).T
    edge = np.minimum(y - np.interp(x, u, top), np.interp(x, u, bottom) - y)
    strap = smooth(-2, 2, edge) * smooth(155, 165, x) * smooth(669, 655, x)
    warm = smooth(2, 11, base[:, 0] - base[:, 2])
    strap = np.maximum(strap, warm * smooth(-11, 0, edge) * smooth(159, 188, x) * smooth(658, 625, x))
    leather = np.maximum(calf, strap)
    region = smooth(58, 41, rings) * smooth(50, 31, abs(x - 211))
    metal = region * np.maximum(smooth(23, 132, rm[:, 2]), smooth(73, 117, base.mean(1)))
    # Engaged prong on the inner lip of each rectangular steel frame.
    center = np.minimum(abs(y - 180.4), abs(y - 354.5))
    pin = smooth(5.8, 3.5, center) * smooth(223, 228, x) * smooth(241, 236, x)
    fork = pin * smooth(62, 118, base.mean(1))
    # Saddle stitches follow the two real calf bands and arch over the
    # instep. Keep the holes and the inside of the keeper in leather.
    calf_seam = smooth(3.3, 0.4, abs(rings - 23.3)) * (1 - region)
    bridge_seam = smooth(2.5, 0.5, abs(edge - 6.4)) * strap
    thread = smooth(-0.34, 0.35, np.sin(0.8 * x + 0.2 * y))
    stitches = np.maximum(calf_seam, bridge_seam) * thread * smooth(25, 48, base[:, 0])
    brass = np.maximum(fork, stitches * 0.25)
    steel = metal * (1 - brass)
    free = 1 - steel - brass
    return np.c_[free * (1 - leather), free * leather, brass, steel]


def tripo(tile, x, y, a, maps):
    uv = a[:, :2]
    base, rm, nrm = (sample(maps[k], uv) for k in ("base", "rm", "normal"))
    vis = sample(maps["ao"], uv)[:, 0] / 255
    n = np.einsum("nij,nj->ni", a[:, 2:11].reshape(-1, 3, 3), unit(nrm / 127.5 - 1))
    shade = base @ np.array([0.2126, 0.7152, 0.0722])
    rough, metal = rm[:, 1], rm[:, 2]
    weights = np.zeros((len(a), 4))
    weights[:, 0] = 1
    if tile == "upper":
        weights = calf_straps(x, y, a[:, 11:], base, rm)
        trim = weights[:, 2:].sum(1)
        leather = weights[:, 1]
        grain = np.sin(x * 1.87 + y * 1.24) * np.sin(x * 0.88 - y * 2.36)
        wear = np.sin(0.047 * x - 0.105 * y) + np.sin(0.093 * x + 0.146 * y)
        grey = np.clip(80 + 3.4 * (shade - 48) + (18 + 6 * wear) * leather + 5 * grain, 11, 230)
        grey += trim * (192 - grey)
        rough = np.maximum(rough - 8 * leather + 11 * grain, 120) * (1 - trim) + trim * 81
        metal = np.maximum(metal, trim * 211)
        n[:, 0] += 0.042 * grain * (1 - trim)
        n = relief(n, 1.0)
    elif tile == "sole":
        grey = np.clip((shade - 20) * 2.5, 9, 100)
        n = relief(n, 0.64)
    else:
        # Measured source twill. Increase local contrast at piping, panel
        # edges and pocket welts before the runtime's luma compression.
        panel = smooth(5.7, 9.5, base[:, 2] - base[:, 1]) * smooth(51, 66, shade)
        # The reinforcement is the same dye over a tighter weave. Give
        # it a legible satin reflection alongside the matte raised twill.
        weave = np.sin(1.57 * x + 1.93 * y) * (0.72 + 0.28 * np.sin(1.61 * x - 1.4 * y))
        grey = np.clip(62 + (shade - 55) * 4.85 + panel * 68 + 4 * weave, 12, 232)
        rough = np.clip(rough - 5 - panel * 41 + weave * 9, 125, 238)
        n[:, :2] += (weave * (1 - 0.55 * panel))[:, None] * [0.046, 0.035]
        strength = 1.17
        if tile == "leg":
            # At the saddle the two thighs share one inseam. Ease the
            # opposed projections into that seam to keep the tangent
            # field continuous when the legs separate in a stride.
            saddle = np.maximum(smooth(238, 15, x), smooth(500, 593, x))
            strength *= 1 - 0.74 * saddle * smooth(151, 42, y)
        n = relief(n, strength)
        if tile == "seat":
            # Share half of the button across the two mirrored front edges.
            radius = np.hypot(x - 703, (y - 731) * 1.12)
            button = smooth(11.8, 9.8, radius)
            weights[:, 0] = 1 - button
            weights[:, 3] = button
            metal = metal * (1 - button) + button * 202
            rough = rough * (1 - button) + button * 85
            grey = grey * (1 - button) + button * (155 + 40 * np.cos(radius * 0.79))
            n = unit(
                n * (1 - button[:, None]) + unit(np.c_[x - 703, 731 - y, radius * 0 + 17]) * button[:, None]
            )
    ao = 255 * np.maximum(0.16, vis**1.32) * np.clip(1 - 0.14 * (1 - n[:, 2]), 0.8, 1)
    return combine(weights, grey, ao, rough, metal, n)


def sculpt(tile, x, y, a, other, materials, lanes, visibility):
    uv = a[:, :2]
    weights = sample(lanes, uv) / 255
    idx = a[:, 2].astype(int)
    table = list(materials.values())
    channels = np.array(["RGBA".index(e[0]) for e in table])
    require((np.argmax(weights, 1) == channels[idx]).all(), "Mismatched harness dye lane")
    alternate = other[:, 2].astype(int)
    secondary = sample(lanes, other[:, :2]) / 255
    require((np.argmax(secondary, 1) == channels[alternate]).all(), "Mismatched second harness dye lane")
    # Preserve individual stitches and dial marks where the pattern
    # lengths differ. Combine the two bakes on matching material faces.
    match = (idx == alternate) & ((a[:, 3:6] * other[:, 3:6]).sum(1) > 0.94)
    weights[match] = 0.5 * (weights[match] + secondary[match])
    pigment = np.array([list(bytes.fromhex(e[1])) for e in table])
    grey = (pigment[idx] @ np.array([0.213, 0.715, 0.072])) * 0.98
    rough, metal = (np.array([e[2:] for e in table])[idx] * 255).T
    finishes = np.array(list(materials))[idx]
    leather = weights[:, 1] > 0.9
    # Preserve natural interior variation while keeping the paint neutral.
    grain = np.sin(x * 1.49 + y * 2.31) * np.sin(x * 2.35 - y * 1.26)
    wear = np.sin(0.164 * x + 0.013 * y) + np.sin(0.051 * x - 0.14 * y) + np.sin(0.018 * x + 0.078 * y)
    grey[leather] = np.clip(grey[leather] * 1.19 - 33, 16, 229) + (0.055 * grey * wear + 6 * grain)[leather]
    rough[leather] += grain[leather] * 12
    # The field palette assigns the window bands to brass, with the
    # enamel and glass on primary and the brushed housings on steel.
    accent = finishes == "Window"
    weights[accent] = [0, 0, 1, 0]
    metal[accent] = 198
    rough[accent] = 77
    grey[finishes == "Flax"] = 228
    if tile == "sling":
        weights[finishes == "Silver"] = [0, 0, 0, 1]
    if tile in ("sling", "stabilizer", "case", "band", "hanger"):
        stitches = finishes == "Flax"
        weights[stitches] = [0, 0.74, 0.26, 0]
    vis = sample(visibility[0], uv)[:, 0] / 255
    second = sample(visibility[1], other[:, :2])[:, 0] / 255
    vis[match] = 0.5 * (vis[match] + second[match])
    normals = a[:, 3:6].copy()
    normals[match] = unit(normals[match] + other[match, 3:6])
    n = relief(normals, np.where(leather, 0.83, 0.96))
    n[:, 0] += leather * 0.034 * grain
    ao = 255 * np.maximum(0.16, vis**1.26)
    return combine(weights, grey, ao, rough, metal, unit(n))


def binding(tile, size):
    x, y, r, b = np.rint(np.array(RECTS[tile]) * size / 1024).astype(int)
    i, j = np.mgrid[y:b, x:r].reshape(2, -1)
    u, v = (j + 0.5 - x) / (r - x), (i + 0.5 - y) / (b - y)
    e = np.minimum(v, 1 - v)
    n = unit(np.c_[u * 0, (0.5 - v) * 1.35, np.ones_like(v)])
    w = np.zeros((len(i), 4))
    channel, grey, rough, metal = {
        "side": (3, 82, 96, 190),
        "strap-edge": (1, 41, 156, 0),
        "tread": (0, 31, 192, 0),
        "binding": (0, 49, 132, 0),
    }[tile]
    w[:, channel] = 1
    shade = grey + 10 * smooth(0.03, 0.19, e) + 4 * np.sin(u * 64)
    return i, j, combine(w, shade, 173 + 73 * smooth(0.0, 0.31, e), v * 0 + rough, v * 0 + metal, n)


def extend(sheet, used, steps):
    """Flood empty mip margins without mixing adjacent chart materials."""
    for _ in range(steps):
        before = used.copy()
        for dim, step in ((0, -1), (0, 1), (1, -1), (1, 1)):
            take = np.roll(before, step, axis=dim) & ~used
            i, j = np.nonzero(take)
            sheet[i, j] = sheet[(i - step * (dim == 0)) % len(sheet), (j - step * (dim == 1)) % len(sheet)]
            used[i, j] = True


def atlas(work, item, tier):
    size = 1024 if tier == "desktop" else 512
    folder = work / "capture"
    maps = {
        k: np.asarray(Image.open(folder / f"{item}-{k}.img").convert("RGB")) for k in ("base", "normal", "rm")
    }
    maps["ao"] = np.load(folder / f"{item}-ao.npy")
    board = np.zeros((size, size, 11), np.uint8)
    board[:] = [255, 0, 0, 0, 54, 255, 165, 0, 128, 128, 255]
    used = np.zeros((size, size), bool)
    if item == "field-pants":
        materials = json.loads((folder / "finishes.json").read_text())
        lanes = np.asarray(Image.open(folder / "Explorer_Field_Belt_Tint_RGBA.png"))
        vis = [np.load(folder / f"belt-{base}-ao.npy") for base in ("masculine", "feminine")]
    for tile in BOOTS if item == "boots" else PANTS:
        if tile in ("side", "strap-edge", "tread", "binding"):
            i, j, values = binding(tile, size)
        else:
            projection = work / "projection" / tier
            harness = tile not in ("leg", "seat", "upper", "sole")
            file = tile + ".npz"
            with np.load((projection / "masculine" if harness else projection) / file) as d:
                i, j, a = d["y"], d["x"], d["data"]
            x, y = (j + 0.5) * 1024 / size, (i + 0.5) * 1024 / size
            if harness:
                with np.load(projection / "feminine" / file) as d:
                    require(np.array_equal(d["y"], i) and np.array_equal(d["x"], j), "Harness chart mismatch")
                    values = sculpt(tile, x, y, a, d["data"], materials, lanes, vis)
            else:
                values = tripo(tile, x, y, a, maps)
        require(not np.any(used[i, j]), "Overlapping atlas charts")
        board[i, j] = values
        used[i, j] = True
    require((board[used, :4].max(0) == 255).all(), "Empty tint layer")
    extend(board, used, 12 if size == 1024 else 6)
    return board


def export(work, item, tier, *, encode=True):
    board = atlas(work, item, tier)
    folder = work / "maps" / item / tier
    folder.mkdir(parents=True, exist_ok=True)
    dyes = board[:, :, :4]
    base = np.repeat(board[:, :, 4:5], 3, axis=2)
    images = {
        "tint": dyes,
        "albedo": base,
        "nrm": board[:, :, 8:],
        "orm": board[:, :, 5:8],
        "preview": tint(base, dyes, DYES[item]),
    }
    for tag, pixels in images.items():
        Image.fromarray(pixels).save(folder / (tag + ".png"))
    print(item, tier, "dye coverage", (dyes > 128).sum((0, 1)), flush=True)
    if not encode:
        return
    encode_linear_uastc_tint_mask(dyes, folder / "tint.ktx2")
    for tag in ("albedo", "nrm", "orm"):
        colour = tag == "albedo"
        codec = "etc1s" if colour and item == "field-pants" else "uastc"
        path = folder / (tag + ".ktx2")
        tools.run_toktx(
            path,
            folder / (tag + ".png"),
            codec=codec,
            oetf="srgb" if colour else "linear",
            primaries="bt709" if colour else "none",
            uastc_quality=3,
            qlevel=247,
            clevel=3,
            extra_args=("--2d",),
        )
        tools.ktx_validate(path)
        print(path.name, codec, path.stat().st_size, flush=True)
