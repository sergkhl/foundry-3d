"""Linear-light Cycles material inputs from the installed skin shader channels.

Perform the RNM and pigment math in UV space before rendering. No lighting,
camera-space edits, or substitute marks are added to the portrait frames.
"""

import numpy as np
import realism
from avatar_rig_kit._portrait import linear_to_srgb, rgb8, srgb_to_linear
from avatar_rig_kit.armpit_qa import _ktx_rgba8
from PIL import Image

# Skin reference RGB, undertone multiplier, crease floor and ARKit expression.
LOOKS = (
    (
        "Light / cool",
        (241, 198, 173),
        (1.03, 0.96, 1.06),
        0.44,
        {"browInnerUp": 0.63, "browOuterUpLeft": 0.45, "browOuterUpRight": 0.23},
    ),
    (
        "Medium / neutral",
        (186, 121, 88),
        (1, 1, 1),
        0.80,
        {
            "mouthSmileLeft": 0.79,
            "mouthSmileRight": 0.86,
            "cheekSquintLeft": 0.35,
            "cheekSquintRight": 0.37,
            "eyeSquintLeft": 0.47,
            "eyeSquintRight": 0.48,
        },
    ),
    (
        "Deep / warm",
        (112, 70, 54),
        (1.06, 1.01, 0.88),
        0.63,
        {"browDownLeft": 0.72, "browDownRight": 0.68, "eyeSquintLeft": 0.21, "eyeSquintRight": 0.24},
    ),
)


def image(array, size):
    if array.shape[:2] == (size, size):
        return array.astype(np.float32) / 255
    tile = Image.fromarray(array).resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(tile, np.float32) / 255


def store(path, pixels):
    Image.fromarray(rgb8(pixels)).save(path, compress_level=1)


def blend(a, b, mask):
    return a + (b - a) * mask[..., None]


def tint(rgb, skin, tone, shift):
    ref = srgb_to_linear(np.array([230, 190, 158], np.float32))
    target = srgb_to_linear(np.asarray(tone, np.float32)) * np.array(shift, np.float32)
    return blend(rgb, rgb * (target / ref), skin)


def crease_weights(arkit, age):
    def both(name):
        return max(arkit.get(name + side, 0) for side in ("Left", "Right"))

    smile = both("mouthSmile")
    expression = np.array(
        [
            max(arkit.get("browInnerUp", 0), both("browOuterUp")),
            both("browDown"),
            max(both("eyeSquint"), both("cheekSquint"), smile * 0.5),
            smile,
        ],
        np.float32,
    )
    floor = np.array([0.52, 0.38, 0.48, 0.58], np.float32) * age * (0.35 + 0.65 * age)
    return 1 - (1 - expression) * (1 - floor)


def face_maps(refs, maps):
    # Decode all four channels separately. RGBA resizing as a colour image
    # would premultiply the lip and eye masks by the scar opacity.
    n = len(maps["head_albedo"])
    skin = image(_ktx_rgba8(refs["head_tint_ktx2"].read_bytes())[:, :, 0], n)
    decal = _ktx_rgba8(realism.resident_decal(refs["cosmetic_decal_ktx2"]))
    marks = []
    for box in realism.mark_cells(len(decal)):
        mask = np.roll(decal[:, :, 3] * box, -round(realism.MARK_DV * len(decal)), axis=0)
        marks.append(image(mask, n))
    pores = _ktx_rgba8(refs["micro_pore_ktx2"].read_bytes())
    assert n == 16 * len(pores)
    pore = np.tile(pores, (16, 16, 1)).astype(np.float32) / 255
    wrinkle = _ktx_rgba8(refs["wrinkle_ktx2"].read_bytes())
    return {
        "skin": skin,
        "marks": marks,
        "pore": pore,
        "wrinkle": wrinkle,
        "albedo": srgb_to_linear(maps["head_albedo"]),
        "normal": 2 * image(maps["head_nrm"], n) - 1,
        "orm": image(maps["head_orm"], n),
        "decal": image(decal[:, :, :3], n),
    }


def complexion(folder, tag, data, look, active):
    _, tone, shift, age, arkit = LOOKS[look]
    skin, pore, mark = data["skin"], data["pore"], data["marks"][look] * active
    lips, rim, pigment = np.moveaxis(data["decal"], -1, 0)
    # The skin tint excludes lip and brow pigment. Keep the adaptation of
    # their underlying luminance continuous across the feathered borders.
    pigment_base = skin.copy()
    pigment_base[: int(0.73 * len(skin))] = 1
    rgb = tint(data["albedo"], pigment_base, tone, shift)
    melanin = look * 0.5
    # Preserve lip crease luminance, including the inner seal.
    luma = np.sum(rgb * np.array([0.2126, 0.7152, 0.0722], np.float32), axis=2)
    rose = np.array([0.52, 0.115, 0.126], np.float32) * (1 - 0.48 * melanin)
    lipstick = (luma / (0.28 - 0.17 * melanin)).clip(0.31, 1.25)[..., None] * rose
    rgb = blend(rgb, lipstick, lips * (0.25 + 0.54 * active))
    rgb *= 1 - 0.77 * active * rim[..., None]
    if active:
        zone = pigment * skin
        # Separate the broad cheek colour from the high frequency melanin.
        blush = zone.clip(0, 0.30)
        rgb *= 1 - np.array([0.04, 0.36, 0.28], np.float32) * blush[..., None]
        spots = ((zone - 0.275) * 1.93).clip(0, 1)
        rgb *= 1 - np.array([0.46, 0.51, 0.57], np.float32) * spots[..., None]
        if look == 2:
            rgb = blend(rgb, np.array([0.74, 0.70, 0.64], np.float32), mark * 0.96)
        else:
            scar = rgb * [1.14, 0.94, 0.92] + np.array([0.155, 0.083, 0.072], np.float32)
            rgb = blend(rgb, scar.astype(np.float32), mark * 0.92)
    weights = crease_weights(arkit if active else {}, age if active else 0.10)
    crease = image(rgb8(data["wrinkle"].astype(np.float32) @ weights), len(skin))
    shade = 1 - 0.35 * crease - 0.24 * crease**2
    amount = skin * (0.53 + 0.15 * active)
    rgb *= (shade * (1 + amount * (pore[:, :, 2] - 1)))[..., None]
    store(folder / f"head_{tag}_albedo.png", linear_to_srgb(rgb))
    # The normal texture uses Blender's positive V direction. The crease
    # slope is measured in downward glTF rows and changes sign on Y.
    dy, dx = np.gradient(crease - (0.16 if look == 2 else 0.28) * mark, axis=(0, 1))
    detail = (pore[:, :, :2] - 128 / 255) * amount[..., None] * [2.0, -2.0]
    detail = detail.astype(np.float32)
    detail[:, :, 0] += dx * 6.5
    detail[:, :, 1] -= dy * 6.5
    nz = np.sqrt(np.maximum(0, 1 - (detail**2).sum(2)))
    n = data["normal"].copy()
    n[:, :, 2] += 1
    scale = nz - (n[:, :, :2] * detail).sum(2) / np.maximum(n[:, :, 2], 1e-5)
    out = n * scale[..., None]
    out[:, :, :2] += detail
    out[:, :, 2] -= nz
    out /= np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-5)
    store(folder / f"head_{tag}_nrm.png", 127.5 * (out + 1))
    orm = data["orm"].copy()
    orm[:, :, 1] += (pore[:, :, 3] - 0.36) * amount * 0.18 + crease * 0.12 - lips * 0.07 + mark * 0.10
    store(folder / f"head_{tag}_orm.png", 255 * orm)


def prepare_complexions(folder, refs, maps, pose):
    data = face_maps(refs, maps)
    body = maps["body_albedo"]
    masks = _ktx_rgba8(refs["body_tint_ktx2"].read_bytes())
    uncovered = image(255 - masks.max(axis=2), len(body))
    for look, (_, tone, shift, age, arkit) in enumerate(LOOKS):
        albedo = linear_to_srgb(tint(srgb_to_linear(body), uncovered, tone, shift))
        for active in (0, 1):
            tag = f"tone{look}_{active}"
            pose(tag, arkit if active else {}, {"age": 0.67 * age} if active else {})
            complexion(folder, tag, data, look, active)
            store(folder / f"body_{tag}_albedo.png", albedo)
            for channel in ("nrm", "orm"):
                store(folder / f"body_{tag}_{channel}.png", maps["body_" + channel])
