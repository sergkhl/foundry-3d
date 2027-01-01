"""Paint independent linear Head maps in the canonical glTF UV chart.

All drawing coordinates are 1024-unit chart coordinates, with +Y down.
The fixed mark cells are storage coordinates. Only the A lookup and its
cell test use the vertical offset. The Head, RGB and wrinkle UVs stay put.
"""

import argparse
import hashlib
import json
import struct
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from anatomy import bell, ramp
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit.cage_baker import verify_linear_uastc_tint_mask
from paint import lid_aperture, lip_bounds, u8
from PIL import Image

LIBRARY = tools.FOUNDRY_ROOT / "assets-library"
SHARED_ASSET_ID = "shared"
BASES = ("protagonist-masculine", "protagonist-feminine")
SHARED = Path("bases") / SHARED_ASSET_ID
SIZES = {"cosmetic_decal": 512, "micro_pore": 128, "wrinkle": 128}
MARKS = {
    "brow_scar": (0.55, 0.22, 0.72, 0.36),
    "cheek_scar": (0.24, 0.43, 0.42, 0.56),
    "nose_bridge_band": (0.42, 0.36, 0.58, 0.44),
}
MARK_DV = 44 / 512


def _chart(size):
    t = (np.arange(size, dtype=np.float32) + 0.5) * (1024 / size)
    return np.meshgrid(t, t)


def _reduce(field, size):
    scale = len(field) // size
    return field.reshape(size, scale, size, scale).mean(axis=(1, 3))


def _freckles(x, y):
    """Irregular satellites of small pigment clusters above the malar pads."""
    rng = np.random.default_rng(72102)
    freckles = np.zeros_like(x)
    for side in (-1, 1):
        for i in range(27):
            # The inner clusters are sparser and slightly higher on the nose.
            cx = side * (rng.uniform(4, 56) if i < 6 else rng.uniform(72, 219))
            cy = rng.normal(343 - 0.00155 * (abs(cx) - 133) ** 2, 14)
            for _ in range(int(rng.integers(2, 7))):
                px, py = rng.normal((cx, cy), (12.6, 8.1))
                if abs(px) > 234 or py < 304 or py > 397:
                    continue
                rx = rng.uniform(1.04, 2.59)
                ry = rx * rng.uniform(0.64, 1.14)
                cols = np.searchsorted(x[0], (px - 8, px + 8))
                rows = np.searchsorted(y[:, 0], (py - 8, py + 8))
                region = np.s_[slice(*rows), slice(*cols)]
                a, b = (x[region] - px) / rx, (y[region] - py) / ry
                footprint = np.hypot(a + rng.uniform(-0.32, 0.32) * b, b)
                opacity = ramp(1.65, 0.26, footprint) * rng.uniform(0.46, 0.97)
                freckles[region] = np.maximum(freckles[region], opacity)
    return freckles


def _scar(x, y, start, end, width):
    dx, dy = np.subtract(end, start)
    length = np.hypot(dx, dy)
    p, q = x - start[0], y - start[1]
    t = (p * dx + q * dy) / length**2
    d = (p * dy - q * dx) / length
    # Slight bends, intermittent thinner sections and the two raised edges.
    d -= 0.63 * np.sin(13 * t) + 0.39 * np.sin(33 * t) + 0.27 * np.sin(45 * t)
    taper = ramp(0, 0.27, t) * ramp(1, 0.67, t)
    radius = width * (0.54 + 0.46 * taper) * (1 + 0.16 * np.cos(29 * t))
    pressure = (0.84 + 0.16 * np.cos(21 * t)) * ramp(0, 0.1, t) * ramp(1, 0.92, t)
    return pressure * (0.78 * ramp(radius + 1.2, radius - 1.1, abs(d)) + 0.22 * bell(d, 0.6, 3.2))


def _marks(u, y):
    brow = _scar(u, y, (666, 148), (636, 234), 3.47)
    cheek = _scar(u, y, (289, 365), (379, 432), 2.78)
    # A radiused adhesive strip, two compressed margins and vent holes.
    x = abs(u - 512)
    v = y - (308 + 0.00158 * x**2)
    d = np.hypot(np.maximum(x - 56, 0), np.maximum(abs(v) - 7.8, 0)) - 5.5
    vents = np.zeros_like(u)
    for cx in (32, 41, 50):
        vents += bell(x, cx, 1.56) * (bell(v, 4.2, 1.55) + bell(v, -4.2, 1.55))
    band = ramp(0.7, -0.7, d) * (0.96 - 0.17 * bell(x, 23.5, 1.3) - 0.57 * vents)
    return np.maximum.reduce((brow, cheek, band))


def common_lips(x):
    # Use the portion of each vermilion shared by the three sculpts,
    # including the slightly wider mouth on the legacy UV chart.
    curves = [lip_bounds(x, female, legacy) for female, legacy in ((0, 0), (1, 0), (0, 1))]
    return (
        min(c[0] for c in curves),
        np.maximum.reduce([c[3] for c in curves]),
        np.minimum.reduce([c[4] for c in curves]),
    )


def cosmetics():
    u, y = _chart(2048)
    x = abs(u - 512)
    size, upper, lower = common_lips(x)
    lips = ramp(size, size - 9, x) * ramp(0, 6.5, y - upper) * ramp(0, 7.5, lower - y)
    # Leave the aperture and both globe islands exactly clear.
    ex = x - 138.75
    out = abs(y - 267.78) - lid_aperture(abs(ex))
    top = ramp(269, 265, y)
    liner = bell(out, 3.65, 1.91 + 0.89 * top) * ramp(1.21, 2.71, out)
    liner *= (0.37 + 0.55 * top) * ramp(-61, -29, ex) * ramp(62.5, 53, abs(ex))
    tail = bell(y, 263.5 - 0.41 * (ex - 62), 1.68) * ramp(58, 62, ex) * ramp(75, 63, ex)
    liner = np.maximum(liner, 0.65 * tail)
    cheek = bell(x, 153, 85) * bell(y, 379 - 0.21 * (x - 150), 52)
    cheek *= ramp(291, 328, y) * ramp(274, 235, x) * ramp(459, 411, y) * ramp(38, 103, x)
    pigment = 0.31 * cheek
    pigment += (1 - pigment) * _freckles(u - 512, y)
    marks = _marks(u, y - 1024 * MARK_DV)
    result = np.dstack([_reduce(mask, 512) for mask in (lips, liner, pigment, marks)])
    result[~mark_cells(512).any(0), 3] = 0
    return result


def _clear_edges(field):
    """Reapply the anatomical boundary at each mip before block coding."""
    u, y = _chart(len(field))
    x = abs(u - 512)
    texel = 1024 / len(field)
    radius, upper, lower = common_lips(x)
    margin = np.minimum.reduce((radius - x, y - upper, lower - y))
    # The source was already filtered from 4x samples. On coarser levels
    # keep the entire texel footprint inside the common lip silhouette.
    field[margin < (0.26 if len(field) == 512 else 0.5) * texel, 0] = 0
    aperture = lid_aperture(abs(x - 138.75))
    field[abs(y - 267.78) <= aperture + 0.67 * texel, 1] = 0


def pores():
    """Periodic pore pits with raised rims, shallow skin grain and cavity AO."""
    rng = np.random.default_rng(10589)
    n = SIZES["micro_pore"]
    y, x = np.mgrid[:n, :n]
    height = np.zeros((n, n))
    dust = np.zeros_like(height)
    accepted = []
    for cx, cy in rng.uniform(0, n, (1300, 2)):
        if accepted:
            dist = (np.array(accepted) - [cx, cy] + n / 2) % n - n / 2
            if np.min(np.sum(dist**2, axis=1)) < 2.97**2:
                continue
        accepted.append((cx, cy))
        # Periodic distance also keeps the slope continuous across the seam.
        dx = (x - cx + n / 2) % n - n / 2
        dy = (y - cy + n / 2) % n - n / 2
        r = np.hypot(dx + 0.19 * dy, dy * rng.uniform(0.7, 1.18)) / rng.uniform(0.63, 1.17)
        pit = bell(r, 0, 1.0) * rng.uniform(0.47, 1.0)
        height += 0.18 * bell(r, 1.45, 0.48) - pit
        dust += pit
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n))

    def grain(scale):
        filt = np.exp(-scale * ((fx - 0.32 * fy) ** 2 + 1.4 * fy**2))
        field = np.fft.ifft2(np.fft.fft2(rng.standard_normal(height.shape)) * filt).real
        return field / field.std()

    fine, medium = grain(5), grain(83)
    height += 0.095 * fine + 0.054 * medium
    slope = [0.5 * (np.roll(height, 1, i) - np.roll(height, -1, i)) for i in (1, 0)]
    normal = tools.unit(np.dstack((*slope, np.full_like(height, 0.91))))
    ao = 1 - 0.166 * dust.clip(0, 1)
    roughness = (0.42 + 0.12 * medium + 0.075 * fine + 0.28 * dust).clip(0.02, 0.99)
    tile = np.dstack((128 / 255 + 0.5 * normal[..., :2], ao, roughness))
    # Center a low-gradient repeat edge on whole UASTC blocks. All four
    # channels share this phase so cavity, slope and roughness stay aligned.
    return np.roll(tile, (-16, -80), axis=(0, 1))


def wrinkles():
    u, y = _chart(1024)
    x = abs(u - 512)
    fore = np.zeros_like(x)
    # The two lower creases sit at 108 and 119 mm above the head pivot.
    # Earlier rows on this chart roll over the hairline onto the cranium.
    for row, half, opacity, phase in [(126, 123, 0.61, 1.2), (146, 172, 0.89, 2.8), (165, 151, 0.81, 0)]:
        arc = row - 0.00023 * x**2 + 2.6 * np.sin(u * 0.038 + phase) + 0.63 * np.sin(u * 0.129)
        fore += opacity * bell(y, arc, 4.1) * ramp(half + 8, 0.52 * half, x)
    frown = np.zeros_like(x)
    crow = np.zeros_like(x)
    fold = np.zeros_like(x)
    for sign in (-1, 1):
        a = (u - 512) * sign
        glabella = 12 + 0.0032 * (218 - y) ** 2 + 1.7 * np.sin(y * 0.09 + sign)
        frown += 0.93 * bell(a, glabella, 4.93) * bell(y, 205 + 2 * sign, 30.2)
        dx = a - 202
        for j, (slope, length) in enumerate([(-0.48, 47), (0.035, 63), (0.53, 51)]):
            crease = 267 + (j - 1) * 6.4 + dx * slope + np.sin(dx * 0.12 + sign)
            crow += 0.88 * bell(y, crease, 4.1) * ramp(1, 18, dx) * ramp(length, 19, dx)
        dy = y - 409
        arc = 61 + 0.86 * dy - 0.00224 * dy**2 + sign * 1.4 * np.sin(0.057 * dy)
        fold += 0.93 * bell(a, arc, 5.9) * ramp(393, 424, y) * ramp(535, 463, y)
    return np.dstack([_reduce(mask, 128) for mask in (fore, frown, crow, fold)])


def decoded(path, size, level=0):
    return np.frombuffer(tools.ktx_extract_raw_level(path, level), np.uint8).reshape(size, size, 4)


def resident_decal(source):
    """Rebase the existing Zstd mip tail for upload without recompression.

    The 512-square LDR UASTC top level alone occupies 256 KiB on a GPU.
    A mip bias on a full texture does not free that storage. A loader can
    perform this operation before the KTX2 transcoder, or a delivery build
    can stage these bytes instead of uploading the complete authoring map.
    """
    info = verify_linear_uastc_tint_mask(source)
    tools.require(info["dimensions"] == [512, 512], "Expected the source decal")
    data = Path(source).read_bytes()
    dfd, _, kvd = struct.unpack_from("<3I", data, 48)
    limit, length = struct.unpack_from("<QQ", data, 80)
    tools.require(limit + length == len(data), "Unexpected KTX2 level order")
    # Remove one 24-byte level entry and its payload. The other
    # independently compressed mip levels stay in their original order.
    tail = bytearray(data[:80] + data[104:limit])
    levels = info["levels"] - 1
    struct.pack_into("<II", tail, 20, 256, 256)
    struct.pack_into("<I", tail, 40, levels)
    struct.pack_into("<I", tail, 48, dfd - 24)
    if kvd:
        struct.pack_into("<I", tail, 56, kvd - 24)
    for level in range(levels):
        index = 80 + level * 24
        (offset,) = struct.unpack_from("<Q", tail, index)
        struct.pack_into("<Q", tail, index, offset - 24)
    return bytes(tail)


def mark_cells(size):
    u, v = _chart(size)
    return np.stack(
        [
            (u >= x0 * 1024) & (u <= x1 * 1024) & (v >= y0 * 1024) & (v <= y1 * 1024)
            for x0, y0, x1, y1 in MARKS.values()
        ]
    )


def verify_maps(folder):
    report = {}
    for key, size in SIZES.items():
        path = folder / f"head_{key}.ktx2"
        info = verify_linear_uastc_tint_mask(path)
        tools.require(info["dimensions"] == [size, size], f"Incorrect dimensions for {key}")
        pixels = decoded(path, size)
        record = {
            "dimensions": info["dimensions"],
            "fileBytes": path.stat().st_size,
            "fullMipBytes": sum(16 * max(1, (size >> level) // 4) ** 2 for level in range(info["levels"])),
            "channelMax": pixels.max(axis=(0, 1)).tolist(),
            "residentBytes": sum(
                16 * max(1, (size >> level) // 4) ** 2
                for level in range(int(key == "cosmetic_decal"), info["levels"])
            ),
        }
        tools.require(min(record["channelMax"]) > 64, f"Missing {key} channel")
        if key == "cosmetic_decal":
            tools.ktx_validate(resident_decal(path), gltf_basisu=False)
            tools.require(path.stat().st_size < 100 * 1024, "Decal exceeds 100 KiB")
            cells = mark_cells(size)
            alpha = pixels[:, :, 3]
            record["marks"] = [int(np.count_nonzero(alpha[c] >= 48)) for c in cells]
            tools.require(min(record["marks"]) > 16 and not alpha[~cells.any(0)].any(), "Leaking marks")
            tools.require(not pixels[385:, :, :].any(), "Eye or oral chart contaminated")
            for level, data in enumerate((pixels, decoded(path, 256, 1))):
                u, y = _chart(len(data))
                inside = abs(y - 267.78) < lid_aperture(abs(abs(u - 512) - 138.75))
                tools.require(not data[inside, 1].any(), f"Liner inside eye at mip {level}")
                radius, top, bottom = common_lips(abs(u - 512))
                outside = (abs(u - 512) > radius) | (y < top) | (y > bottom)
                tools.require(not data[outside, 0].any(), f"Tint outside lips at mip {level}")
                regions = mark_cells(len(data))
                tools.require(not data[~regions.any(0), 3].any(), f"Mark leak at mip {level}")
                for mask in regions:
                    tools.require((data[mask, 3] >= 85).sum() > 16, f"Empty mark at mip {level}")
                tools.require(data[:, :, :3].max((0, 1)).min() > 120, f"Faded decal channel at mip {level}")
        if key == "micro_pore":
            means = pixels.mean(axis=(0, 1))[:2]
            tools.require(np.max(abs(means - 128)) < 1 and pixels[:, :, 2].min() >= 209, "Pore bias")
            tools.require(pixels.std((0, 1)).min() >= 3, "Missing pore variation")
            for axis in (0, 1):
                tile = pixels.astype(float)
                seam = abs(tile.take(-1, axis) - tile.take(0, axis)).mean(0)
                interior = abs(np.diff(tile, axis=axis)).mean((0, 1))
                tools.require((seam < 1.5 * interior).all(), "Pore repeat seam")
        if key == "wrinkle":
            u, v = _chart(size)
            x = abs(u - 512)
            zones = (
                (x < 185) & (v > 90) & (v < 178),
                (x < 50) & (v > 147) & (v < 267),
                (x > 189) & (x < 274) & (v > 222) & (v < 315),
                (x > 45) & (x < 154) & (v > 386) & (v < 540),
            )
            for channel, zone in enumerate(zones):
                ink = pixels[:, :, channel] > 40
                tools.require(ink.sum() >= 16 and zone[ink].all(), f"Incorrect wrinkle channel {channel}")
        report[key] = record
    tools.require(sum(r["residentBytes"] for r in report.values()) < 150 * 1024, "Mip budget exceeded")
    return report


def bake(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for key, make in zip(SIZES, (cosmetics, pores, wrinkles), strict=True):
        image = make()
        dest = folder / f"head_{key}.ktx2"
        # Average all four channels independently, without alpha association
        # or filter ringing across the chart or the disjoint mark cells.
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            paths = []
            while True:
                if key == "cosmetic_decal":
                    _clear_edges(image)
                path = Path(tmp) / f"mip{len(paths)}.png"
                Image.fromarray(u8(image * 255)).save(path)
                paths.append(path)
                n = len(image)
                if n == 1:
                    break
                image = image.reshape(n // 2, 2, n // 2, 2, 4).mean(axis=(1, 3))
                if key == "cosmetic_decal":
                    image[~mark_cells(n // 2).any(0), 3] = 0
            tools.run_toktx(dest, paths, genmipmap=False, mipmap=True, uastc_quality=4)
        tools.ktx_validate(dest, gltf_basisu=False)
    return verify_maps(folder)


def attach(entry, folder):
    """Keep a single address and digest per map across all base recipes."""
    refs = {name + "_ktx2" for name in SIZES}
    entry["files"] = [f for f in entry["files"] if f["role"] not in refs]
    for key in SIZES:
        path = folder / f"head_{key}.ktx2"
        entry["files"].append(
            {
                "role": key + "_ktx2",
                "tier": "shared",
                "path": (SHARED / path.name).as_posix(),
                "sizeBytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    entry["metadata"]["skinDetails"] = {
        "firstResidentMip": {"cosmetic_decal_ktx2": 1, "micro_pore_ktx2": 0, "wrinkle_ktx2": 0},
        "markUVOffset": [0, MARK_DV],
        "markBoxes": {k: list(v) for k, v in MARKS.items()},
        "wrinkleChannels": ["forehead", "glabella", "crowsFeet", "nasolabial"],
    }


def install(folder):
    from avatar_rig_kit.asset_library import assert_public_catalog
    from library import copy_checked

    verify_maps(folder)
    target = LIBRARY / "catalog.json"
    snapshot = target.read_bytes()
    catalog = json.loads(snapshot)
    for key in (SHARED_ASSET_ID, *BASES):
        entry = catalog["assets"][key]
        attach(entry, folder)
    if catalog != json.loads(snapshot):
        catalog["updatedAt"] = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    assert_public_catalog(catalog)
    for key in SIZES:
        filename = f"head_{key}.ktx2"
        copy_checked(folder / filename, LIBRARY / SHARED / filename)
    for key in (SHARED_ASSET_ID, *BASES):
        manifest = folder / key / "manifest.json"
        manifest.parent.mkdir(exist_ok=True)
        tools.write_json(manifest, catalog["assets"][key])
        copy_checked(manifest, LIBRARY / "bases" / key / "manifest.json")
    if target.read_bytes() != snapshot:
        raise RuntimeError("Catalog changed during face map installation")
    tools.write_json(folder / "catalog.json", catalog)
    copy_checked(folder / "catalog.json", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--resident", type=Path, help="Also stage a 256px upload-ready decal at this path")
    args = parser.parse_args()
    print(json.dumps(bake(args.work), indent=2))
    if args.resident:
        args.resident.parent.mkdir(parents=True, exist_ok=True)
        args.resident.write_bytes(resident_decal(args.work / "head_cosmetic_decal.ktx2"))
    if args.install:
        install(args.work)
