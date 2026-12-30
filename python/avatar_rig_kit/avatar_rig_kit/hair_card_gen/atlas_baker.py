"""Orthographic Cycles strands and straight-alpha, lane-local atlas filtering.

Only bake_strand_atlas needs Blender. All images use a top-left origin, with
the strand growing down +V. The color map alone uses sRGB storage.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .._portrait import area_resize, linear_to_srgb, rgb8, smooth, srgb_to_linear, unit

__all__ = ["ATLAS_LANES", "HAIR_CUTOFF", "bake_strand_atlas", "coverage_preserving_mipmaps", "strand_maps"]

# Dense roots, two lock densities, broken tips, wisps and flyaways.
_COUNTS = (912, 738, 538, 361, 98, 24)
ATLAS_LANES = len(_COUNTS)
HAIR_CUTOFF = 0.25


def _lanes(width: int, lanes: int) -> Iterator[slice]:
    # Assign by texel center even when the atlas width is not divisible by six.
    edges = np.ceil(np.linspace(0, width, lanes + 1) - 0.5).astype(int)
    for left, right in pairwise(edges):
        yield slice(left, right)


def _resize_lanes(image, height, width, count):
    return np.concatenate(
        [
            area_resize(image[:, src], height, dst.stop - dst.start)
            for src, dst in zip(_lanes(image.shape[1], count), _lanes(width, count), strict=True)
        ],
        axis=1,
    )


def _preserve(alpha: np.ndarray, base: np.ndarray, cutoff: float) -> None:
    """Keep the nearest representable base coverage, with one hit for a live lane."""
    hits = np.count_nonzero(base >= cutoff)
    if hits == 0:
        return
    target = max(1, round(hits * alpha.size / base.size))
    target = min(target, np.count_nonzero(alpha))
    if not target:
        return

    # A scalar alpha multiplier cannot split ties (e.g. regularly spaced hairs).
    # Keep the strongest footprints, spreading ties evenly in scan order. Leave
    # some space around the test threshold for final 8-bit block compression.
    keep = alpha >= cutoff
    if np.count_nonzero(keep) != target:
        pivot = np.partition(alpha, -target, axis=None)[-target]
        keep = alpha > pivot
        tied = np.flatnonzero(alpha == pivot)
        needed = target - np.count_nonzero(keep)
        keep.flat[tied[(2 * np.arange(needed) + 1) * len(tied) // (2 * needed)]] = True
    elif np.array_equal(keep, np.rint(alpha * 255) >= cutoff * 255):
        return
    # A 1/8 guard on either side keeps isolated flyaway samples above
    # the cutoff after ETC1S coding. Stronger samples are unchanged.
    upper = np.maximum(alpha, min(1, cutoff + 0.125))
    lower = np.minimum(alpha, max(0, cutoff - 0.125))
    alpha[:] = np.where(keep, upper, lower)


def coverage_preserving_mipmaps(
    rgba: ArrayLike,
    *,
    lanes: int = 1,
    cutoff: float = HAIR_CUTOFF,
    levels: int | None = 6,
    etc1s: bool = False,
    coarse_guard: bool = False,
) -> tuple[np.ndarray, ...]:
    """Return the base plus up to levels reductions, or the whole chain for None.

    Input is linear, unassociated RGBA, either uint8 or float with alpha in
    [0, 1]. Results retain its dtype. Each lane preserves its base fraction
    passing alpha >= cutoff. Once a mip is narrower than the number of lanes,
    only aggregate coverage can be represented. Never feed corrected alpha
    back into the box filter or use it to weight the other three channels.
    For ETC1S, or on request for UASTC, harden passing and failing samples
    on the coarsest levels before encoding the alpha slice in 4x4 blocks.
    """
    source = np.asarray(rgba)
    if source.ndim != 3 or source.shape[-1] != 4 or min(source.shape[:2]) < 1:
        raise ValueError("Expected a nonempty H x W x 4 RGBA image")
    if source.dtype != np.uint8 and source.dtype.kind != "f":
        raise ValueError("Expected uint8 or floating point RGBA")
    if not np.isfinite(source).all() or (
        source.dtype.kind == "f" and (source[..., 3].min() < 0 or source[..., 3].max() > 1)
    ):
        raise ValueError("Expected finite colors and normalized alpha")
    height, width = source.shape[:2]
    if not isinstance(lanes, (int, np.integer)) or not 1 <= lanes <= width:
        raise ValueError("Expected a positive lane count no greater than the width")
    if levels is not None and (not isinstance(levels, (int, np.integer)) or levels < 0):
        raise ValueError("Expected nonnegative levels or None")
    if not 0 < cutoff <= 1:
        raise ValueError("Alpha cutoff must be in (0, 1]")

    mips = [source.copy()]
    byte = source.dtype == np.uint8
    raw = source.astype(np.float32) / 255 if byte else source
    base = raw[..., 3]
    while max(height, width) > 1 and (levels is None or len(mips) <= levels):
        height, width = max(1, height // 2), max(1, width // 2)
        count = lanes if width >= lanes else 1
        raw = _resize_lanes(raw, height, width, count)
        corrected = raw.copy()
        for src, dst in zip(_lanes(base.shape[1], count), _lanes(width, count), strict=True):
            _preserve(corrected[:, dst, 3], base[:, src], cutoff)
        if (etc1s or coarse_guard) and height <= 32:
            # At mip 5 each lane spans just two or three complete blocks.
            # With few endpoints, the general 1/8 guard can lose or gain
            # half a block. Preserve the same hits, leaving zeroes intact.
            guard = 0.91 * min(cutoff, 1 - cutoff)
            alpha = corrected[..., 3]
            alpha[:] = np.where(
                alpha >= cutoff, np.maximum(alpha, cutoff + guard), np.minimum(alpha, cutoff - guard)
            )
        mips.append(rgb8(corrected * 255) if byte else corrected.astype(source.dtype, copy=False))
    return tuple(mips)


def _cluster_curves(palette, seed):
    rng = np.random.default_rng(seed)
    lane = np.repeat(np.arange(ATLAS_LANES), _COUNTS)[:, None]
    t = np.linspace(0, 1, 57)

    def random(lo, hi):
        return rng.uniform(lo, hi, lane.shape)

    # Neighboring fibers share a bend and fan out along the lock. Leave
    # a small transparent gutter on both sides, including the densest lane.
    # Stagger both ends inside the UV island. A row of identically
    # clipped roots can still make a straight edge on a cambered card.
    start = random(0.002, 0.035 + 0.048 * smooth(0, 2, lane))
    end = random(0.886 - 0.033 * lane, 0.999)
    v = start + (end - start) * t
    # Separate, finer fibers at both edges soften the transition between
    # overlapping ribbons without compositing any artificial opacity.
    s = random(-1, 1)
    root = 0.445 * s * (0.77 + 0.23 * s**4)
    lock = np.rint(17 * root)
    phase = lane * 2.1 + lock * 0.72 + 0.13 * np.sin(5 * lock)
    # Distinct breaking waves within a strip. The envelope shrinks smoothly
    # near the gutters so the waves cannot bleed into the adjacent lane.
    wave = (0.044 + 0.012 * lane) * np.sin(9.4 * v + phase)
    wave += 0.023 * np.sin(16.5 * v + 0.53 * phase + root * 3.2)
    jitter = random(0.008, 0.039) * np.sin(12 * v + random(0, 6.28))
    jitter += random(0.003, 0.012) * np.sin(31 * v + random(0, 6.28))
    envelope = 1 - 0.90 * (root / 0.445) ** 4
    u = 0.5 + root * (1 - 0.14 * t**3) + (wave + jitter) * envelope
    u = (lane + u) / ATLAS_LANES
    z = random(0.19, 0.81) + 0.13 * np.sin(7.8 * v + phase) + 0.05 * np.sin(11 * v + root * 37)
    radius = random(0.38, 0.77) * smooth(0, 0.038, t) * smooth(1, random(0.59, 0.83), t)
    radius *= 1 - 0.54 * smooth(0.2, 0.44, abs(root))
    # Shared lowlights inside a clump and independent high-frequency fibers.
    # The three swatches lie along the strand. Variation is continuous over
    # the root transition, so the first visible centimeters keep their depth.
    lift = random(-0.72, 0.72) + 0.48 * np.sin(phase * 1.57) + 0.43 * np.sin(root * 105 + lane)
    lift += 0.33 * np.cos(root * 260 - lane * 1.3)
    # Grow the first highlights a few cm from the part. The exposed locks
    # have a shorter ash transition than the shadowed interior of the hair.
    roots = smooth(0.034, random(0.17, 0.295) + 0.085 * (lane < 2), v)
    pigment = 1.65 * roots + 0.51 * smooth(0.48, 0.99, v) + np.where(lane < 2, -0.61, -0.255)
    # Honey highlights follow the face-framing curve around the cheek
    # before breaking up again over the shoulder.
    pigment += 0.255 * smooth(0.17, 0.37, v) * smooth(0.74, 0.49, v)
    pigment -= 0.15 * smooth(0.21, 0.05, v)
    pigment += lift * (0.75 + 0.25 * smooth(0, 0.08, v))
    dye = np.stack([np.interp(pigment, [-1, 0, 1, 2, 3], [c[0] * 0.53, *c, 252]) for c in palette.T], -1)
    color = srgb_to_linear(dye * [1.013, 1.0, 0.984])
    guides = np.stack((u, v, radius), axis=-1)
    points = np.stack((2 * u - 1, 1 - 2 * v, z * 0.05), axis=-1)
    flow = unit(np.gradient(guides[..., :2], axis=1))
    return guides, points, color, np.dstack((0.5 + 0.5 * flow, z))


def _passes(material):
    """Rebind emission for matched visibility in the three orthographic passes."""
    tree = material.node_tree
    tree.nodes.clear()
    node, link = tree.nodes.new, tree.links.new
    emission = node("ShaderNodeEmission")
    link(emission.outputs[0], node("ShaderNodeOutputMaterial").inputs["Surface"])

    def attribute(name):
        attr = node("ShaderNodeAttribute")
        attr.attribute_name = name
        return attr.outputs["Vector"]

    def split(output):
        xyz = node("ShaderNodeSeparateXYZ")
        link(output, xyz.inputs[0])
        return xyz.outputs

    def combine(*channels):
        rgb = node("ShaderNodeCombineXYZ")
        for source, target in zip(channels, rgb.inputs, strict=True):
            link(source, target)
        return rgb.outputs[0]

    u, v, relief = split(attribute("flow_relief"))
    normal = split(node("ShaderNodeNewGeometry").outputs["Normal"])
    ao = node("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.015
    strand_id = node("ShaderNodeHairInfo").outputs["Random"]
    for name, color in (
        ("albedo", attribute("dye")),
        ("flow", combine(u, v, normal["Z"])),
        ("depth", combine(relief, ao.outputs["AO"], strand_id)),
    ):
        link(color, emission.inputs["Color"])
        yield name


def bake_strand_atlas(
    directory: Path | str, palette: ArrayLike, *, size: int = 2048, samples: int = 8, seed: int = 31603
) -> None:
    """Render native Hair Curves with Cycles CPU in a temporary Blender 5.3 scene.

    palette is a 3 x 3 array of dark, middle and light sRGB swatches (0..255).
    Write three RGBA PNG passes and the normalized guides for offline inspection.
    """
    palette = np.asarray(palette, dtype=float)
    if palette.shape != (3, 3) or not np.all((palette >= 0) & (palette <= 255)):
        raise ValueError("Expected three 0..255 RGB swatches")
    if size < 64 or size % 8 or samples < 1:
        raise ValueError("Expected a size divisible by 8 (at least 64) and a positive sample count")

    import bpy

    from .curves_groom import new_hair_curves

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    guides, xyz, dye, flow = _cluster_curves(palette, seed)
    scene = bpy.data.scenes.new("Strand atlas")
    camera = bpy.data.objects.new("Atlas camera", bpy.data.cameras.new("Atlas camera"))
    strands = new_hair_curves(scene, xyz, guides[..., 2] / 1024)
    material = bpy.data.materials.new("Strand passes")
    try:
        scene.collection.objects.link(camera)
        scene.camera = camera
        camera.location.z = 3
        camera.data.type = "ORTHO"
        camera.data.ortho_scale = 2
        render = scene.render
        render.engine = "CYCLES"
        render.resolution_x = render.resolution_y = size
        render.resolution_percentage = 100
        render.image_settings.file_format = "PNG"
        render.image_settings.color_mode = "RGBA"
        render.film_transparent = True
        render.hair_type = "CYLINDER"
        render.dither_intensity = 0
        scene.cycles.device = "CPU"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
        scene.cycles.seed = seed
        scene.cycles.max_bounces = 0
        strands.data.materials.append(material)
        for name, values in (("dye", dye), ("flow_relief", flow)):
            attr = strands.data.attributes.new(name, "FLOAT_VECTOR", "POINT")
            attr.data.foreach_set("vector", np.ascontiguousarray(values, dtype=np.float32).ravel())
        for name in _passes(material):
            scene.view_settings.view_transform = "Standard" if name == "albedo" else "Raw"
            render.filepath = str(directory / f"cycles_{name}.png")
            bpy.ops.render.render(scene=scene.name, write_still=True)
        np.savez(directory / "guides.npz", curves=guides.astype(np.float32))
    finally:
        bpy.data.batch_remove((scene, camera, camera.data, strands, strands.data, material))


def _pad_gutters(lane):
    # Extend color into empty texels without ever changing their coverage.
    # Copy along U from the nearest hit, then extend the nearest nonempty row.
    valid = lane[..., 3] > 0
    rows = valid.any(axis=1)
    if not rows.any():
        raise ValueError("Empty strand lane in Cycles pass")

    def nearest(mask):
        x = np.arange(mask.shape[-1])
        left = np.maximum.accumulate(np.where(mask, x, -len(x)), axis=-1)
        right = np.minimum.accumulate(np.where(mask, x, 2 * len(x))[..., ::-1], axis=-1)[..., ::-1]
        return np.where(x - left <= right - x, left, right)

    y = nearest(rows)
    x = nearest(valid[y])
    lane[..., :3] = lane[y[:, None], x, :3]


def strand_maps(directory: Path) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield (name, master, runtime) uint8 textures from the three matched passes.

    Albedo is straight sRGB + linear alpha. Flow stores signed +V UV direction
    remapped to [0, 1] and normal Z. Depth stores relief, ambient visibility
    and a stable per-strand ID. Both data maps are linear RGB.
    """
    from PIL import Image

    coverage = None
    for name in ("albedo", "flow", "depth"):
        with Image.open(Path(directory) / f"cycles_{name}.png") as image:
            master = np.array(image)
        if master.ndim != 3 or master.shape[2] != 4 or master.shape[0] != master.shape[1]:
            raise ValueError("Expected square RGBA Cycles passes")
        h, w = master.shape[:2]
        if coverage is None:
            coverage = master[..., 3].copy()
        elif not np.array_equal(coverage, master[..., 3]):
            raise ValueError("Mismatched coverage across Cycles passes")
        for lane in _lanes(w, ATLAS_LANES):
            _pad_gutters(master[:, lane])
        if name == "albedo":
            runtime = np.empty((h // 4, w, 4), dtype=np.uint8)
            for lane in _lanes(w, ATLAS_LANES):
                linear = srgb_to_linear(master[:, lane, :3])
                reduced = area_resize(linear, h // 4, linear.shape[1])
                runtime[:, lane, :3] = rgb8(linear_to_srgb(reduced))
                alpha = coverage[:, lane].astype(np.float32) / 255
                reduced = area_resize(alpha, h // 4, alpha.shape[1])
                _preserve(reduced, alpha, HAIR_CUTOFF)
                runtime[:, lane, 3] = rgb8(reduced * 255)
            yield name, master, runtime
        else:
            reduced = _resize_lanes(master[..., :3], h // 8, w // 2, ATLAS_LANES)
            yield name, master[..., :3], rgb8(reduced)


# All six styles and both LODs use the same three resources. Widths give
# every lane an integral number of 4x4 blocks through the first six levels.
GROOM_MAPS = {"hair_albedo": (1152, 384), "hair_flow": (768, 256), "hair_depth": (768, 256)}
GROOM_PALETTE = ((105,) * 3, (180,) * 3, (225,) * 3)


def encode_groom_atlas(source: Path, directory: Path):
    """Filter matched Cycles passes into one shared, complete LDR KTX2 chain."""
    from tempfile import TemporaryDirectory

    from PIL import Image

    from .._tooling import ktx_validate, run_toktx

    directory.mkdir(parents=True, exist_ok=True)
    for key, master, _ in strand_maps(source):
        name = "hair_" + key
        width, height = GROOM_MAPS[name]
        color = key == "albedo"
        if color:
            # Unassociated neutral dye allows tinting without a baked hue.
            luma = srgb_to_linear(master[..., :3]).mean(-1)
            a = master[..., 3].astype(np.float32) / 255
            linear = _resize_lanes(np.dstack((luma, a)), height, width, ATLAS_LANES)
            for lane, original in zip(
                _lanes(width, ATLAS_LANES), _lanes(a.shape[1], ATLAS_LANES), strict=True
            ):
                _preserve(linear[:, lane, 1], a[:, original], HAIR_CUTOFF)
            chain = coverage_preserving_mipmaps(
                linear[..., [0, 0, 0, 1]], lanes=ATLAS_LANES, levels=None, coarse_guard=True
            )
        else:
            # Flow is a signed direction. Normalise after downsampling to
            # avoid contracting the tangent in areas with crossing strands.
            value = _resize_lanes(master.astype(np.float32) / 255, height, width, ATLAS_LANES)
            chain = []
            while True:
                current = value.copy()
                if key == "flow":
                    current[..., :2] = 0.5 + 0.5 * unit(current[..., :2] * 2 - 1)
                chain.append(current)
                if width == height == 1:
                    break
                width, height = max(1, width // 2), max(1, height // 2)
                value = _resize_lanes(value, height, width, ATLAS_LANES if width >= ATLAS_LANES else 1)

        dest = directory / (name + ".ktx2")
        with TemporaryDirectory(dir=directory) as folder:
            images = []
            for level, values in enumerate(chain):
                path = Path(folder) / f"{name}-{level}.png"
                pixels = rgb8(values * 255)
                if color:
                    pixels[:, :, :3] = rgb8(linear_to_srgb(values[..., :3]))
                Image.fromarray(pixels).save(path)
                images.append(path)
            run_toktx(
                dest,
                images,
                oetf="srgb" if color else "linear",
                primaries="bt709" if color else "none",
                genmipmap=False,
                mipmap=True,
                uastc_quality=3,
            )
        ktx_validate(dest)
