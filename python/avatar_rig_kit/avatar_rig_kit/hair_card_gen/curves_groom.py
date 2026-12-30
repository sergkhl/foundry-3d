"""Native Blender Hair Curves, clustered card strips and compact GPU strand records.

All public geometry uses meters in glTF (+Y up, +Z forward) except the low-level
Cycles helper new_hair_curves, whose inputs are already in Blender space.
Only native object operations require bpy. See NOTICE for card math provenance.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .._wearable_geometry import vertices as _vertices
from ..cage_baker import bake_cage
from ._geometry import (
    CardGuide,
    HairGuide,
    HairMesh,
    Scalp,
    bishop_frames,
    build_hair_cards,
    curve_points,
    resample_guide,
    smooth,
    unit,
)

__all__ = [
    "HAIR_NODE_ASSETS",
    "EncodedStrands",
    "Lock",
    "MicroStrand",
    "build_groom_cards",
    "clear_micro_strands",
    "create_hair_curves",
    "encode_micro_strands",
    "hierarchical_clumps",
    "new_hair_curves",
    "read_hair_curves",
]

# CC0 essentials shipped with Blender 5.3.1. Resolve against the running installation.
HAIR_NODE_ASSETS = Path("datafiles/assets/nodes/procedural_hair_node_assets.blend")


def new_hair_curves(scene, points: Sequence[ArrayLike], radii: ArrayLike, *, name: str = "Strands"):
    """Link native poly curves to a scene from Blender XYZ and one radius per point.

    Each item in points holds a root-to-tip array of shape (N, 3). Flattened
    radii follow the same concatenation order, including zero-radius tips.
    """
    import bpy

    sizes = [len(p) for p in points]
    if not sizes or min(sizes) < 2:
        raise ValueError("Each hair curve requires at least two points")
    xyz = np.ascontiguousarray(np.concatenate(points), dtype=np.float32)
    r = np.ascontiguousarray(radii, dtype=np.float32).ravel()
    if xyz.shape != (sum(sizes), 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected finite XYZ points for native Hair Curves")
    if len(r) != len(xyz) or not np.isfinite(r).all() or np.any(r < 0):
        raise ValueError("Expected a finite nonnegative radius per point")
    data = bpy.data.hair_curves.new(name)
    data.add_curves(sizes)
    data.set_types(type="POLY")
    data.points.foreach_set("position", xyz.ravel())
    data.points.foreach_set("radius", r)
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    return obj


def _check_guide(guide):
    if not guide.region or not isinstance(guide.region, str):
        raise ValueError("Each guide requires a named region")
    if not np.isfinite(guide.width) or guide.width <= 0:
        raise ValueError("Each guide needs a positive width")
    if not isinstance(guide.layers, (int, np.integer)) or not 1 <= guide.layers <= 6:
        raise ValueError("Expected one to six integral layers per guide")
    return curve_points(guide.anchors)


def _load_groups(names, path):
    import bpy

    if not names:
        return ()
    path = Path(bpy.utils.resource_path("LOCAL")) / path
    with bpy.data.libraries.load(str(path), assets_only=True, reuse_local_id=True) as (src, dst):
        missing = set(names) - set(src.node_groups)
        if missing:
            raise ValueError(f"Unknown Hair Curves assets: {sorted(missing)}")
        dst.node_groups = list(names)
    for group in dst.node_groups:
        geometry = {
            s.in_out
            for s in group.interface.items_tree
            if s.item_type == "SOCKET" and s.socket_type == "NodeSocketGeometry"
        }
        if geometry != {"INPUT", "OUTPUT"}:
            raise ValueError(f"{group.name} cannot modify Hair Curves")
    return dst.node_groups


def create_hair_curves(
    name: str,
    guides: Iterable[HairGuide],
    *,
    surface=None,
    node_groups: Sequence[str] = (),
    asset_path: Path = HAIR_NODE_ASSETS,
    root_radius: float = 0.00004,
    tip_radius: float = 0.000003,
):
    """Author native Hair Curves and append CC0 modifiers in the supplied order.

    Card width and tier count are per-curve attributes. Individual fiber radii
    are independent of lock width. Pass a mesh object for a sculptable surface.
    Node groups such as "Set Hair Curve Profile" come from Blender essentials,
    or supply an absolute path to a local library with the same socket schema.
    """
    import bpy

    if not np.isfinite(root_radius) or root_radius <= 0 or not 0 <= tip_radius <= root_radius:
        raise ValueError("Expected a positive root radius and a tip radius between zero and the root")
    if surface is not None and surface.type != "MESH":
        raise ValueError("The hair surface must be a mesh")
    if "Attach Hair Curves to Surface" in node_groups and surface is None:
        raise ValueError("Attach Hair Curves to Surface requires a mesh")
    guides = list(guides)
    points = [_check_guide(g)[:, [0, 2, 1]] * [1, -1, 1] for g in guides]
    if not points:
        raise ValueError("Expected at least one hair guide")
    groups = _load_groups(node_groups, asset_path)
    # When the CC0 profile is enabled let it taper along arc length exactly once.
    end = root_radius if "Set Hair Curve Profile" in node_groups else tip_radius
    radii = np.concatenate([np.linspace(root_radius, end, len(p)) for p in points])
    obj = new_hair_curves(bpy.context.scene, points, radii, name=name)
    regions = list(dict.fromkeys(g.region for g in guides))
    obj["groom_regions"] = regions
    for key, kind, values in (
        ("card_width", "FLOAT", [g.width for g in guides]),
        ("card_layers", "INT", [g.layers for g in guides]),
        ("card_region", "INT", [regions.index(g.region) for g in guides]),
    ):
        attr = obj.data.attributes.new(key, kind, "CURVE")
        attr.data.foreach_set("value", np.asarray(values, dtype=np.int32 if kind == "INT" else np.float32))
    if surface is not None:
        obj.data.surface = surface
        uv = surface.data.uv_layers.active
        if uv is not None:
            obj.data.surface_uv_map = uv.name
    for label, group in zip(node_groups, groups, strict=True):
        modifier = obj.modifiers.new(label, "NODES")
        modifier.node_group = group
        inputs = {
            s.name: getattr(modifier.properties.inputs, s.identifier)
            for s in group.interface.items_tree
            if s.item_type == "SOCKET" and s.in_out == "INPUT"
        }
        if label == "Set Hair Curve Profile":
            inputs["Replace Radius"].value = False
            inputs["Factor Min"].value = tip_radius / root_radius
        if surface is not None and "Surface Object" in inputs:
            inputs["Surface Object"].value = surface
            if obj.data.surface_uv_map and "Surface UV Map" in inputs:
                inputs["Surface UV Map"].type = "ATTRIBUTE"
                inputs["Surface UV Map"].attribute_name = obj.data.surface_uv_map
    return obj


def read_hair_curves(obj, *, evaluated: bool = True) -> list[HairGuide]:
    """Read world-space guides, including object transforms and optional modifiers.

    Untagged native curves use root diameters and a single base layer. Use
    cluster_size in build_groom_cards to group many such fibers into locks.
    """
    import bpy

    if evaluated:
        obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    if obj.type != "CURVES" or not len(obj.data.curves):
        raise ValueError("Expected a nonempty native Hair Curves object")
    data = obj.data
    offsets = np.empty(len(data.curves) + 1, dtype=np.int32)
    data.curve_offset_data.foreach_get("value", offsets)
    xyz = np.empty((len(data.points), 3), dtype=np.float32)
    data.points.foreach_get("position", xyz.ravel())
    matrix = np.asarray(obj.matrix_world)
    xyz = (xyz @ matrix[:3, :3].T + matrix[:3, 3])[:, [0, 2, 1]] * [1, 1, -1]
    regions = obj.get("groom_regions", ["base"])
    widths = data.attributes.get("card_width")
    levels = data.attributes.get("card_layers")
    names = data.attributes.get("card_region")
    guides = []
    for i, (a, b) in enumerate(pairwise(offsets)):
        region = names.data[i].value if names else 0
        if not 0 <= region < len(regions):
            raise ValueError("Unknown groom region index")
        width = widths.data[i].value if widths else 2 * data.points[int(a)].radius
        layers = levels.data[i].value if levels else 1
        guides.append(HairGuide(xyz[a:b], width, layers, regions[region]))
    return guides


def _clusters(guides, limit):
    """Split by the widest trajectory coordinate, keeping divergent tips apart."""
    if limit == 1 or len(guides) == 1:
        yield from guides
        return
    paths = np.stack([resample_guide(g.anchors, 24) for g in guides])

    def partition(indices):
        if len(indices) == 1:
            yield guides[indices[0]]
            return
        curves = paths[indices]
        features = curves[:, ::3].reshape(len(indices), -1)
        extent = np.ptp(features, axis=0)
        # A large cluster limit must not collapse opposite sides of a parting.
        if len(indices) > limit or extent.max() > 0.018:
            order = np.argsort(features[:, extent.argmax()], kind="stable")
            for half in np.array_split(indices[order], 2):
                yield from partition(half)
            return
        center = curves.mean(axis=0)
        spread = np.linalg.norm(curves - center, axis=2).max(axis=1)
        width = np.max(2 * spread + [guides[i].width for i in indices])
        yield HairGuide(center, width, max(guides[i].layers for i in indices), guides[indices[0]].region)

    yield from partition(np.arange(len(guides)))


def _tiers(guide, scalp, rng, columns, mobile):
    # Preserve the authored drape. Only offsets of secondary strips use the
    # transported frame. Reprojecting the free lengths would flatten waves.
    # Lift buried control points before framing so the strip can turn along
    # the surface. A large correction after framing can fold a root over.
    surface, normal = scalp.project(guide.anchors)
    inside = np.sum((guide.anchors - surface) * normal, axis=1) < 0
    anchors = np.where(inside[:, None], surface, guide.anchors)
    length = np.linalg.norm(np.diff(anchors, axis=0), axis=1).sum()
    long = np.ptp(anchors[:, 1]) > 0.18
    # Short single ribbons need finer root control than dense, layered
    # clusters, which already have overlapping centerlines on the crown.
    spacing = 0.016 if guide.layers > 1 else 0.009
    max_rows = 55 if guide.region == "locks" else 34
    if long:
        # Concentrate rows in the face-framing arcs. The overlapping back
        # layers turn more slowly and can use a longer chord at equal error.
        back = anchors[-1, 2] < scalp.center[2] - 0.075
        spacing = {"locks": 0.01145 if back else 0.00985, "fly": 0.020}.get(
            guide.region, 0.0202 if back else 0.0175
        )
        if guide.region == "locks" and not back:
            max_rows = 58
    segments = 2 * int(np.clip(np.ceil(length / spacing), 5, max_rows))
    center = resample_guide(anchors, segments * 3 if long else segments)
    if long:
        # Spend rows on the crown roll and the tight S turns, where equal
        # chord spacing leaves corners even at a high total segment count.
        # Fair the guide tangents before decimation. Keep the bulb and free
        # endpoint fixed and do not lower the crest at the root.
        # Blur at a fixed physical length for all lanes. Smooth interior
        # waves more strongly than the short lift either side of the part.
        step = length / (len(center) - 1)
        radius = int(np.ceil(0.026 / step))
        coords = np.arange(-radius, radius + 1) * step
        kernel = np.exp(-0.5 * (coords / 0.0115) ** 2)
        weights = kernel / kernel.sum()
        padded = np.pad(center, ((radius, radius), (0, 0)), mode="reflect", reflect_type="odd")
        fair = np.column_stack([np.convolve(c, weights, mode="valid") for c in padded.T])
        distance = step * np.arange(len(center))
        center += (fair - center) * (0.31 + 0.69 * smooth(0.018, 0.092, distance))[:, None]
        for _ in range(2):
            center[1:-1] = (center[:-2] + 2 * center[1:-1] + center[2:]) * 0.25
        d = unit(np.diff(center, axis=0))
        bend = np.linalg.norm(np.diff(d, axis=0), axis=1)
        cost = np.sqrt(1 + 49 * np.maximum(np.r_[bend[0], bend], np.r_[bend, bend[-1]]))
        arc = np.r_[0, np.cumsum(cost)]
        samples = np.linspace(0, arc[-1], segments + 1)
        center = np.column_stack([np.interp(samples, arc, column) for column in center.T])
    if guide.layers > 1:
        _, proxy = scalp.project(center)
        bank, lift_axis = bishop_frames(np.gradient(center, axis=0), proxy)
        segment = np.diff(center, axis=0)
        turn = np.linalg.norm(np.diff(unit(segment), axis=0), axis=1)
        radius = np.linalg.norm(segment, axis=1) / np.maximum(np.pad(turn, (0, 1)), 1.0e-7)
        limit = 0.44 * np.minimum(np.r_[radius[0], radius], np.r_[radius, radius[-1]])
    t = np.linspace(0, 1, segments + 1)
    sample = slice(None, None, 2 if mobile else 1)
    for layer in range(guide.layers):
        # Six physical lanes: paired dense and mid locks, wisps, single flyaways.
        tier = {"locks": 1, "temple": 2}.get(guide.region, 0)
        tier = min(2, tier + (layer > 0) + (layer >= 3))
        lane = 2 * tier + int(rng.integers(2)) if tier < 2 else 4
        if guide.region == "fly":
            # Broader draped wisps carry a few stray fibers, while a
            # fine flyaway uses the isolated strand lane.
            lane = 4 if guide.width >= 0.010 else 5
        width = guide.width * (1, 0.58, 0.54, 0.31, 0.28, 0.21)[layer]
        phase = rng.uniform(-np.pi, np.pi)
        roll = rng.uniform(-0.24, 0.24) * t + 0.1 * np.sin(5 * t + phase)
        p = center
        if layer:
            spread = (-1) ** layer * (0.25 + 0.045 * layer) + 0.055 * np.sin(7 * t + phase)
            lift = min(layer * 0.00065, guide.width * 0.25)
            # A secondary tier at the inside of a sharp turn can fold
            # over before its strip is even built. Limit its centerline
            # offset as well as the eventual ribbon width.
            offset = bank * (guide.width * spread).clip(-limit, limit)[:, None] + lift_axis * lift
            # Ease the offsets through tight turns without smoothing away
            # the original wave. Re-space the resulting rows by arc length.
            for _ in range(3):
                offset[1:-1] = (offset[:-2] + 2 * offset[1:-1] + offset[2:]) * 0.25
            p = center + offset * (0.15 + 0.85 * smooth(0, 0.27, t))[:, None]
            p = resample_guide(p, segments)
        curve = p[sample]
        twist = roll[sample]
        if long:
            # Below the cranium the scalp normal can point nearly straight
            # down. Transport the frame, then roll toward the front or rear
            # of the drape so each strip follows its wave in depth.
            x, y, z = curve.T - scalp.center[:, None]
            tangent = unit(np.gradient(curve, axis=0))
            _, radial = scalp.project(curve)
            side, up = bishop_frames(tangent, radial)
            direction = unit(np.column_stack((0.54 * x, np.zeros_like(z), z)))
            angle = np.unwrap(np.arctan2((direction * side).sum(1), (direction * up).sum(1)))
            angle -= np.rint(angle[np.argmin(abs(y))] / (2 * np.pi)) * (2 * np.pi)
            turn = smooth(0.055, -0.104, y)
            # Carry the bank smoothly through the jaw. A quick change in
            # depth at the shoulder can otherwise flip a wide strip edge-on.
            turn_angle = angle + 0.25 * np.sin(14 * t[sample] + phase)
            for _ in range(3):
                turn_angle[1:-1] = 0.25 * (turn_angle[:-2] + 2 * turn_angle[1:-1] + turn_angle[2:])
            twist = twist + turn * turn_angle
        yield CardGuide(curve, width, round(lane * (columns - 1) / 5), twist, guide.region, layer)


def _dress(mesh, cards, scalp, clearance):
    # Lift only contacting rows. Use a shared radial increment for all three
    # columns to retain the V. The scalp sampler stays on exactly the same rays.
    surface, outward = scalp.project(mesh.positions)
    radial = unit(mesh.positions - scalp.center)
    cosine = np.sum(radial * outward, axis=1)
    if np.any(cosine <= 1e-6):
        raise ValueError("Expected outward normals on the fitted scalp")
    gap = np.sum((mesh.positions - surface) * outward, axis=1)
    deficit = np.maximum(clearance - gap, 0) / cosine
    lift = np.repeat(deficit.reshape(-1, 3).max(axis=1), 3)
    positions = mesh.positions + radial * lift[:, None]

    # The material reads _PROXY_NORMAL separately from the card normal.
    # Favor the cranium near dense roots, the real wave on exposed lengths.
    strength = {"locks": 0.38, "temple": 0.28, "fly": 0.08}.get(cards[0].region, 0.88)
    transfer = np.repeat([strength / (1 + c.layer) for c in cards], [3 * len(c.points) for c in cards])
    transfer *= smooth(0.04, 0.003, gap + cosine * lift)
    proxy = unit(mesh.normals + (mesh.proxy_normals - mesh.normals) * transfer[:, None])
    return replace(mesh, positions=positions, proxy_normals=proxy)


def build_groom_cards(
    guides: Iterable[HairGuide],
    scalp: Scalp,
    *,
    columns: int = 6,
    seed: int = 12051,
    mobile: bool = False,
    cluster_size: int = 1,
    clearance: float = 0.0002,
) -> dict[str, HairMesh]:
    """Group similar native trajectories and build V-cambered strips by region.

    Each guide declares one to six layers. Regions "base", "locks", "temple"
    and "fly" start in progressively sparser lanes. Other labels retain their
    name and use base density. Cluster size bounds the number of fibers per
    lock. A nonnegative normal clearance in meters applies to every vertex.
    """
    if any(not isinstance(n, (int, np.integer)) or n < 1 for n in (columns, cluster_size)):
        raise ValueError("Expected positive integral atlas columns and cluster size")
    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError("Expected finite nonnegative scalp clearance")
    regions = {}
    for guide in guides:
        anchors = _check_guide(guide)
        regions.setdefault(guide.region, []).append(replace(guide, anchors=anchors))
    if not regions:
        raise ValueError("Expected at least one hair guide")
    rng = np.random.default_rng(seed)
    meshes = {}
    for region, group in regions.items():
        cards = [
            card
            for lock in _clusters(group, cluster_size)
            for card in _tiers(lock, scalp, rng, columns, mobile)
        ]
        mesh = build_hair_cards(cards, scalp, columns=columns)
        meshes[region] = _dress(mesh, cards, scalp, clearance)
    return meshes


@dataclass(frozen=True, slots=True, eq=False)
class Lock:
    """Parent guide, strand family, roll, and spring group in the authored groom."""

    guide: HairGuide
    lane: int
    chain: int
    profile: str = "v"
    bank: float = 0.0
    frame_origin: ArrayLike | None = None
    protected: bool = False


def _subclumps(parent, index, scalp, rng):
    guide = parent.guide
    # Parent, main child, counter-lock, and a wisp split from the main
    # child. A fifth child grows off the wisp to break up the silhouette.
    long = guide.region in ("frame", "drape", "feather", "part", "loc", "front_loc")
    center = resample_guide(_check_guide(guide), 96 if long else 48)
    # Fair the centre line before transporting frames. Otherwise very
    # small bumps in a shrinkwrapped path grow into angular strip edges.
    for _ in range(21 if long else 5):
        center[1:-1] = (center[:-2] + 2 * center[1:-1] + center[2:]) * 0.25
    t = np.linspace(0, 1, len(center))
    axis = unit(np.gradient(center, axis=0))
    origin = scalp.center if parent.frame_origin is None else parent.frame_origin
    across, normal = bishop_frames(axis, unit(center - origin))
    paths = [center]
    sign = rng.choice((-1.0, 1.0))
    for layer in range(guide.layers):
        lane = (parent.lane, min(parent.lane + 1, 3), 3, 4, 5, 5)[layer]
        width = guide.width * (1.0, 0.64, 0.47, 0.30, 0.23, 0.18)[layer]
        profile = parent.profile if layer == 0 else "v"
        phase = rng.uniform(-np.pi, np.pi)
        if layer:
            ancestor = (0, 0, 0, 1, 3, 2)[layer]
            base = paths[ancestor]
            # Each generation inherits curvature from its parent. The
            # tip can curl away independently but its root stays seated.
            turn = (-1 if layer % 2 == 0 else 1) * sign
            spread = turn * (0.22 + 0.069 * np.sin(8 * t + phase))
            off = guide.width * (1.0 if layer < 3 else 0.59) * spread
            height = (0.00195 + 0.00096 * layer) * (1 + 0.37 * np.sin(6 * t + phase))
            offset = across * off[:, None] + normal * height[:, None]
            if parent.profile != "v":
                offset *= 0.62
            for _ in range(3):
                offset[1:-1] = 0.25 * (offset[:-2] + 2 * offset[1:-1] + offset[2:])
            p = base + offset * smooth(0, 0.33, t)[:, None]
            if lane >= 4:
                p += (normal * 0.004 + turn * across * 0.003) * smooth(0.32, 1, t)[:, None]
            paths.append(p)
        roll = parent.bank + rng.uniform(-0.11, 0.11) + 0.13 * np.sin(5 * t + phase)
        if profile == "tube":
            roll += (4.5 if guide.region in ("loc", "front_loc") else 1.27) * t
        if profile == "cross":
            roll += 4.7 * t
        yield CardGuide(
            paths[layer],
            width,
            lane,
            roll,
            guide.region,
            layer,
            profile,
            chain=parent.chain,
            parent=index,
            frame_origin=parent.frame_origin,
            protected=parent.protected,
        )


def _sample_card(card, segments, scalp, *, long):
    path = card.points
    delta = np.diff(path, axis=0)
    turn = np.linalg.norm(np.diff(unit(delta), axis=0), axis=1)
    # Spend the next span where the tangent turns most, especially
    # through the crown-to-temple bend and around cylindrical tips.
    length = np.r_[0, np.cumsum(np.linalg.norm(delta, axis=1))]
    winding = card.region in ("part", "frame", "drape", "feather", "front_loc", "loc")
    bend_weight = 0.046 if winding else 0.018
    arc = length + bend_weight * np.r_[0, np.cumsum(np.maximum(np.r_[0, turn], np.r_[turn, 0]))]
    rows = np.linspace(0, arc[-1], segments + 1)
    if card.seated_rows > 1:
        # Keep real physical spacing at the visible hairline in both LODs.
        # A 300 mm loc cannot use the same fractional root fade as a wisp.
        lead = [0, 0.0075, 0.017, 0.030] if card.region == "front_loc" else [0, 0.0075]
        first = np.interp(lead, length, arc)
        rows[: len(first)] = first
        rows[len(first) - 1 :] = np.linspace(first[-1], arc[-1], len(rows) - len(first) + 1)
    if card.region in ("loc", "front_loc") and card.profile == "tube":
        fixed = 3 if card.region == "front_loc" else 0
        shoulder = np.interp(length[-1] - 0.0065, length, arc)
        rows[fixed:-1] = np.linspace(rows[fixed], shoulder, len(rows) - fixed - 1)
    p = np.column_stack([np.interp(rows, arc, v) for v in path.T])
    roll = np.interp(rows, arc, card.twist)
    t = np.interp(rows, arc, length) / length[-1]
    if (
        card.region in ("drape", "nape", "temple", "loc", "part", "frame", "feather")
        and card.profile != "tube"
    ):
        # Blend toward a horizontal normal as the curtain clears the jaw.
        # Filter the roll through the entire bend, including the handoff
        # from the spherical crown to the long sides.
        tangent = unit(np.gradient(p, axis=0))
        _, proxy = scalp.project(p)
        side, up = bishop_frames(tangent, proxy)
        x, y, z = (p - scalp.center).T
        horizontal = unit(np.column_stack((x, np.zeros_like(y), z)))
        yaw = np.unwrap(np.arctan2((horizontal * side).sum(1), (horizontal * up).sum(1)))
        yaw -= np.rint(yaw[np.argmin(abs(y))] / (2 * np.pi)) * (2 * np.pi)
        roll += smooth(0.068, -0.038, y) * yaw
        for _ in range(4):
            roll[1:-1] = 0.25 * (roll[:-2] + 2 * roll[1:-1] + roll[2:])
    root, end, start = 0.31, 0.12, 0.58
    if card.region in ("base", "temple", "nape", "ear", "drape"):
        root, end, start = 0.44, 0.21, 0.61
    if card.region in ("hairline", "inner"):
        root, end, start = 0.25, 0.16, 0.71
    if card.region in ("part", "frame", "feather"):
        root, end, start = 0.25, 0.18, 0.55
    if card.region in ("earline", "occipital", "seam"):
        root, end, start = 0.53, 0.47, 0.85
    if card.region == "curl":
        end, start = 0.16, 0.68
    if card.region in ("loc", "front_loc"):
        root, end, start = 0.26, 0.22, 0.949
    if card.region == "knot":
        start = 0.86
    growth = 0.13 if card.region in ("part", "frame", "loc", "front_loc") else 0.20
    # Overlap the long locks before they crest. The swept cut keeps its
    # narrower parting and the same card allocation at both tiers.
    if long and card.region in ("frame", "part"):
        root, growth = 0.41, 0.063
    taper = (root + (1 - root) * smooth(0, growth, t)) * (1 - (1 - end) * smooth(start, 1, t))
    if card.region == "hairline":
        taper[1] = min(taper[1], 0.45)
    # Minimum strip width along the final span is proportional to its
    # length, independent of the LOD. This avoids sliver triangles.
    chord = np.linalg.norm(np.diff(p, axis=0), axis=1)
    taper = np.maximum(taper, np.maximum(np.r_[0, chord], np.r_[chord, 0]) * 0.05 / card.width)
    return replace(card, points=p, twist=roll, taper=taper)


def _mobile_keep(card, index, long):
    """Boundary identity takes priority over optional interior layers."""
    if card.protected:
        return True
    if card.layer:
        return not long and index % 4 == 0
    if card.profile == "cross":
        return index % 4 == 0
    stride = {"drape": 3, "fly": 4, "sweep": 3, "under": 2}
    if card.region in stride:
        return index % stride[card.region] == 0
    if card.region == "base":
        return index % (3 if long else 5) != 1
    if card.region == "curl" and card.profile != "tube":
        return index % 3 != 2
    return True


def _crest_strip(card):
    """The narrow overlaps on the crest share the protected parting region."""
    return card.region == "seam" and card.width < 0.014


def _profile(card, mobile, long):
    # Single quads suffice across a narrow wisp. Reserve camber for
    # broad visible locks and the strap contact strip in both tiers.
    if card.profile == "tube" and card.region in ("front_loc", "loc"):
        return replace(card, sides=4 if mobile else 5)
    if card.profile != "v" or card.region == "brush":
        return card
    fine = card.lane >= 4 or card.region in ("inner", "baby", "hairline", "ear", "underfringe", "occipital")
    if _crest_strip(card):
        # Narrow longitudinal strips spend their triangles along the
        # arc of the crown instead of adding a third transverse vertex.
        return replace(card, profile="flat")
    if long and mobile and card.region == "fringe":
        return replace(card, profile="flat")
    if card.region == "drape" and card.width < 0.020:
        return replace(card, profile="flat")
    if fine or (mobile and card.region in ("nape", "temple", "base", "drape", "earline", "seam", "under")):
        return replace(card, profile="flat")
    return card


def _minimum(card, mobile, long):
    """Whole rows reserved before dividing the remaining curvature budget."""
    if card.region == "brush":
        return 20 if mobile else 31
    if card.region == "earline":
        return 11 if mobile else 14
    if card.region == "occipital":
        return 10
    if card.region == "seam":
        return 27 if _crest_strip(card) else 10
    if long and card.region == "fringe":
        return 4 if card.lane < 4 else 6
    if card.region == "front_loc":
        return 14
    if card.region == "loc":
        return 11 if card.profile == "tube" else 7
    if card.region == "frame":
        return 10
    if card.region in ("part", "frame", "drape", "feather"):
        return 8
    if card.region in ("base", "nape") and card.lane == 0:
        return 6
    if card.region in ("inner", "hairline"):
        return 5
    if card.profile == "tube":
        return 6
    return 3


def hierarchical_clumps(locks, scalp, budget, *, mobile=False, seed=31603):
    """Reserve the complete perimeter before simplifying interior fill and allocating rows."""
    rng = np.random.default_rng(seed)
    groups = [list(_subclumps(lock, i, scalp, rng)) for i, lock in enumerate(locks)]
    cards = []
    costs = []
    long = any(group[0].region in ("drape", "loc") for group in groups)
    counts = {}
    focus = {
        "brush": 0,
        "temple": 0.57,
        "ear": 0.52,
        "earline": 0.3,
        "nape": 0.55,
        "occipital": 0.3,
        "hairline": 0.54,
        "inner": 0.62,
        "base": 0.77,
        "seam": 0.9,
        "part": 1.65,
        "frame": 2.74,
        "feather": 1.48,
        "fringe": 1.18,
        "drape": 1.03,
        "knot": 1.45,
        "curl": 1.45,
        "loc": 1.34,
        "front_loc": 2.25,
    }
    for group in groups:
        for card in group:
            family = (card.region, card.profile, card.layer, card.lane if card.region == "fly" else 0)
            index = counts.get(family, 0)
            counts[family] = index + 1
            if mobile and not _mobile_keep(card, index, long):
                continue
            card = _profile(card, mobile, long)
            cards.append(card)
            delta = np.diff(card.points, axis=0)
            length = np.linalg.norm(delta, axis=1).sum()
            bend = np.linalg.norm(np.diff(unit(delta), axis=0), axis=1).sum()
            importance = (length + 0.026 * bend) ** 0.87
            if card.region == "curl" and card.profile == "tube":
                importance *= 1.46
            costs.append(importance * focus.get(card.region, 1.0) * (1.0 if card.lane <= 2 else 0.83))
    cost = np.asarray(costs)
    step = np.array([card.triangles_per_span for card in cards])
    lower = np.array([_minimum(card, mobile, long) for card in cards])
    if not len(cards) or lower @ step > budget or not cost.any():
        raise ValueError(f"Insufficient triangle budget for the authored guides ({lower @ step} > {budget})")
    exact = (budget - lower @ step) * cost / (cost @ step)
    segments = lower + np.floor(exact).astype(int)
    spare = budget - segments @ step
    # Largest remainder, respecting the distinct span costs of wisps,
    # cambered strips, three-sided curls and the rounder loc profiles.
    while spare >= step.min():
        priority = np.where(step <= spare, lower + exact - segments, -np.inf)
        i = priority.argmax()
        segments[i] += 1
        spare -= step[i]
    return [_sample_card(card, n, scalp, long=long) for card, n in zip(cards, segments, strict=True)]


# Exactly four and two little-endian GPU words respectively. Offsets count
# points, not bytes. Store triangle corners directly to avoid an index lookup.
_ATTACHMENT = np.dtype(
    [("corners", "<u2", 3), ("kind", "u1"), ("count", "u1"), ("bc", "<u2", 2), ("first", "<u4")]
)
_POINT = np.dtype([("xyz", "<i2", 3), ("radius", "<u2")])
_POSITION_SCALE = 65536
_RADIUS_SCALE = 1_000_000


@dataclass(frozen=True, slots=True, eq=False)
class MicroStrand:
    """One root-to-tip polyline with scalar or per-point radii in meters.

    Portrait kind bytes are 0 upper lash, 1 lower lash, 2 eyebrow, 3 hairline,
    4 flyaway. The remaining byte values are available to other grooms.
    """

    points: ArrayLike
    radii: ArrayLike
    kind: int = 0


def _frames(head, records):
    a, b, c = head[records["corners"]].transpose(1, 0, 2)
    bc = records["bc"] / 65535
    anchor = a + (b - a) * bc[:, :1] + (c - a) * bc[:, 1:]
    x = unit(b - a)
    z = unit(np.cross(x, c - a))
    return anchor, np.stack((x, np.cross(z, x), z), axis=1)


@dataclass(frozen=True, slots=True)
class EncodedStrands:
    """Raw little-endian buffers for a batch of Head-attached ribbons.

    Per strand (16 bytes), ABC vertex indices (3 x u16), kind and point count
    (2 x u8), barycentric B,C (2 x UNORM16), first point index (u32).
    Per point (8 bytes), local XYZ (3 x i16 at 65536 units/m), radius (u16
    micrometers). X follows AB, Z the wound triangle normal, Y = Z cross X.
    The first point includes any residual from closest-surface projection.
    """

    attachments: bytes
    points: bytes

    def decode(self, vertices: ArrayLike) -> list[MicroStrand]:
        """Evaluate the strand frames on bind or posed Head skin vertices."""
        head = _vertices(vertices, "Head")
        records = np.frombuffer(self.attachments, _ATTACHMENT)
        points = np.frombuffer(self.points, _POINT)
        counts = records["count"].astype(np.int64)
        if (
            not len(records)
            or records["corners"].max() >= len(head)
            or np.any(records["bc"].sum(axis=1) > 65535)
            or np.any(counts < 2)
            or not np.array_equal(records["first"], np.cumsum(counts) - counts)
            or counts.sum() != len(points)
        ):
            raise ValueError("Invalid Head micro-strand attachment or point range")
        anchors, frames = _frames(head, records)
        output = []
        for r, anchor, frame in zip(records, anchors, frames, strict=True):
            start = int(r["first"])
            section = points[start : start + int(r["count"])]
            xyz = anchor + (section["xyz"] / _POSITION_SCALE) @ frame
            output.append(MicroStrand(xyz, section["radius"] / _RADIUS_SCALE, int(r["kind"])))
        return output


def encode_micro_strands(
    strands: Iterable[MicroStrand], vertices: ArrayLike, triangles: ArrayLike
) -> EncodedStrands:
    """Bind roots to the closest Head skin triangles with deterministic NumPy BVH ties.

    Supply final, split Head vertex indices, before adding any unrelated
    primitives. Quantize offsets against the stored barycentrics so the
    neutral curve error is bounded by half a position step per local axis.
    """
    strands = list(strands)
    if not strands:
        raise ValueError("Expected at least one micro-strand")
    head = _vertices(vertices, "Head")
    paths = [_vertices(s.points, "strand points") for s in strands]
    counts = np.array([len(p) for p in paths])
    if counts.min() < 2 or counts.max() > 255 or counts.sum() > 0xFFFFFFFF:
        raise ValueError("Expected 2 to 255 points per strand and 32-bit point indices")
    cage = bake_cage([p[0] for p in paths], head, triangles, backend="numpy")
    corners = np.asarray(triangles)[cage.tri_idx]
    if corners.max() > 65535:
        raise ValueError("Head vertex index exceeds the 16-bit attachment format")
    records = np.empty(len(strands), dtype=_ATTACHMENT)
    records["corners"] = corners
    records["count"] = counts
    records["first"] = np.cumsum(counts) - counts
    bc = np.rint(cage.bary[:, 1:].astype(float) * 65535)
    bc[:, 1] = np.minimum(bc[:, 1], 65535 - bc[:, 0])
    records["bc"] = bc
    anchors, frames = _frames(head, records)
    points = np.empty(counts.sum(), dtype=_POINT)
    for i, strand in enumerate(strands):
        if not isinstance(strand.kind, (int, np.integer)) or not 0 <= strand.kind <= 255:
            raise ValueError("Strand kind must fit in one byte")
        records["kind"][i] = strand.kind
        radii = np.broadcast_to(np.asarray(strand.radii, dtype=float), (counts[i],))
        if not np.isfinite(radii).all() or radii.min() < 0 or radii.max() * _RADIUS_SCALE > 65535:
            raise ValueError("Expected finite nonnegative radii in the 16-bit micrometer range")
        local = np.rint(((paths[i] - anchors[i]) @ frames[i].T) * _POSITION_SCALE)
        if local.min() < -32768 or local.max() > 32767:
            raise ValueError("Point beyond the signed 16-bit strand frame")
        if np.any(np.all(np.diff(local, axis=0) == 0, axis=1)):
            raise ValueError("Consecutive points coincide after strand quantization")
        start = int(records["first"][i])
        section = points[start : start + counts[i]]
        section["xyz"] = local
        section["radius"] = np.rint(radii * _RADIUS_SCALE)
    return EncodedStrands(records.tobytes(), points.tobytes())


def _lid_edge_frames(encoded, triangles, neutral):
    """Prefer the lid-facing incident triangle over the folding crease.

    Lash roots sit on shared margin edges. A nearest-triangle tie on the
    other side can turn a shaft into the brow when the upper lid retracts.
    """
    records = np.frombuffer(encoded.attachments, _ATTACHMENT).copy()
    points = np.frombuffer(encoded.points, _POINT).copy()
    local = points["xyz"].reshape(len(records), -1, 3)
    old_anchor, old_frame = _frames(neutral, records)
    a, b, c = neutral[triangles].transpose(1, 0, 2)
    normal = unit(np.cross(b - a, c - a))
    edges = {}
    for i, tri in enumerate(triangles):
        for j in range(3):
            edges.setdefault(tuple(sorted((tri[j], tri[j - 1]))), []).append(i)
    for i in np.flatnonzero(records["kind"] < 2):
        row = records[i]
        bc = row["bc"].astype(int)
        w = np.r_[65535 - bc.sum(), bc]
        if w.min() > 8:
            continue
        keep = np.argsort(w)[1:]
        x, y = row["corners"][keep]
        choices = edges[tuple(sorted((x, y)))]
        sign = 1 if row["kind"] == 0 else -1
        surface = min(choices, key=lambda k: sign * normal[k, 1])
        tri = triangles[surface]
        # Put the bound edge first. Rotate only, preserving face winding.
        other = int(np.flatnonzero((tri != x) & (tri != y))[0])
        row["corners"] = np.roll(tri, 2 - other)
        index = int(row["corners"][1] == y)
        row["bc"] = [w[keep[index]], 0]
    anchor, basis = _frames(neutral, records)
    world = (local / _POSITION_SCALE) @ old_frame + old_anchor[:, None]
    local[:] = np.rint(((world - anchor[:, None]) @ basis.transpose(0, 2, 1)) * _POSITION_SCALE)
    return EncodedStrands(records.tobytes(), points.tobytes())


def clear_micro_strands(encoded: EncodedStrands, triangles, poses):
    """Fit a single quantized local arc to every supplied deformation.

    The ribbon renderer transports a whole fiber with one triangle. Test
    that exact motion, including the intermediary points. Ease affected
    shafts out of the skin in triangle space without moving the follicle.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    poses = list(poses)
    encoded = _lid_edge_frames(encoded, triangles, poses[0])
    records = np.frombuffer(encoded.attachments, _ATTACHMENT)
    frames = []
    for vertices in poses:
        # Localize before conversion to float32 BVH coordinates so contact
        # tests do not depend on the humanoid's height above world origin.
        head = (vertices - vertices[0]) * 1000
        anchor, axes = _frames(head, records)
        tree = BVHTree.FromPolygons(head.tolist(), triangles.tolist(), all_triangles=True)
        frames.append((anchor[:, None], axes, tree))
    points = np.frombuffer(encoded.points, _POINT).copy()
    local = points["xyz"].reshape(len(records), -1, 3)
    # The longest flyaways span several centimeters per step. Keep a
    # positive departure angle at the follicle even when the fitted
    # support triangle rolls against the tangent of the first chord.
    glints = records["kind"] == 4
    tangent = np.linalg.norm(local[glints, 1, :2].astype(float), axis=1)
    local[glints, 1, 2] = np.maximum(local[glints, 1, 2], np.ceil(0.105 * tangent))
    source = local.astype(float).copy()
    steps = np.linspace(0, 1, local.shape[1])
    span = np.linalg.norm(np.diff(source, axis=1), axis=2).sum(1)

    def crosses(tree, strand):
        p = Vector(strand[0])
        for i, point in enumerate(strand[1:]):
            q = Vector(point)
            direction = q - p
            length = direction.length
            direction.normalize()
            skip = 0.002 if i == 0 else 0
            if tree.ray_cast(p + direction * skip, direction, length - skip)[0] is not None:
                return True
            p = q
        return False

    check = np.arange(len(records))
    adjusted = []
    for attempt in range(15):
        bad = np.zeros(len(check), bool)
        for anchor, axes, tree in frames:
            ids = np.flatnonzero(~bad)
            idx = check[ids]
            moved = (local[idx] * (1000 / _POSITION_SCALE)) @ axes[idx] + anchor[idx]
            for i, curve in zip(ids, moved.tolist(), strict=True):
                if crosses(tree, curve):
                    bad[i] = True
        check = check[bad]
        if not len(check):
            break
        adjusted.append(np.bincount(records["kind"][check], minlength=5).tolist())
        # Tilt outward gradually, reducing the reach of a few long hairs
        # at the brow/lid contact. Keep the curl and every stored radius.
        amount = (attempt + 1) * 0.072
        bend = source[check] * (1 - 0.52 * amount)
        bend[:, :, 2] += amount * span[check, None] * (0.65 * steps + 0.35 * steps**0.45)
        # A collapsing brow rolls the lash frame toward the forehead.
        # Lay the upper shafts forward under it, preserving the root curl.
        upper = records["kind"][check] == 0
        roll = np.array([0, -0.82, 0.51]) @ frames[0][1][check[upper]].transpose(0, 2, 1)
        reach = span[check[upper], None] * steps[None] * amount
        bend[upper] = source[check[upper]] * (1 - 0.40 * amount) + roll[:, None] * reach[..., None]
        if abs(bend).max() > 32767:
            raise ValueError("Strand clearance exceeds local frame range")
        local[check] = np.rint(bend)
    if len(check):
        raise ValueError(f"Unresolved micro-strand contacts {check.tolist()}")
    return EncodedStrands(encoded.attachments, points.tobytes()), {
        "poses": len(frames),
        "correctionsByPass": adjusted,
        "shaftCrossings": len(check),
        "rootToleranceMm": 0.002,
    }
