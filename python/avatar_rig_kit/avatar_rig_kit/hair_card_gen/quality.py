"""Check decoded deliveries against the installed heads, bodies and socket gear."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .._gltf import Document, hierarchy, read_glb_chunks
from .._portrait import pixels, sample
from .._tooling import FOUNDRY_ROOT, ktx_extract_raw_level, read_primitive, require
from ..normalize_humanoid_rig import validate_spring_bone_limits
from ._geometry import tuck_slivers, unit
from .atlas_baker import GROOM_MAPS, HAIR_CUTOFF
from .build import BUDGETS, TUCKS
from .fit import (
    BAND_SLOPE,
    BAND_Y,
    BASES,
    CENTER,
    GOGGLE_OFFSET,
    HEAD_FITS,
    Registration,
    _cast,
    _nearest,
    _tree,
)
from .styles import BOUNDARIES, CHAINS, STYLES


def _load_batch(paths):
    """Amortize the workspace Meshopt decoder startup over the whole fitting set."""
    decoder = """
        import { MeshoptDecoder } from 'meshoptimizer';
        import { readFileSync } from 'node:fs';
        await MeshoptDecoder.ready;
        for (const path of process.argv.slice(1)) {
            const file = readFileSync(path);
            const end = 20 + file.readUInt32LE(12);
            const views = JSON.parse(file.toString('utf8', 20, end)).bufferViews;
            for (const view of views) {
                const e = view.extensions?.EXT_meshopt_compression;
                if (!e) continue;
                const start = end + 8 + (e.byteOffset ?? 0);
                const src = file.subarray(start, start + e.byteLength);
                const dst = Buffer.alloc(view.byteLength);
                MeshoptDecoder.decodeGltfBuffer(dst, e.count, e.byteStride, src, e.mode, e.filter);
                process.stdout.write(dst);
            }
        }
    """
    decoded = memoryview(
        subprocess.check_output(
            ["node", "--input-type=module", "-e", decoder, *paths],
            cwd=FOUNDRY_ROOT,
        )
    )
    docs = {}
    for path in paths:
        doc = Document(*read_glb_chunks(path))
        for view in doc.views:
            if "EXT_meshopt_compression" in view.get("extensions", {}):
                view.update(buffer=0, byteOffset=len(doc.binary))
                length = view["byteLength"]
                require(len(decoded) >= length, f"Truncated Meshopt view in {path.name}")
                doc.binary.extend(decoded[:length])
                decoded = decoded[length:]
        docs[path] = doc
    require(not decoded, "Unconsumed Meshopt views")
    return docs


def validate_rig(doc, attrs, style):
    data = doc.data
    (skin,) = data["skins"]
    palette = skin["joints"]
    require(1 < len(palette) <= 30 and skin["skeleton"] == palette[0], "Invalid hair skin")
    require(data["nodes"][palette[0]]["name"] == "head", "Hair must bind to head")
    require({"VRMC_springBone", "VRMC_springBone_limit"} <= set(data["extensionsUsed"]), "Spring extensions")
    require(not validate_spring_bone_limits(data), "Invalid joint limits")
    joints, weights = attrs["JOINTS_0"], attrs["WEIGHTS_0"]
    require(joints.shape == weights.shape == (len(attrs["POSITION"]), 4), "Skin must be VEC4")
    require(weights.min() >= 0 and abs(weights.sum(1) - 1).max() < 1e-6, "Bad skin weights")
    require(joints.max() == len(palette) - 1 and joints.min() == 0, "Invalid joint indices")
    _, worlds = hierarchy(data["nodes"])
    bind = worlds[palette]
    require(abs(bind @ doc.array(skin["inverseBindMatrices"]) - np.eye(4)).max() < 2e-7, "Inverse binds")
    rig = data["extensions"]["VRMC_springBone"]
    require(len(rig["springs"]) == CHAINS[style] and len(rig["colliders"]) >= 2, "Spring count")
    for spring in rig["springs"]:
        chain = spring["joints"]
        require(spring["colliderGroups"] == [0] and len(chain) == 4, "Unbounded spring")
        require(chain[-1]["node"] not in palette, "Spring tip consumes a skin joint")
        types = {k for j in chain[:-1] for k in j["extensions"]["VRMC_springBone_limit"]["limit"]}
        require(types == {"cone", "hinge", "spherical"}, "Spring is missing a joint limit")
        pivots = worlds[[j["node"] for j in chain], :3, 3]
        radius = max(j["hitRadius"] for j in chain)
        for collider in rig["colliders"]:
            capsule = collider["shape"]["capsule"]
            start = worlds[collider["node"], :3, 3] + capsule["offset"]
            axis = np.subtract(capsule["tail"], capsule["offset"])
            along = ((pivots - start) @ axis / (axis @ axis)).clip(0, 1)
            gap = np.linalg.norm(pivots - start - along[:, None] * axis, axis=1)
            require(gap.min() > capsule["radius"] + radius, "Rest spring inside a collider")
    return bind[0, :3, 3]


def _strips(faces, count):
    """Open ribbon edges are intentional. No repeated directed edges or orphan vertices."""
    require(
        faces.min() >= 0 and faces.max() < count and np.all(np.bincount(faces.ravel(), minlength=count)),
        "Invalid index or orphan",
    )
    edges = faces.astype(np.int64)
    require(
        len(np.unique(edges * count + np.roll(edges, -1, axis=1))) == edges.size,
        "Non-manifold edge or inconsistent winding",
    )


def _aspect(p, faces):
    a, b, c = p[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    length2 = np.maximum.reduce([np.sum(d * d, axis=1) for d in (a - b, b - c, c - a)])
    require(area.min() > 2e-9 and (area / length2).min() >= 0.01, "Sliver or collapsed triangle")
    return float((area / length2).min())


def _band_profile(tree, rays, offset=0.0):
    origin = GOGGLE_OFFSET + [0, BAND_Y + offset, 0]
    start = origin + 0.195 * rays
    return 0.195 - np.fromiter(
        (
            tree.ray_cast(o, r, 0.195)[3] or 0.195
            for o, r in zip(start.tolist(), (-rays).tolist(), strict=True)
        ),
        float,
        len(rays),
    )


def _visible(alpha, attrs, indices, weights):
    uv = np.einsum("ijk,ij->ik", attrs["TEXCOORD_0"][indices], weights)
    coverage = sample(alpha, uv * alpha.shape[::-1] - 0.5)
    fade = np.einsum("ij,ij->i", attrs["COLOR_0"][indices, 3], weights)
    return coverage * fade > HAIR_CUTOFF * 255


def hairline_coverage(alpha, attrs, p, faces):
    """Measure the centre part on a 1 mm grid without counting the cap."""
    covered = np.zeros((37, 51), bool)
    # Only rasterize triangles that can reach the forehead window. Keep
    # straddling triangles even when no vertex is inside the rectangle.
    z = p[faces, 2]
    faces = faces[(z[:, 0] > 0) | (z[:, 1] > 0) | (z[:, 2] > 0)]
    for y, x, tri, weights in pixels(1000 * p[faces, :2] - [-25, 144], 51, 37):
        idx = faces[tri]
        front = np.einsum("ij,ij->i", p[idx, 2], weights) > 0
        keep = front & _visible(alpha, attrs, idx, weights)
        covered[y[keep], x[keep]] = True
    return float(covered.mean())


# Orthographic projections in the registered head frame, in millimetres.
# The side window follows the superior helix from the nape to the sideburn.
# Opposite sides have separate depth buffers, so a far-side card cannot pass.
def _windows():
    z = np.arange(-65, 37)
    edge = np.interp(
        z,
        [-65, -54, -45, -38, -35, -31, -27, -24, -12, 0, 9, 15, 22, 26, 32, 36],
        [60, 65, 71, 79, 86, 92, 95, 96, 97, 97, 96, 93, 88, 86, 91, 96],
    )
    y = np.arange(60, 124)[:, None]
    return {
        "ear": ((2, 1, 0), (-65, 60), (y >= edge) & (y <= edge + 26)),
        "nape": ((0, 1, 2), (-52, 53), np.ones((26, 105), bool)),
        "crown": ((0, 2, 1), (-10, -24), np.ones((89, 36), bool)),
    }


_WINDOWS = _windows()
_SIDE = ("ear", "earline", "temple", "nape", "occipital")
_FRONT = ("hairline", "inner", "part", "frame", "fringe", "seam", "front_loc")


def _profile_depth(name, triangles, visibility=None):
    axes, origin, mask = _WINDOWS[name]
    h, w = mask.shape
    depth = np.zeros((2 if name == "ear" else 1, h, w))
    projected = triangles[:, :, axes] * 1000
    for y, x, tri, weights in pixels(projected[:, :, :2] - origin, w, h):
        d = np.einsum("ij,ij->i", projected[tri, :, 2], weights)
        side = (d < 0).astype(int) if name == "ear" else np.zeros_like(y)
        d = abs(d) if name == "ear" else -d if name == "nape" else d
        use = mask[y, x] & (d > 0)
        if visibility is not None:
            alpha, attrs, faces = visibility
            # Test the actual delivered texels and interpolated vertex
            # alpha, including triangles behind transparent fibres.
            use[use] = _visible(alpha, attrs, faces[tri[use]], weights[use])
        np.maximum.at(depth, (side[use], y[use], x[use]), d[use])
    return depth[:, mask]


def perimeter_reference(heads):
    """Conservative skin depth across both physical heads and both LODs."""
    triangles = np.concatenate(heads)
    return {key: _profile_depth(key, triangles) for key in _WINDOWS}


def _boundary_faces(faces, starts, protected, names):
    # Derive strip spans from the decoded root runs, never from triangle
    # counts. A packed triangle may be cyclically rotated by Meshopt.
    selected = np.isin(starts, np.concatenate([protected.get(key, []) for key in names]))
    return faces[selected[np.searchsorted(starts, faces[:, 0], side="right") - 1]]


def perimeter_coverage(alpha, attrs, p, faces, protected, reference):
    """Require unbroken, visible near-side coverage by the protected cards alone."""
    roots = attrs["TEXCOORD_0"][:, 1] < 0.008
    starts = np.flatnonzero(roots & ~np.roll(roots, 1))
    boundary = _boundary_faces(faces, starts, protected, _SIDE)
    groups = {"ear": boundary, "nape": boundary}
    if "seam" in protected:
        groups["crown"] = _boundary_faces(faces, starts, protected, ("seam", "part", "frame", "front_loc"))
    result = {}
    for name, indices in groups.items():
        depth = _profile_depth(name, p[indices], (alpha, attrs, indices))
        margin = depth - reference[name]
        # A single thin backing strip on the skin cannot hide a missing
        # crown overlap. The ridge has to retain actual relief as well.
        gaps = np.count_nonzero(margin <= (2.5 if name == "crown" else 0))
        require(not gaps, f"Open {name} perimeter after alpha test ({gaps}/{margin.size})")
        result[name] = {
            "samples": margin.size,
            "misses": int(gaps),
            "minDepthMm": round(float(margin.min()), 4),
        }
    return result


def front_attachments(style, p, attrs, protected, alpha):
    """Locate the seated lead-in on the packed cards, beyond the invisible roots."""
    uv = attrs["TEXCOORD_0"]
    root = uv[:, 1] < 0.008
    starts = np.flatnonzero(root & ~np.roll(root, 1))
    widths = np.flatnonzero(root & ~np.roll(root, -1)) + 1 - starts
    require(set(protected) <= BOUNDARIES, "Unknown protected region")
    tags = np.concatenate(list(protected.values()))
    require(len(np.unique(tags)) == len(tags) and np.isin(tags, starts).all(), "Bad protected start")
    expected = {*_SIDE, "hairline", "inner", "baby", "brush"}
    expected.update(
        {
            "hair_swept_part": ("seam", "part", "fringe"),
            "hair_textured_crop": ("fringe", "underfringe"),
            "hair_feathered_layers": ("seam", "part", "frame", "fringe", "feather"),
            "hair_coily_locs": ("seam", "front_loc", "fringe"),
        }.get(style, ())
    )
    require(all(protected.get(key) for key in expected), "Missing protected boundary")
    baby = np.asarray(protected["baby"])
    require(set((uv[baby, 0] * 6).astype(int)) == {4, 5}, "Missing baby hair lanes")
    front = np.asarray(sorted(i for key in _FRONT for i in protected.get(key, [])))
    cols = widths[np.searchsorted(starts, front)]
    # Include the full first exposed row, on both edges of each ribbon.
    # For the six forward ropes, include the next complete ring as well.
    rows = 2 + np.isin(front, protected.get("front_loc", []))
    idx = front[:, None] + np.arange(int((cols * rows).max()))
    samples = idx[np.arange(idx.shape[1]) < (cols * rows)[:, None]]
    color = attrs["COLOR_0"]
    require(
        (color[front, 3] <= 0.04).all()
        and np.all((color[front + cols, 3] > HAIR_CUTOFF) & (color[front + cols, 3] < 0.5))
        and color[front + cols, :3].min() > 0.9,
        "Missing graduated front root fade",
    )
    if style == STYLES[5]:
        # Identify tubes independently, so a lifted rope cannot escape
        # measurement by dropping its tag or moving the part up the skull.
        tubes = (widths >= 5) & (p[starts, 2] > 0.070)
        locs = np.asarray(protected["front_loc"])
        require(len(locs) >= 6 and np.isin(starts[tubes], locs).all(), "Unprotected front loc")
        width = widths[np.searchsorted(starts, locs)]
        require(width.min() >= 5 and width.min() == width.max(), "Invalid front loc profile")
        ring = locs[:, None, None] + np.arange(3 * width[0]).reshape(3, -1)
        centers = p[ring[:, :, :-1]].mean(2)
        near = (centers[:, 0, 1] < 0.130) & (centers[:, 0, 2] > 0.090)
        reach = np.linalg.norm(centers[:, 2] - centers[:, 0], axis=1)
        require(near.sum() >= 2 and reach.min() >= 0.012, "Short or recessed front loc seating")
        visible_rings = ring[:, 1:]
        texture = sample(alpha, uv[visible_rings].reshape(-1, 2) * alpha.shape[::-1] - 0.5)
        exposed = texture.reshape(visible_rings.shape) * color[visible_rings, 3]
        require((exposed.max(2) > 255 * HAIR_CUTOFF).all(), "Invisible front loc seating")
    return samples


def check_standoff(distances_mm, base):
    worst = float(np.max(distances_mm))
    require(worst <= 2.5, f"{base} front hairline standoff {worst:.3f} mm")
    return round(worst, 4)


def _contact_gap(tucked, strap, p, faces, attrs, alpha, rays):
    worst = 0
    for y in (-0.003, 0, 0.003):
        origin = GOGGLE_OFFSET + [0, BAND_Y + y, 0]
        wall = _cast(strap, origin, rays)
        starts = origin + 0.195 * rays
        hits = [tucked.ray_cast(o, r, 0.195) for o, r in zip(starts.tolist(), (-rays).tolist(), strict=True)]
        require(all(h[0] is not None for h in hits), "Open strap contact")
        q = np.asarray([h[0] for h in hits])
        idx = faces[[h[2] for h in hits]]
        edges = p[idx[:, 1:]] - p[idx[:, 0:1]]
        delta = q - p[idx[:, 0]]
        bc = np.linalg.solve(edges @ edges.transpose(0, 2, 1), edges @ delta[:, :, None])[:, :, 0]
        weights = np.column_stack((1 - bc.sum(1), bc))
        require(_visible(alpha, attrs, idx, weights).all(), "Transparent gap under webbing")
        gap = wall - (0.195 - np.array([h[3] for h in hits]))
        require(gap.min() >= -2e-6 and gap.max() < 0.00015, "Floating or penetrating strap")
        worst = max(worst, float(gap.max()))
    return round(worst * 1000, 4)


def _clearance(rest, tucked, strap, head, p, faces, attrs, alpha):
    phi = np.deg2rad(np.arange(40, 320.1, 0.5))
    rays = unit(np.stack((np.sin(phi), BAND_SLOPE * np.cos(phi), np.cos(phi)), axis=1))
    gap = _contact_gap(tucked, strap, p, faces, attrs, alpha, rays)
    # A dent follows the band over a continuous arc. Compare a 16 degree
    # moving window to both flanks, allowing individual gaps between curls.
    sample = rays[6:-6:4]
    profiles = [_band_profile(rest, sample, dy * 0.001) for dy in (-27, -16, -5, 0, 5, 16, 27)]
    center = np.max(profiles[2:5], 0)
    require(center[5:-5].min() > 0, "Open band through the temple or nape")
    center = np.maximum(center, _band_profile(head, sample))
    trough = np.minimum(np.maximum(*profiles[:2]), np.maximum(*profiles[-2:])) - center
    depth = np.convolve(trough, np.ones(9) / 9, mode="valid").max()
    require(depth < 0.009, f"Persistent band dent {1000 * depth:.3f} mm")
    return gap


def _project_cards(alpha, attrs, p, cards, protected, reference):
    """Pure NumPy. Keep all Blender operations on the calling thread."""
    perimeter = perimeter_coverage(alpha, attrs, p, cards, protected, reference)
    coverage = hairline_coverage(alpha, attrs, p, cards)
    require(coverage == 1, "Open part after strand alpha clipping")
    return perimeter, coverage


def validate_geometry(doc, style, tier, r, atlas_alpha, *, sweep=False, reference=None, raster=None):
    attrs, faces, targets = read_primitive(doc, "Body_Hair")
    require(tuple(targets) == TUCKS and len(faces) <= BUDGETS[tier], "Bad targets or triangle budget")
    (mesh,) = doc.data["meshes"]
    require(mesh["weights"] == [0, 0], "Hair must start untucked")
    require(mesh["extras"]["clearance"] == r.clearance(), "Missing or stale bind registration")
    require(all(np.isfinite(a).all() for a in (*attrs.values(), *targets.values())), "Nonfinite data")
    head = validate_rig(doc, attrs, style)
    require(abs(head - r.head).max() < 1e-7, "Incorrect bind head")
    p = attrs["POSITION"].astype(float) - head
    uv = attrs["TEXCOORD_0"]
    normal, proxy, tangent = attrs["NORMAL"], attrs["_PROXY_NORMAL"], attrs["TANGENT"]
    for vectors in (normal, proxy, tangent[:, :3]):
        require(abs(np.linalg.norm(vectors, axis=1) - 1).max() < 1e-5, "Non-unit frame")
    require(
        abs((normal * tangent[:, :3]).sum(1)).max() < 1e-5 and np.all(abs(tangent[:, 3]) == 1),
        "Invalid tangents",
    )
    require(np.all((uv > 0) & (uv < 1)), "Unpadded UV")
    lanes = (uv[:, 0] * 6).astype(int)
    require(set(lanes) == set(range(6)) and not np.ptp(lanes[faces], axis=1).any(), "Bad atlas lanes")
    n = len(r.cap)
    roots = uv[:, 1] < 0.008
    tips = uv[:, 1] > 0.992
    require(roots.sum() > 300 and tips.sum() == roots.sum(), "Card rows missing")
    require(abs(p[:n] - r.cap).max() < 1e-6, "Different Scalp_Cap")
    require(abs(proxy[roots] - unit(p[roots] - CENTER)).max() < 2e-5, "Incorrect proxy origin")
    require(abs(proxy[tips] - normal[tips]).max() < 2e-5, "Proxy does not reach the tip frame")
    color = attrs["COLOR_0"]
    require(color.shape == (len(p), 4) and color.min() >= 0 and color.max() <= 1, "Invalid vertex color")
    alpha = color[:, 3]
    rim = (r.growth == 0) & (p[:n, 2] > 0.060)
    require(
        np.ptp(p[:n, 1][rim]) >= 0.007 and alpha[:n][rim].max() == 0 and color[:n, :3][rim].min() >= 0.9,
        "Flat, dark or opaque frontal scalp rim",
    )
    require(
        alpha[roots].max() <= 0.2
        and alpha[:n].min() == 0
        and alpha[:n].max() > 0.98
        and len(np.unique(alpha[:n])) > 8,
        "Missing hairline fade",
    )
    require(
        all(
            abs(m[roots]).max() < 1e-7 and abs(m[:n]).max() < 1e-7 and abs(m).max() > 0.002
            for m in targets.values()
        ),
        "Detached roots or empty tuck",
    )
    require(not np.array_equal(*targets.values()), "Duplicate morphs")
    _strips(faces, len(p))
    protected = mesh["extras"]["layout"].get("protectedStarts")
    require(protected, "No protected boundary cards")
    require(np.all(faces[: len(r.faces)] < n) and np.all(faces[len(r.faces) :] >= n), "Mixed cap and cards")
    cards = faces[len(r.faces) :]
    front = front_attachments(style, p, attrs, protected, atlas_alpha)
    require(all(abs(m[front]).max() < 1e-7 for m in targets.values()), "Moving front attachments")
    if reference is None:
        reference = perimeter_reference([r.geometry[tree] for tree in r.trees.values()])
    projection = (atlas_alpha, attrs, p, cards, protected, reference)
    job = raster.submit(_project_cards, *projection) if raster else None
    seating = {}
    sample = np.vstack((p[:n], p[roots], p[front]))
    for base in BASES:
        fit = HEAD_FITS[base]
        fitted = sample * fit["scale"] + fit["offsetM"]
        q, axis = _nearest(r.physical_heads[base, tier], fitted)
        distance = np.linalg.norm(fitted - q, axis=1) * 1000
        require(((fitted - q) * axis).sum(1).min() > 0, "Buried cap or roots")
        cap = distance[:n]
        root = distance[n : -len(front)]
        lead = distance[-len(front) :]
        require(cap.min() >= 0.4 and cap.max() <= 1.5 and root.max() <= 2.5, f"{base} root clearance")
        seating[base] = {
            "capMm": [round(float(v), 4) for v in (cap.min(), cap.max())],
            "rootMaxMm": round(float(root.max()), 4),
            "frontMaxMm": check_standoff(lead, base),
        }

    def skin_clear(tree):
        for base in BASES:
            require(not tree.overlap(r.trees[base, tier]), f"Intersects {base} head")
            require(not tree.overlap(r.bodies[base, tier]), f"Intersects {base} shoulders")

    shapes = (p, *(p + targets[k] for k in TUCKS))
    aspect = min(_aspect(shape, faces) for shape in shapes)
    rest, hat, goggles = (_tree(shape, faces) for shape in shapes)
    for tree in (rest, hat, goggles):
        skin_clear(tree)
    helmet, strap = r.gear[tier]
    require(not hat.overlap(helmet), "Helmet intersection")
    require(not goggles.overlap(strap), "Goggle intersection")
    gap = _clearance(rest, goggles, strap, r.trees[BASES[0], tier], shapes[2], faces, attrs, atlas_alpha)
    for pose in shapes[1:]:
        require(not tuck_slivers(p, pose, faces).any(), "Sliver during morph interpolation")
    if sweep:
        for target in targets.values():
            # Stationary faces have already passed the rest-pose overlap
            # test. Retain every moving triangle, including pinned corners.
            moving = np.any(target != 0, axis=1)
            active = faces[moving[faces].any(axis=1)]
            index, remap = np.unique(active.ravel(), return_inverse=True)
            start, displacement = p[index], target[index]
            for weight in (0.1, 0.25, 0.5, 0.75, 0.9):
                skin_clear(_tree(start + weight * displacement, remap.reshape(-1, 3)))
    perimeter, coverage = job.result() if job else _project_cards(*projection)
    return {
        "triangles": len(faces),
        "vertices": len(p),
        "joints": len(doc.data["skins"][0]["joints"]),
        "minAltitudeOverEdge": round(aspect, 5),
        "strapMaxGapMm": gap,
        "hairlineCoverage": coverage,
        "perimeter": perimeter,
        "protectedCards": {k: len(v) for k, v in protected.items()},
        "frontSamples": len(front),
        "rootSamples": int(roots.sum()),
        **seating,
    }


def verify_all(library, directory, *, sweep=False):
    """Decode with the runtime Meshopt decoder. Only the main thread uses Blender."""
    paths = {(s, t): directory / f"{s}_{t}.glb" for s in STYLES for t in BUDGETS}
    reference = [
        library / "bases" / base / f"{base.replace('-', '_')}_{tier}.glb"
        for base in BASES
        for tier in BUDGETS
    ]
    reference.append(library / "bases" / BASES[0] / "protagonist_masculine_scalp_cap.glb")
    reference.extend(
        library / "wearables" / item / f"{item.replace('-', '_')}_{tier}.glb"
        for tier in BUDGETS
        for item in ("forehead-goggles", "explorer-helmet")
    )
    docs = _load_batch([*reference, *paths.values()])
    registration = Registration(library, load=docs.__getitem__)
    width, height = GROOM_MAPS["hair_albedo"]
    pixels = ktx_extract_raw_level(directory / "hair_albedo.ktx2", 0)
    alpha = np.frombuffer(pixels, np.uint8).reshape(height, width, 4)[:, :, 3]
    reference = perimeter_reference([registration.geometry[tree] for tree in registration.trees.values()])
    report = {}
    # Overlap alpha rasterization with the physical distance and BVH
    # queries. Join each result (including errors) before accepting a GLB.
    with ThreadPoolExecutor(max_workers=1) as raster:
        for (style, tier), path in paths.items():
            try:
                report[f"{style}_{tier}"] = validate_geometry(
                    docs[path],
                    style,
                    tier,
                    registration,
                    alpha,
                    sweep=sweep,
                    reference=reference,
                    raster=raster,
                )
                if tier == "mobile":
                    require(
                        report[f"{style}_desktop"]["protectedCards"]
                        == report[f"{style}_mobile"]["protectedCards"],
                        "Mobile LOD lost protected cards",
                    )
            except Exception as exc:
                raise ValueError(f"{style} {tier}: {exc}") from exc
    return report
