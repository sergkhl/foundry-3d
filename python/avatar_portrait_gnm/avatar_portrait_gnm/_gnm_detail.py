"""Read-back probes for the studio bust's packed detail streams and maps."""

from __future__ import annotations

import numpy as np
from avatar_rig_kit._portrait import bary, pixels, require, sample
from avatar_rig_kit._tooling import ktx_extract_raw_level
from avatar_rig_kit.cage_baker import verify_linear_uastc_tint_mask
from avatar_rig_kit.hair_card_gen.atlas_baker import ATLAS_LANES, HAIR_CUTOFF, _lanes

from avatar_portrait_gnm._gnm_export import (
    DETAIL_TEXTURES,
    STRAND_BYTES,
    STRAND_COUNTS,
    embedded_strands,
    portrait_appearance,
    studio_hints,
    texture_mips,
)
from avatar_portrait_gnm._gnm_io import DECODED, KTX_DIR, WORK, Frame, cache
from avatar_portrait_gnm.portrait_face import jaw_silhouette_constraints


def check_extras(path, doc):
    """The three GLBs have different indexing. Resolve each independently."""
    found = doc["scenes"][0]["extras"]["foundryTutorBust"]
    expected = studio_hints()
    for field, key in DETAIL_TEXTURES.items():
        i = found["skin"][field]
        require(0 <= i < len(doc["textures"]), "Invalid " + field)
        texture = doc["textures"][i]
        image = doc["images"][texture["extensions"]["KHR_texture_basisu"]["source"]]
        require(texture["name"] == key and image["name"] == key + "_data", "Misbound " + key)
        expected["skin"][field] = i
    batch = expected["microStrands"] = STRAND_COUNTS.copy()
    encoded, source = embedded_strands(path), cache("micro_strands")
    for key, size in STRAND_BYTES.items():
        field = key + "BufferView"
        i = found["microStrands"][field]
        require(0 <= i < len(doc["bufferViews"]), "Invalid " + field)
        stream = getattr(encoded, key)
        require(len(stream) == size and stream == source[key].tobytes(), "Corrupted " + field)
        batch[field] = i
    require(found == expected, "Missing material or strand hints")
    expected_appearance = portrait_appearance()
    root_appearance = doc.get("extras", {}).get("portraitAppearance")
    scene_appearance = doc["scenes"][0].get("extras", {}).get("portraitAppearance")
    if root_appearance is not None:
        require(root_appearance == expected_appearance, "Mismatched root portraitAppearance extras")
    if scene_appearance is not None:
        require(scene_appearance == expected_appearance, "Mismatched scene portraitAppearance extras")
    require(not any("uri" in item for k in ("buffers", "images") for item in doc[k]), "External GLB data")
    return encoded


def strand_metrics(encoded, head):
    """Check orientation, barycentric seating and sidedness after meshopt."""
    from avatar_rig_kit.hair_card_gen.curves_groom import _ATTACHMENT, _POINT

    records = np.frombuffer(encoded.attachments, _ATTACHMENT)
    points = np.frombuffer(encoded.points, _POINT)
    strands = encoded.decode(Frame().world(head.xyz))
    faces = {tuple(face) for shift in range(3) for face in np.roll(head.faces, shift, axis=1)}
    require(all(tuple(r) in faces for r in records["corners"]), "Strand attached to a missing triangle")
    require(len(strands) == 1024 and np.all(records["count"] == 9), "Invalid ribbon population")
    roots = np.linalg.norm(points["xyz"][records["first"]].astype(float), axis=1) * 1000 / 65536
    require(roots.max() < 0.001, "Detached micro-strand")
    result = {"bytes": STRAND_BYTES, "maxRootGapMm": float(roots.max()), "groups": {}}
    for k, name in enumerate(("upperLashes", "lowerLashes", "brows", "hairline", "flyaways")):
        idx = np.flatnonzero(records["kind"] == k)
        group = np.stack([strands[i].points for i in idx])
        left = group[:, 0, 0] > 0
        length = np.linalg.norm(np.diff(group, axis=1), axis=2).sum(1) * 1000
        result["groups"][name] = {
            "standard": int((idx < 256).sum()),
            "ultra": len(idx),
            "left": int(left.sum()),
            "medianLengthMm": float(np.median(length)),
            "rootRadiusMicrometers": float(np.median(points["radius"][records["first"][idx]])),
        }
        if k <= 2:
            require(
                left.sum() * 2 == len(idx) and left[idx < 256].sum() * 8 == len(idx),
                "Unbalanced lash or brow group " + name,
            )
    return result


def _read_level(name, level, h, w):
    rgba = ktx_extract_raw_level(KTX_DIR / (name + ".ktx2"), level, cwd=WORK)
    return np.frombuffer(rgba, np.uint8).reshape(h, w, 4)


def coverage_metrics():
    """Count real ETC1S texels passing the same cutoff as the material."""
    rows = []
    for level in range(6):
        w, h = 2048 >> level, 512 >> level
        alpha = _read_level("hair_blonde_albedo", level, h, w)[..., 3]
        lanes = [alpha[:, lane] for lane in _lanes(w, ATLAS_LANES)]
        counts = [int((lane >= 255 * HAIR_CUTOFF).sum()) for lane in lanes]
        rows.append(
            {
                "level": level,
                "size": [w, h],
                "passing": counts,
                "fraction": [n / lane.size for n, lane in zip(counts, lanes, strict=True)],
                "minAlpha": [int(lane.min()) for lane in lanes],
            }
        )
    fractions = np.array([r["fraction"] for r in rows])
    return {
        "alphaCutoff": HAIR_CUTOFF,
        "levels": rows,
        "opaqueClampedLanes": sum(n >= 255 * HAIR_CUTOFF for n in rows[0]["minAlpha"]),
        "maxCoverageChange": float(abs(fractions - fractions[:1]).max()),
    }


def data_metrics():
    """Compare every decoded channel against its authored, unassociated mip."""
    from PIL import Image

    report = {}
    for key in ("skin_orm_sss", *DETAIL_TEXTURES.values()):
        verify_linear_uastc_tint_mask(KTX_DIR / (key + ".ktx2"), gltf_data=True)
        path = WORK / (key + ".png")
        with Image.open(path) as image:
            base = np.array(image)
        error, means = [], []
        for level, expected in enumerate((base, *texture_mips(path))):
            actual = _read_level(key, level, *expected.shape[:2])
            error.append(abs(actual.astype(float) - expected).mean((0, 1)))
            means.append(actual.mean((0, 1)))
            if key == "skin_micro_pores" and level == 0:
                x, y, visible, spread = actual.reshape(-1, 4).astype(float).T
                slope = np.hypot(x - 127.5, y - 127.5)
                report["pores"] = {
                    "cavityVarianceCorrelation": float(np.corrcoef(255 - visible, spread)[0, 1]),
                    "slopeVarianceCorrelation": float(np.corrcoef(slope, spread)[0, 1]),
                }
        limit = {"skin_orm_sss": 4, "skin_wrinkles": 1, "skin_micro_pores": 8}[key]
        require(np.max(error) < limit, "Excess channel error in " + key)
        report[key] = {
            "linearUastcRgba": True,
            "levels": len(error),
            "maxMipMeanAbsoluteError8": np.max(error, axis=0).tolist(),
        }
        if key == "skin_orm_sss":
            report[key]["meanRoughness"] = (np.array(means)[:, 1] / 255).tolist()
    return report


def wrinkle_metrics(head):
    """Map the strong decoded creases back onto the final split skin."""
    from PIL import Image

    with Image.open(DECODED / "skin_wrinkles.png") as im:
        tile = np.array(im.convert("RGBA"), float) / 255
    # Measure total slope after compression as well as the location of
    # the creases. A few high texels alone can pass the placement check.
    slope = np.hypot(*np.gradient(tile, axis=(0, 1))).sum(axis=(0, 1))
    local = Frame().local(head.xyz) * 1000
    samples = []
    for v, u, i, w in pixels(head.uv[head.faces] * 512 - 0.5, 512, 512):
        pos = bary(local[head.faces[i]], w)
        signals = sample(tile, (np.c_[u, v] + 0.5) / 4 - 0.5)
        samples.append(np.column_stack([pos, signals]))
    probes = np.vstack(samples)
    result = {}
    for j, (name, x_range, y_range) in enumerate(
        (
            ("nasolabial", (15, 31), (-70, -40)),
            ("glabella", (0, 9), (12, 29)),
            ("forehead", (6, 28), (33, 58)),
            ("crowsFeet", (48, 66), (-13, 8)),
        )
    ):
        xy = probes[probes[:, 3 + j] > 0.32, :2]
        left = int((xy[:, 0] > 0).sum())
        require(left > 0 and left < len(xy), "Missing bilateral crease " + name)
        x = float(np.median(abs(xy[:, 0])))
        y = float(np.median(xy[:, 1]))
        result[name] = {
            "samples": len(xy),
            "left": left,
            "integratedGradient": float(slope[j]),
            "medianAbsXMm": x,
            "medianYMm": y,
            "insideRegion": x_range[0] < x < x_range[1] and y_range[0] < y < y_range[1],
        }
    return result


def jaw_metrics(h, head):
    """Measure true shipping edges entirely inside the mandibular selection."""
    source = head.source
    _, priority = jaw_silhouette_constraints(h.xyz[source], h.g["skin_exterior"][source])
    edges = head.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = edges[(priority[edges] > 0).all(1)].T
    length = np.linalg.norm(head.xyz[a] - head.xyz[b], axis=1) * 1000
    return {
        "edges": len(length),
        "medianMm": float(np.median(length)),
        "p95Mm": float(np.percentile(length, 95)),
        "maxMm": float(length.max()),
    }


def crown_silhouette(parts):
    """Depth of a midline valley below both flanking crests, in mm.

    Rasterize the packed cards at five samples per mm. Include both the
    decoded atlas and vertex opacity so a transparent bridge cannot hide
    a cleft. The median in each 1 mm bin ignores isolated flyaways.
    """
    from PIL import Image

    with Image.open(DECODED / "hair_blonde_albedo.png") as image:
        alpha = np.array(image.getchannel("A"), float) / 255
    frame = Frame()
    result = {}
    for yaw in (-25, 0, 25):
        angle = np.deg2rad(yaw)
        top = np.full(81 * 5, -np.inf)
        for card in parts.values():
            if not card.material.startswith("Hair"):
                continue
            x, y, z = (frame.local(card.xyz) * 1000).T
            horizontal = np.cos(angle) * x + np.sin(angle) * (z + 63)
            xy = np.c_[horizontal * 5 + 202, (150 - y) * 5]
            faces = card.faces[(y[card.faces] >= 96).any(1)]
            for v, u, i, w in pixels(xy[faces], len(top), 271):
                tri = faces[i]
                uv = bary(card.uv[tri], w)
                opacity = sample(alpha, uv * alpha.shape[::-1] - 0.5)
                if card.color is not None:
                    opacity *= (card.color[tri, 3] * w).sum(1)
                visible = opacity >= HAIR_CUTOFF
                np.maximum.at(top, u[visible], 150 - v[visible] / 5)
        heights = np.median(top.reshape(-1, 5), axis=1)
        require(np.isfinite(heights).all(), "Missing coverage across the crown")
        left = np.maximum.accumulate(heights)
        right = np.maximum.accumulate(heights[::-1])[::-1]
        dip = np.minimum(left, right) - heights
        result[str(yaw)] = {
            "crestHeightMm": float(heights.max()),
            "cleftDepthMm": round(float(dip[24:57].max()), 1),
        }
    return result


def ear_visibility(h, parts):
    """Measure ear exposure from the front under the authored MASK cutoff."""
    import trimesh
    from PIL import Image

    frame = Frame()
    face = parts["Head"]
    head = trimesh.Trimesh(frame.local(face.xyz), face.faces, process=False)
    valid = h.g["ears"][face.source][face.faces].all(1) & (head.face_normals[:, 2] > 0)
    ids = np.flatnonzero(valid)
    # One centroid per equal-area subtriangle. Reject samples occluded by
    # the cheek or pinna before comparing with material-tested hair.
    weights = np.vstack((np.eye(3) * 0.5 + 1 / 6, np.full(3, 1 / 3)))
    p = (weights @ head.triangles[ids]).reshape(-1, 3) + [0, 0, 1e-6]
    d = np.broadcast_to([0.0, 0.0, 1.0], p.shape)
    area = np.repeat(head.area_faces[ids] * head.face_normals[ids, 2], 4) * 250000
    area[head.ray.intersects_any(p, d)] = 0
    with Image.open(DECODED / "hair_blonde_albedo.png") as image:
        alpha = np.array(image.getchannel("A"), float) / 255
    masked = np.zeros(len(p), bool)
    for card in parts.values():
        if not card.material.startswith("Hair"):
            continue
        obj = trimesh.Trimesh(frame.local(card.xyz), card.faces, process=False)
        q, i, j = obj.ray.intersects_location(p, d)
        if not len(q):
            continue
        weights = trimesh.triangles.points_to_barycentric(obj.triangles[j], q)
        uv = bary(card.uv[card.faces[j]], weights)
        opacity = sample(alpha, uv * alpha.shape[::-1] - 0.5)
        if card.color is not None:
            opacity *= (card.color[card.faces[j], 3] * weights).sum(1)
        masked[i[opacity >= HAIR_CUTOFF]] = True
    result = {}
    for side, sign in (("left", 1), ("right", -1)):
        total = area[p[:, 0] * sign > 0].sum()
        require(total > 0, "Missing projected ear " + side)
        exposed = area[(p[:, 0] * sign > 0) & ~masked].sum()
        result[side] = {
            "beforeHairMm2": float(total),
            "exposedMm2": float(exposed),
            "fraction": float(exposed / total),
        }
    return result


def _boundary(part):
    """Weld position duplicates and keep the directed boundary half-edges."""
    xyz, remap = np.unique(part.xyz, axis=0, return_inverse=True)
    f = remap.reshape(-1)[part.faces]
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, first, count = np.unique(np.sort(directed, axis=1), axis=0, return_index=True, return_counts=True)
    # At neutral, opposed upper and lower lip edges intentionally coincide.
    if part.name != "Head":
        require(
            count.max() == 2 and len(np.unique(directed, axis=0)) == len(directed),
            "Non-manifold or miswound fabric or neck",
        )
    return {(tuple(xyz[i]), tuple(xyz[j])) for i, j in directed[first[count == 1]]}


def garment_metrics(parts):
    """Audit both sides of the turned hem and the closed, recessed base."""
    from PIL import Image

    neck, hem, body = (parts[k] for k in ("Neck", "Collar", "Body_Bust"))
    require((hem.material, body.material) == ("StudioHem", "StudioCrepe"), "Unexpected studio top")
    require(all(p.morph is None for p in (neck, hem, body)), "Morphing garment")

    def join(a, b):
        left, right = ({tuple(v): i for i, v in enumerate(p.xyz)} for p in (a, b))
        common = sorted(left.keys() & right.keys())
        require(len(common) > 0, "Disconnected neckline")
        for key in a.weights.keys() | b.weights.keys():
            aw = np.broadcast_to(a.weights.get(key, 0), len(a.xyz))
            bw = np.broadcast_to(b.weights.get(key, 0), len(b.xyz))
            require(all(aw[left[v]] == bw[right[v]] for v in common), "Unequal seam influences")
        return Frame().local(np.asarray(common)) * 1000

    opening = join(neck, hem)
    edge = join(hem, body)
    # A partial ring can still have many matching vertices. Every open
    # half-edge has to meet its opposite on the neighboring primitive.
    head_rim, throat, binding, shell = map(_boundary, (parts["Head"], neck, hem, body))
    paired = {(b, a) for a, b in binding}
    skin_join = throat & {(b, a) for a, b in head_rim}
    require(len(skin_join) > 0 and throat == skin_join | (throat & paired), "Open neck seam")
    require(paired == (throat & paired) | shell, "Broken binding or open garment base")
    require(len(throat & paired) == len(opening) and len(shell) == len(edge), "Partial turned hem")
    p = Frame().local(body.xyz) * 1000
    cap = body.faces[(body.faces == len(p) - 1).any(1)]
    with Image.open(DECODED / "studio_crepe.png") as tex:
        rgb = np.array(tex.convert("RGB")).mean((0, 1))
    return {
        "openingWidthMm": float(np.ptp(opening[:, 0])),
        "openingDropMm": float(np.ptp(opening[:, 1])),
        "shoulderWidthMm": float(np.ptp(p[:, 0])),
        "neckHemJoin": len(opening),
        "hemBodyJoin": len(edge),
        "pairedHeadNeckEdges": len(skin_join),
        "pairedHemEdges": len(binding),
        "flatCapTriangles": len(cap),
        "capHeightVariationMm": float(np.ptp(p[cap, 1])),
        "capRecessMm": float(np.mean(p[cap, 1]) - p[:, 1].min()),
        "meanCrepeSrgb": rgb.tolist(),
    }
