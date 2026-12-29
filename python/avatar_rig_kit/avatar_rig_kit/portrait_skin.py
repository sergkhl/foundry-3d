"""Linear-light multi-view portrait projection and skin texture baking.

Texture arrays are top-left origin, with independent linear data channels.
The CLI owns all source paths and output file I/O.
"""

from __future__ import annotations

import numpy as np

from avatar_rig_kit._face3d import ARKIT_NAMES as CHANNELS
from avatar_rig_kit._gnm_lips import ORAL_CENTER, ORAL_LINING_RECT, WET_RADII
from avatar_rig_kit._portrait import (
    OrthographicCamera,
    anchors,
    area_resize,
    bary,
    blur,
    depth_buffer,
    linear_to_srgb,
    mix,
    normals,
    pixels,
    rgb8,
    sample,
    silhouette_mask,
    smooth,
    srgb_to_linear,
    tangents,
    unit,
)
from avatar_rig_kit._wearable_geometry import TriangleIndex, dot, triangles, vertices
from avatar_rig_kit.portrait_face import (
    concha_weight,
    face_normals,
    feature_loops,
    lash_loops,
    lip_margin,
    nostril_pockets,
)

__all__ = [
    "exposure_gain",
    "micro_pore_tile",
    "project_skin",
    "projected_samples",
    "raycast_thickness_mm",
    "roughness_variance_mipmaps",
    "runtime_skin",
    "runtime_uv",
    "skin_maps",
    "skin_sources",
    "thickness_channel",
    "wrinkle_normal_roughness",
    "wrinkle_tile",
]


def _opposite_surface(index, triangles, origin, direction, limit):
    """Return first inward hits. Short segments bound the candidate triangle lists."""
    lengths = np.full(len(origin), limit)
    for start, end in zip((0, 0.012, 0.040, 0.080), (0.012, 0.040, 0.080, limit), strict=True):
        if start >= limit:
            break
        ids = np.flatnonzero(lengths == limit)
        if not len(ids):
            break
        a = origin[ids] + start * direction[ids]
        b = origin[ids] + min(limit, end) * direction[ids]
        for ray, face in index.pairs(np.minimum(a, b) - 1e-10, np.maximum(a, b) + 1e-10):
            j = ids[ray]
            # Double-sided Moller-Trumbore, allowing hits on a shared edge.
            # Reject the departure surface, including coincident UV copies.
            v, s, t = triangles[face].transpose(1, 0, 2)
            s, t = s - v, t - v
            p = np.cross(direction[j], t)
            det = dot(s, p)
            inv = np.divide(1, det, out=np.zeros_like(det), where=abs(det) > 1e-14)
            r = origin[j] - v
            q = np.cross(r, s)
            u, w = dot(r, p) * inv, dot(direction[j], q) * inv
            d = dot(t, q) * inv
            hit = (u >= -1e-8) & (w >= -1e-8) & (u + w <= 1.00000001)
            hit &= (d > 0.00001) & (d <= end + 1e-10)
            np.minimum.at(lengths, j[hit], d[hit])
    return lengths


def raycast_thickness_mm(positions, faces, vertex_normals=None, *, max_mm=120.0, cone_degrees=12.0):
    """Measure tissue depth in mm on a neutral, outward-wound skin mesh in meters.

    Cast along the inward normal and four nearby directions. Project oblique
    hits onto the normal before taking the median. Set cone_degrees to zero
    for the exact normal ray. Open boundaries, misses and unused vertices
    receive max_mm, so holes do not become false high-transmission islands.
    """
    xyz = vertices(positions, "positions")
    faces = triangles(faces, "faces", len(xyz))
    if not np.isfinite(max_mm) or max_mm <= 0 or not 0 <= cone_degrees < 90:
        raise ValueError("Expected a positive finite depth and cone angle in [0, 90)")
    n = normals(xyz, faces) if vertex_normals is None else vertices(vertex_normals, "vertex_normals")
    if n.shape != xyz.shape:
        raise ValueError("Expected one vertex normal per position")
    ids = np.unique(faces)
    ids = ids[np.linalg.norm(n[ids], axis=1) > 1e-12]
    back = -unit(n[ids])
    rays = [back]
    if cone_degrees:
        side = unit(np.cross(back, np.eye(3)[np.argmin(abs(back), axis=1)]))
        up = np.cross(side, back)
        slope = np.tan(np.deg2rad(cone_degrees))
        rays.extend(unit(back + slope * axis) for axis in (side, -side, up, -up))
    surface = xyz[faces]
    index = TriangleIndex(surface)
    hits = []
    limit = max_mm * 0.001
    for ray in rays:
        distance = _opposite_surface(index, surface, xyz[ids], ray, limit)
        hits.append(np.where(distance < limit, distance * dot(ray, back), limit))
    result = np.full(len(xyz), max_mm, dtype=np.float32)
    result[ids] = 1000 * np.median(hits, axis=0)
    return result


def thickness_channel(thickness_mm, thin_regions=0.0):
    """Encode inverse optical thickness in skin_orm_sss.B (larger means thinner).

    The measured distance always controls attenuation. Thin anatomical regions
    only lengthen the falloff slightly, so a long ray stays dark everywhere.
    """
    d = np.asarray(thickness_mm)
    if not np.isfinite(d).all() or np.any(d < 0) or not np.isfinite(thin_regions).all():
        raise ValueError("Expected nonnegative finite thickness and finite region weights")
    optical_depth = d / (11.0 + 6.0 * np.clip(thin_regions, 0, 1))
    return np.exp(-optical_depth)


def _tissue_depth(h, p, normal):
    """Supplement back-normal measurements where thin tissue turns a corner.

    Normal rays on a folded helix or alar wing can pass directly into the
    head. Probe a wider hemisphere there. Use the sixth shortest actual
    path out of 37 (third at the rolled lip), rejecting grazing outliers.
    A miss never contributes a short path, even at the open neck boundary.
    """
    faces = h.faces[h.skin]
    depth = raycast_thickness_mm(p, faces, normal, max_mm=250)
    lip = h.g["upper_lip"] | h.g["lower_lip"]
    x, y, z = h.xyz.T * 1000
    ala = h.g["nose_region"] & (abs(x) > 5) & (y < 272) & (z > 120)
    ids = np.flatnonzero(h.g["ears"] | ala | lip)
    surface = p[faces]
    index = TriangleIndex(surface)
    back = -normal[ids]
    side = unit(np.cross(back, np.eye(3)[np.argmin(abs(back), axis=1)]))
    up = np.cross(side, back)
    paths = []
    for degrees in (0, 25, 45, 65):
        for phi in np.linspace(0, 2 * np.pi, 12 if degrees else 1, endpoint=False):
            tangent = np.cos(phi) * side + np.sin(phi) * up
            ray = unit(back + np.tan(np.deg2rad(degrees)) * tangent)
            paths.append(_opposite_surface(index, surface, p[ids], ray, 0.250))
    ordered = np.sort(np.stack(paths), axis=0)
    # Above the fold, wide rays from the convex tip can graze the pocket
    # and indicate thin tissue where the normal rays traverse solid nose.
    # Return to the normal cone over the top of the ala, keeping the full
    # hemisphere under the rim and on the ears and lips.
    upper = smooth(264, 267.5, y[ids]) * np.maximum(
        smooth(-0.35, 0.1, normal[ids, 1]), smooth(138, 142, z[ids])
    )
    folded = 1000 * np.where(lip[ids], ordered[2], ordered[5])
    depth[ids] = mix(folded, depth[ids], ala[ids] * upper)
    return depth


def exposure_gain(reference, other, overlap):
    """Robust per-channel gain from corresponding, visible linear RGB samples."""
    ref, src = np.asarray(reference), np.asarray(other)
    mask = np.asarray(overlap, dtype=bool)
    if ref.shape != src.shape or ref.shape != (*mask.shape, 3):
        raise ValueError("Expected corresponding linear RGB samples and one overlap mask")
    good = mask & ((ref > 0.01) & (src > 0.01) & (ref < 0.98) & (src < 0.98)).all(-1)
    if not good.any():
        return np.ones(3)
    # A median log ratio resists small local shadows and isolated glints.
    stops = np.median(np.log2(ref[good] / src[good]), axis=0)
    return np.exp2(stops.clip(-1, 1))


def skin_sources(photos):
    """Mask lashes and sclera first, so an animated eyelid carries skin."""
    import cv2

    sources = []
    for view, image in enumerate(photos):
        y, x = np.mgrid[:1024, :768]
        alpha = cv2.distanceTransform(silhouette_mask(image).astype(np.uint8), cv2.DIST_L2, 5)
        alpha = smooth(1.0, 7.0, alpha)
        eye = np.zeros(alpha.shape, np.uint8)
        if not view:
            for cx, angle in ((252, 3), (508, -3)):
                cv2.ellipse(eye, (cx, 438), (69, 38), angle, 0, 360, 255, -1)
                box = (abs(x - cx) < 80) & (abs(y - 435) < 41)
                eye[box & ((image[..., 0] < 137) | (np.ptp(image, axis=2) < 23))] = 255
            line = np.interp(
                x,
                [0, 108, 138, 156, 180, 204, 246, 280, 330, 380, 427, 464, 520, 553, 580, 601, 624, 650, 768],
                [
                    402,
                    393,
                    346,
                    300,
                    218,
                    191,
                    156,
                    140,
                    130,
                    126,
                    122,
                    136,
                    165,
                    191,
                    216,
                    270,
                    354,
                    390,
                    398,
                ],
            )
            alpha *= smooth(-3, 24, y - line)
        else:
            cv2.ellipse(eye, (540, 439), (77, 37), -5, 0, 360, 255, -1)
            eye[(x > 470) & (x < 620) & (abs(y - 433) < 43) & (image[..., 0] < 113)] = 255
            # The visible ear interrupts the hairline. Keep it available as
            # a separate island of photographic detail.
            line = np.interp(
                y,
                [100, 150, 175, 210, 240, 310, 357, 399, 443, 505, 585, 660, 720, 800, 880, 950, 1000, 1024],
                [642, 488, 427, 388, 360, 353, 331, 305, 295, 215, 183, 166, 144, 115, 104, 87, 194, 228],
            )
            ear = smooth(1.15, 0.83, ((x - 215) / 102) ** 2 + ((y - 502) / 122) ** 2)
            alpha *= np.maximum(smooth(-6, 19, x - line), ear)
        eye = cv2.dilate(eye, np.ones((4, 4), np.uint8))
        cleaned = cv2.inpaint(image, eye, 6, cv2.INPAINT_NS)
        blend = blur(eye.astype(np.float32) / 255.0, 1.3)[..., None]
        src = mix(srgb_to_linear(image), srgb_to_linear(cleaned), blend)
        # The inpaint boundary can retain the dark lateral lash shadow
        # even after removing the fibers. Feather the low frequencies only
        # within the reconstructed margins. Keep the original cheek texture.
        halo = blur(eye.astype(np.float32) / 255.0, 6.0)[..., None]
        low = blur(src, 12.0)
        src = mix(src, low, 0.68 * halo)
        # Suppress the broad exposure ramp but retain pores, freckles and
        # local anatomical pigmentation. Directional transport is inverted
        # per texel below using the fitted surface normal.
        src_lum = src @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        # Remove only the positive, near-white residual. Dark freckles and
        # the chromatic differences across the vermilion remain in albedo.
        glint = smooth(0.55, 0.95, src_lum) * (src_lum - blur(src_lum, 2.0)).clip(0)
        src -= (0.8 * glint)[..., None]
        base = blur(src_lum, 25)
        src *= (0.423 / base.clip(0.147, 0.687))[..., None] ** 0.35
        if view:
            # Remove directional shadow and stray pigment at the nape. The
            # rear hair partially covers this strip in the source, so use a
            # color-matched low band and keep its photographic high band.
            nape = smooth(590, 700, y) * smooth(260, 150, x)
            local = blur(src, 9.0)
            src += (srgb_to_linear([183, 151, 132]) - local) * (nape * 0.84)[..., None]
        sources.append((src, alpha))
    return sources


def projected_samples(cam, xyz, n, depth, src):
    """Return delighted RGB and a column of visibility weights for one camera.

    The source is a pair of linear RGB and confidence arrays. Both share
    the camera's depth grid. Positions and depths are in meters.
    """
    delta = np.broadcast_to(-cam.R[2], xyz.shape) if isinstance(cam, OrthographicCamera) else cam.origin - xyz
    cos = np.sum(n * unit(delta), axis=1).clip(0, 1)
    xy = cam.project(xyz)
    pix = sample(src[0], xy)
    alpha = sample(src[1], xy)
    z = cam.camera(xyz)[:, 2]
    delta_z = z - sample(depth, xy)
    alpha *= smooth(0.003, 0.00025, delta_z)
    height, width = depth.shape
    alpha *= (xy[:, 0] > 0) & (xy[:, 0] < width - 1) & (xy[:, 1] > 0) & (xy[:, 1] < height - 1)
    w = (alpha * cos**4)[:, None]
    # Soft hemispherical key plus frontal fill. The coefficient excludes
    # high frequencies so freckles are not treated as shadow.
    up = n @ -cam.R[1]
    irradiance = 0.64 + 0.23 * cos + 0.13 * np.maximum(0, up * 0.68 + cos * 0.73)
    pix *= (1.11 / np.maximum(0.72, irradiance) ** 1.48)[:, None]
    return pix, w


def clean_fill(color, valid, skin):
    """Multiscale diffusion in UV space with fixed Dirichlet observations."""
    import cv2

    missing = (valid < 0.003) & skin
    blend = smooth(0.002, 0.035, valid)[..., None]
    base = srgb_to_linear(np.array([209, 173, 151], np.float32))
    obs = np.where(skin[..., None], blend, 0)
    levels, layer = [], np.dstack((color * obs, obs))
    for _ in range(8):
        levels.append(layer)
        layer = cv2.pyrDown(layer)
    out = np.full(layer.shape[:2] + (3,), base, dtype=np.float32)
    for layer in reversed(levels):
        prev = cv2.pyrUp(out, dstsize=layer.shape[1::-1])
        cov = layer[..., 3:]
        interp = layer[..., :3] / np.maximum(cov, 0.0001)
        out = mix(prev, interp, smooth(0.02, 0.92, cov))
        diffused = blur(out, 1.25)
        out = mix(diffused, out, smooth(0, 0.35, cov))
    # Boundary colors can be darker than the neck or back of the cranium.
    # Relax that continuation gently over 42 texels and match the pore band.
    distance = cv2.distanceTransform(missing.astype(np.uint8), cv2.DIST_L2, 5)
    out = mix(out, base, smooth(0, 42, distance)[..., None])
    rng = np.random.default_rng(347)
    detail = rng.standard_normal(out.shape[:2], dtype=np.float32)
    detail = blur(detail, 0.7) - blur(detail, 2.1)
    high = (color[..., 1] - blur(color[..., 1], 1.4))[valid > 0.45]
    scale = np.std(high) if high.size else 0
    out[missing] += (detail[missing] * (scale / np.std(detail)))[:, None]
    return out


def pad_chart(image, coverage, neutral, gutter=12):
    """Nearest edge extension, preserving the independent alpha channel."""
    import cv2

    v = (~coverage).astype(np.uint8)
    dist, nearest = cv2.distanceTransformWithLabels(v, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    pad = (~coverage) & (dist <= gutter)
    image[pad] = image[coverage][nearest[pad] - 1]
    image[dist > gutter] = neutral


def face_channels(h, p, cams, photos, size, normal, thickness):
    """Project the full-resolution sculpt onto the original skin chart."""
    f = h.faces[h.skin]
    uv = h.uv[h.skin].astype(float)
    depth_mm = np.zeros((size, size), np.float32)
    mask = np.zeros((size, size), bool)
    valid = np.zeros((size, size), np.float32)
    atlas = np.zeros((size, size, 3), np.float32)
    zones = np.zeros((size, size, 10), np.float32)
    sources = skin_sources(photos)
    images = []
    for cam in cams:
        z = depth_buffer(cam, p, f)
        images.append(np.where(np.isfinite(z), z, 8.0).astype(np.float32))
    g = h.g
    # Estimate a robust color correction on shared 3D locations seen in both
    # cameras. Exclude the highly reflective or occluded lips and eye rims.
    shared = g["skin_exterior"] & g["hockey_mask"] & ~g["upper_lip"] & ~g["lower_lip"]
    # The aperture changes which samples are visible in profile. Keep
    # its moving occlusion boundary out of the global exposure estimate.
    orbit = g["left_orbital_region"] | g["right_orbital_region"]
    shared &= ~orbit
    (a, wa), (b, wb) = (
        projected_samples(cam, p[shared], normal[shared], depth, src)
        for cam, depth, src in zip(cams, images, sources, strict=True)
    )
    gain = exposure_gain(a, b, np.minimum(wa, wb)[:, 0] > 0.05)
    sources[1][0][:] *= gain
    groups = np.column_stack(
        [
            g["upper_lip"] | g["lower_lip"],
            g["ears"],
            g["mouth_sock"],
            orbit,
            g["hockey_mask"],
            g["eye_sockets"],
            g["nose_region"],
        ]
    ).astype(np.float32)
    total = np.zeros(3)
    for y, x, i, w in pixels(uv * size - 0.5, size, size):
        v = f[i]
        xyz = bary(p[v], w)
        n = unit(bary(normal[v], w))
        mirrored = h.mirror[v]
        opposite = bary(p[mirrored], w)
        n_mirror = unit(bary(normal[mirrored], w))
        a, wa = projected_samples(cams[0], xyz, n, images[0], sources[0])
        b, wb = projected_samples(cams[1], xyz, n, images[1], sources[1])
        c, wc = projected_samples(cams[1], opposite, n_mirror, images[1], sources[1])
        side = smooth(-0.004, 0.004, xyz[:, 0:1])
        wb *= 1 - side
        wc *= side
        denom = wa + wb + wc
        weights = np.column_stack((wa, wb, wc)) / np.maximum(denom, 1e-9)
        total += weights[denom[:, 0] > 0.01].sum(0)
        color = (a * wa + b * wb + c * wc) / np.maximum(denom, 1e-9)
        valid[y, x] = denom[:, 0]
        atlas[y, x] = color
        mask[y, x] = True
        zones[y, x, :3] = 1000 * bary(h.xyz[v], w)
        zones[y, x, 3:] = bary(groups[v], w)
        depth_mm[y, x] = np.sum(thickness[v] * w, axis=-1)
    if total.sum() == 0:
        raise ValueError("No visible skin in the calibrated views")
    stats = {
        "profileGainLinear": gain.tolist(),
        "frontRightMirrorMix": (total / total.sum()).tolist(),
        "visibleTexels": int(np.sum(valid >= 0.003)),
        "skinTexels": int(mask.sum()),
    }
    rgb = linear_to_srgb(clean_fill(atlas, valid, mask))
    return {"rgb": rgb, "zones": zones, "coverage": mask, "thickness_mm": depth_mm}, stats


def sculpt_detail(h, fine, size, part):
    """Tangent-frame correction from reduced smooth normals to the 17.8k sculpt."""
    tex = np.zeros((size, size, 3), np.float32)
    f = h.faces[h.skin]
    for y, x, i, w in pixels(h.uv[h.skin].astype(float) * size - 0.5, size, size):
        tex[y, x] = bary(fine[f[i]], w)
    result = np.zeros((size, size, 2), np.float32)
    tangent = tangents(part)
    for y, x, i, w in pixels(part.uv[part.faces] * size - 0.5, size, size):
        ids = part.faces[i]
        n = unit(bary(part.normal[ids], w))
        t = unit(bary(tangent[ids, :3], w))
        b = np.cross(n, t) * tangent[ids[:, 0], 3:4]
        err = tex[y, x] - n
        result[y, x] = np.column_stack(((t * err).sum(1), (b * err).sum(1))).clip(-0.35, 0.35)
    return result


def project_skin(h, p, part, cameras, photos, *, size=2048):
    """Project two calibrated 768 x 1024 RGB views onto the fitted neutral sculpt.

    Returns in-memory fields for skin_maps and a small projection QA record.
    Ray distances and the tangent correction use the same smooth sculpt normals.
    """
    if len(cameras) != 2 or len(photos) != 2 or any(x.shape != (1024, 768, 3) for x in photos):
        raise ValueError("Expected a calibrated front and profile pair at 768 x 1024")
    normal = face_normals(h, p)
    thickness = _tissue_depth(h, p, normal)
    fields, stats = face_channels(h, p, cameras, photos, size, normal, thickness)
    fields["macro"] = sculpt_detail(h, normal, size, part)
    fields["vertex_depth_mm"] = thickness
    stats["tissueRays"] = {"base": 5, "foldedRegions": 37, "missMm": 250}
    stats["thicknessMmP10P50P90"] = np.percentile(
        thickness[np.unique(h.faces[h.skin])], [10, 50, 90]
    ).tolist()
    return fields, stats


def pores(rng, size=256):
    """Periodic depressions with a slightly raised rim in a shared height field."""
    sparse = np.zeros((size, size), np.float32)
    count = size**2 // 14
    sparse.flat[rng.integers(0, size**2, count)] = -rng.uniform(0.55, 1, count)

    def gaussian(sigma):
        offsets = np.arange(-round(4 * sigma), round(4 * sigma) + 1)
        weights = np.exp(-0.5 * (offsets / sigma) ** 2)
        weights = (weights / weights.sum()).astype(np.float32)
        field = sparse
        for axis in (0, 1):
            field = sum(w * np.roll(field, i, axis) for i, w in zip(offsets, weights, strict=True))
        return field

    height = gaussian(0.59) - gaussian(1.42)
    return height / height.std()


def micro_pore_tile(size=128, *, seed=9474):
    """Linear RGBA8 detail. RG is tangent normal XY, B cavity, A slope variance."""
    if size not in (128, 256):
        raise ValueError("Expected a 128 or 256 pixel micro-pore tile")
    h = pores(np.random.default_rng(seed), size)
    # Wrap the derivative too, so there is no tangent seam on repetition.
    dx, dy = (0.065 * (np.roll(h, -1, a) - np.roll(h, 1, a)) for a in (1, 0))
    n = unit(np.dstack((-dx, -dy, np.ones_like(h))))
    # The shallow rims still reflect the studio. Concentrate the occlusion
    # at the centers of the deepest depressions instead of peppering every
    # negative sample with an equally dark spot.
    cavity = np.clip(-h * 0.18, 0, 1) ** 2.55
    variance = np.clip(3 * (dx**2 + dy**2) + 0.26 * np.clip(-h * 0.28, 0, 1) + 0.14 * cavity, 0, 1)
    # B is the ambient visibility multiplier read by RealisticSkinMaterial.
    return rgb8(255 * np.dstack((0.5 + 0.5 * n[..., :2], 1 - cavity, variance)))


def _normalized_map(image, channels):
    values = np.asarray(image)
    if values.ndim != 3 or values.shape[2] != channels or min(values.shape[:2]) < 1:
        raise ValueError(f"Expected a nonempty H x W x {channels} texture")
    if values.dtype == np.uint8:
        return values.astype(np.float32) / 255
    if values.dtype.kind != "f" or not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("Expected uint8 or normalized floating point data")
    return values.astype(np.result_type(values.dtype, np.float32), copy=False)


def roughness_variance_mipmaps(orm_sss, normal, *, levels=None):
    """Filter four linear data channels and preserve unresolved normal variance.

    Inputs are encoded [0, 1] or uint8. The tangent normal map can have a
    higher resolution than the ORM. Use E[r^4] for GGX slope width and add
    the squared normal spread 1 - |E[N]|^2 once at each LOD. Keeping the
    raw moments separate prevents repeated roughening. Return the untouched
    base followed by at most levels reductions, or all levels down to 1x1.
    """
    src = np.asarray(orm_sss)
    data = _normalized_map(src, 4).copy()
    height, width = data.shape[:2]
    if levels is not None and (not isinstance(levels, (int, np.integer)) or levels < 0):
        raise ValueError("Expected nonnegative levels or None")
    n = _normalized_map(normal, 3) * 2 - 1
    if np.any(np.linalg.norm(n, axis=2) < 1e-6):
        raise ValueError("Expected nonzero tangent normals")
    moment = area_resize(unit(n), height, width)
    data[..., 1] **= 4
    result = [src.copy()]
    while max(height, width) > 1 and (levels is None or len(result) <= levels):
        height, width = max(1, height // 2), max(1, width // 2)
        data = area_resize(data, height, width)
        moment = area_resize(moment, height, width)
        variance = 1 - np.sum(moment**2, axis=2)
        variance[variance < 1e-6] = 0
        mip = data.copy()
        mip[..., 1] = (data[..., 1] + variance).clip(0, 1) ** 0.25
        result.append(rgb8(255 * mip) if src.dtype == np.uint8 else mip.astype(src.dtype))
    return tuple(result)


def wrinkle_tile():
    """Crease centerlines in texels on GNM v4's *runtime* skin chart.

    Traced from the fitted alar recess to the commissure, the inner brows,
    the frontal eminences and the lateral canthi. The face occupies only
    the central 40 texels of this chart. V includes the chart_v remap.
    """
    y, x = np.mgrid[:128, :128] + 0.5
    side = abs(x - 64)

    def ridge(d, width=0.53):
        # A sub-texel centerline loses most of its peak to the first
        # bilinear sample. Broaden the floor but retain steep side slopes.
        return np.minimum(1.0, 1.52 * np.exp(-0.5 * (d / width) ** 2))

    arc = np.interp(y, [62, 64, 65.5, 69, 72, 76, 79], [4.5, 5.6, 6.55, 7.0, 7.55, 7.8, 7.93])
    smile = ridge(side - arc, 0.69) * smooth(61.5, 64.5, y) * smooth(79.5, 74, y)
    frown = ridge(side - 1.27 - 0.024 * (y - 42) ** 2, 0.52)
    frown *= smooth(35.5, 38.5, y) * smooth(45.5, 42.5, y)
    arch = y - 0.014 * side**2 - 0.25 * np.sin(0.72 * x)
    forehead = sum(ridge(arch - line) for line in (27.4, 30.65, 33.55))
    forehead *= smooth(11.6, 6.8, side)
    fan = side - 13.7
    squint = sum(ridge(y - 47.6 - k * fan, 0.52) for k in (-0.51, 0.10, 0.80))
    squint *= smooth(0, 1.95, fan) * smooth(8.0, 4.6, fan)
    return rgb8(255 * np.dstack((smile, frown, forehead, squint)))


def wrinkle_normal_roughness(tile, weights):
    """Reference ARKit response. Return tangent XYZ and added roughness in RGBA8."""
    fields = _normalized_map(tile, 4)
    if fields.shape[:2] != (128, 128):
        raise ValueError("Expected the 128 x 128 wrinkle tile")
    # Subject left appears on the viewer's right. Blend across the midline.
    right = smooth(0.47, 0.53, (np.arange(128) + 0.5) / 128)

    def bilateral(key):
        return mix(weights.get(key + "Right", 0), weights.get(key + "Left", 0), right)

    activation = np.stack(
        (
            bilateral("mouthSmile"),
            bilateral("browDown"),
            np.maximum(bilateral("browOuterUp"), weights.get("browInnerUp", 0)),
            bilateral("cheekSquint"),
        ),
        axis=-1,
    )
    if not np.isfinite(activation).all():
        raise ValueError("Expected finite ARKit weights")
    depth = np.sum(fields * activation.clip(0, 1), axis=2)
    dy, dx = np.gradient(depth)
    n = unit(np.dstack((0.42 * dx, 0.42 * dy, np.ones_like(depth))))
    return rgb8(255 * np.dstack((0.5 + 0.5 * n, 0.09 * depth)))


def blend_forehead(field, weight, tangent=False):
    """Mirror in UV space with the tangent X sign reversed for normal maps."""
    row, col = np.nonzero(weight)
    source = field[row, field.shape[1] - 1 - col].copy()
    if tangent:
        source[:, 0] *= -1
    field[row, col] = mix(field[row, col], source, 0.5 * weight[row, col, None])


def _chest_channels(maps, neck, frame):
    """Project throat and clavicle color, contact and pores onto the loft UVs."""
    albedo, normal, orm = (maps["skin_" + k] for k in ("albedo", "normal", "orm_sss"))
    width = len(albedo)
    rng = np.random.default_rng(9715)
    warm = blur(rng.standard_normal((width, width), np.float32), 7)
    grain = rng.standard_normal((width, width), np.float32)
    pore = np.tile(pores(rng), ((width + 255) // 256,) * 2)[:width, :width]
    dv, du = np.gradient(pore)
    points = frame.local(neck.xyz) * 1000
    for v, u, i, w in pixels(neck.uv[neck.faces] * width - 0.5, width, width):
        ids = neck.faces[i]
        x, y, z = bary(points[ids], w).T
        x = abs(x)
        # Fade at the exact upper boundary, including the stepped nape.
        boundary = (neck.source[ids] >= 0).astype(float)
        amount = (1 - (boundary * w).sum(1)) * smooth(-120, -146, y)
        front = smooth(-88, -44, z)
        line = y + 162.5 - 0.10 * x - 1.15 * np.sin(0.097 * x)
        hollow = np.exp(-(((y + 163) / 6.8) ** 2) - (x / 9.3) ** 2)
        below = np.exp(-(((line + 5) / 4.6) ** 2)) * smooth(6, 16, x)
        above = np.exp(-(((line - 7.2) / 4.8) ** 2)) * smooth(9, 25, x)
        ridge = np.exp(-((line / 4.2) ** 2)) * smooth(6, 17, x)
        occlusion = front * (0.18 * hollow + 0.15 * above + 0.082 * below)
        pigment = 4.1 * grain[v, u] + 49 * warm[v, u] + 5.6 * front * ridge
        tint = np.column_stack((pigment, pigment * 0.98, pigment * 0.91))
        albedo[v, u] = rgb8(albedo[v, u] + tint * amount[:, None])
        # Coarser than the face and less specular. The same height signal
        # drives normal slope and occlusion, independently of pigment.
        n = unit(np.column_stack((-0.043 * du[v, u], -0.043 * dv[v, u], np.ones_like(x))))
        normal[v, u] = rgb8(mix(normal[v, u], 127.5 + 127.5 * n, amount[:, None]))
        shadow = occlusion + np.clip(-pore[v, u] * 0.019, 0, 0.065)
        orm[v, u, 0] = rgb8(orm[v, u, 0] * (1 - amount * shadow))


def _vermilion_masks(rgb, lips, wet, cavity, y):
    """Find the photographed red border inside the broader GNM lip group."""
    import cv2

    # Red skin still has a substantial green-blue separation. It drops
    # sharply at the vermilion, even on the brightly lit lower roll.
    r, g, b = np.moveaxis(rgb, -1, 0)
    chroma = 0.26 * (r - g) - (g - b)
    pigment = smooth(-2.5, 2.5, blur(chroma, 0.78))
    # The unobserved wet return lacks reliable color. Restore only its
    # core, then clip *all* lobes, including the return, to the chart.
    core = np.maximum(smooth(0.86, 0.99, wet), smooth(0, 0.12, wet) * smooth(120, 90, g))
    pigment = np.maximum(pigment, core) * (lips >= 0.5) * (1 - cavity)
    inside = cv2.distanceTransform((pigment > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    # The ORM has one row per three master texels. Give the lower roll
    # three rows of inward falloff so oil and roughness change together
    # through the turn, with a shorter transition on the thin upper lip.
    falloff = 5 + 5 * smooth(230, 226, y)
    gloss = pigment * np.maximum(core, ((inside - 0.5) / falloff).clip(0, 1))
    grooves = gloss * smooth(1, 6, inside)
    return pigment, gloss, grooves


def _shade_nostrils(h, rgb, orm):
    """Replace unobserved skin fill only on the two recessed nasal returns."""
    inside, rim = nostril_pockets(h)
    weight = inside.astype(float)
    # The first loop turns from the septum and alae into each pocket. Fade
    # only its inward-facing wall. An XYZ ellipse also catches the lit skin
    # directly over the pocket, especially in profile.
    xyz = h.xyz * 1000
    normal = normals(h.xyz, h.faces[h.skin])
    for side in (-1, 1):
        loop = rim[side * xyz[rim, 0] > 0]
        toward = unit(xyz[loop].mean(0) - xyz[loop])
        weight[loop] = 0.26 * smooth(0.15, 0.9, dot(normal[loop], toward))
    region = h.skin & (weight[h.faces] > 0).any(1)
    faces = h.faces[region]
    size = len(rgb)
    for y, x, i, w in pixels(h.uv[region] * size - 0.5, size, size):
        ids = faces[i]
        blend = smooth(0, 0.73, (weight[ids] * w).sum(1))[:, None]
        # Keep a warmer bounce along the floor, falling off toward the roof.
        lateral, height, _ = bary(xyz[ids], w).T
        arch = height - 0.1 * (abs(lateral) - 8) ** 2
        lining = mix(np.array([136, 85, 67]), np.array([60, 27, 20]), smooth(258, 261, arch)[:, None])
        rgb[y, x] = mix(rgb[y, x], lining, blend)
        # Straight RGBA data. There is no oil or transmitted light at depth.
        orm[y, x] = mix(orm[y, x], 255 * np.array([0.09, 0.92, 0.0, 0.0]), blend)


def _delight_corners(rgb, source, corners, wet, lip):
    """Fill the photographed crease from unshadowed local skin and lip pigment.

    The shadow continues across the two dry outer strips and onto the
    cheek. Its extent is independent of the wet and specular masks.
    """
    rows, cols = np.nonzero(corners > 0)
    if not len(rows):
        return
    area = np.s_[max(0, rows.min() - 20) : rows.max() + 21, max(0, cols.min() - 20) : cols.max() + 21]
    raw = source[area]
    good = smooth(97, 131, raw[..., 1]) * smooth(137, 173, raw[..., 0])
    local = blur(rgb[area] * good[..., None], 4.5) / blur(good, 4.5).clip(1e-4)[..., None]
    # Retain a soft blush as the red border terminates at the skin.
    rose = np.maximum(wet[area], 0.57 * lip[area])
    tint = mix(local, np.array([171, 123, 115]), (0.64 * rose)[..., None])
    rgb[area] = mix(rgb[area], tint, (corners[area] * (1 - good))[..., None])


def skin_maps(h, part, fields, *, neck=None, frame=None):
    """Bake albedo, tangent normal and independent AO/roughness/thickness/oil masters."""
    import cv2

    rng = np.random.default_rng(9474)
    d = fields
    mask, rgb = d["coverage"], d["rgb"].copy()
    x, y, z, lips, ear, cavity, orbital, _face, inner, nose = np.moveaxis(d["zones"], -1, 0)
    x = abs(x)
    cavity = cavity.copy()
    width = len(mask)
    # The cheek lining shares the reserved GNM mouth island. Extend the
    # dark chart over the new connecting triangles, including mip gutters.
    edge_x, edge_y = (round(width * ORAL_LINING_RECT[k]) for k in (0, 3))
    lining = np.s_[:edge_y, edge_x:]
    cavity[lining] = 1
    mid = smooth(58, 95, z)
    eyelid = np.exp(-(((x - 31) / 17) ** 4) - ((y - 302) / 8) ** 4) * mid
    forehead = smooth(313, 335, y) * mid
    center = smooth(12, 1.5, x) * smooth(300, 314, y) * smooth(72, 92, z)
    bowl = concha_weight(x, y, z) * ear
    wet = lip_margin(width, h, part) * (1 - cavity)
    jaw = smooth(227, 198, y) * mid
    t_zone = np.exp(-((x / 15) ** 2) - ((y - 299) / 43) ** 2) * mid
    tip = np.exp(-(((y - 268) / 10) ** 2) - (x / 12) ** 2) * nose
    alae = np.exp(-(((x - 12) / 6) ** 2) - ((y - 260) / 7) ** 2) * mid
    nostril = np.exp(-(((x - 8) / 5) ** 2) - ((y - 258) / 3.6) ** 2) * mid
    # The lower alar rim and columella turn underneath the lit tip. Bound
    # them in template millimeters, clear of the bridge and nasal highlight.
    dry_rim = smooth(15.4, 10.8, x) * smooth(249.2, 253.5, y) * smooth(264.6, 261, y) * smooth(111, 121, z)
    corners = smooth(14, 18, x) * smooth(33, 27, x) * smooth(9, 4, abs(y - 230.8)) * mid * (1 - cavity)
    cheek = np.exp(-(((x - 38) / 24) ** 2) - ((y - 272) / 20) ** 2) * mid
    lip, gloss, grooves = _vermilion_masks(rgb, lips, wet, cavity, y)
    wet *= lip
    lower_edge = smooth(20, 8, x) * smooth(226.8, 222.1, y) * smooth(214, 219, y) * mid
    # Keep photographic pigment and the dark nostril, suppress baked gloss.
    lum = rgb[..., 1]
    band = lum - blur(lum, 2.0)
    local_shade = blur(lum, 18) - lum
    # Keep the border's skin color from the photograph. Adding the global
    # pink tint here can merge the two peaks in the compressed albedo.
    mouth = smooth(33, 25, x) * smooth(213, 221, y) * smooth(251, 243, y) * mid
    rgb += np.array([2.0, -0.5, 1.8], np.float32) * (1 - mouth * (1 - lip))[..., None]
    # Preserve the warm ridge of the philtrum on either side of the bow.
    ridge = smooth(0, 3.5, x) * smooth(12, 7, x) * smooth(235, 239, y)
    rgb[..., 1] += 2.3 * mouth * ridge * (1 - lip)
    rgb += np.array([4.0, -2.0, 0.0], np.float32) * cheek[..., None]
    rgb -= (smooth(196, 233, lum) * (1 - ear) * 8)[..., None]
    rgb += (0.16 * band.clip(-17, 12) * (1 - eyelid))[..., None]
    # Keep the photographed upper/lower contrast and the fine furrows.
    # Remove positive glints and moderate the projection gain on red.
    rgb -= ((0.50 * band.clip(0, 55) + 0.32 * (lum - 130).clip(0, 52)) * lip)[..., None]
    red = rgb[..., 0] - rgb[..., 1]
    # The frontal projection brightens the red channel below the lower
    # roll. Attenuate this excess, retaining the faint lateral pigments
    # that would otherwise disappear into skin after ETC1S compression.
    lower = smooth(232, 226, y) * mouth * smooth(40, 65, red)
    taper = smooth(6, 14, x) * (1 - 0.55 * smooth(20, 25, x)) * (1 - gloss)
    rgb[..., 0] -= (1 - taper) * np.maximum(0.23 * lip, 0.25 * lower) * red
    rgb[..., 2] -= 1.5 * gloss
    # A closed-mouth shadow baked onto the wet edge would follow the
    # lips as they open. Also fill the outer corners beyond the wet mask.
    shadow = smooth(0, 0.08, wet) * smooth(130, 89, d["rgb"][..., 1])
    seam = np.array([166, 122, 117], np.float32) + (0.34 * band.clip(-15, 8))[..., None]
    rgb[:] = mix(rgb, seam, (0.80 * np.maximum(wet**2, shadow))[..., None])
    _delight_corners(rgb, d["rgb"], corners, wet, lip)
    rgb[:] = mix(rgb, np.array([57.0, 20.0, 23.0], np.float32), cavity[..., None])
    rgb[:] = mix(rgb, blur(rgb, 4), 0.55 * bowl[..., None])
    rgb *= (1 - 0.09 * bowl)[..., None]
    rgb *= (1 - 0.17 * nostril)[..., None]
    # Diffuse the edge of the old lash shadow below the reconstructed
    # lower lid. Leave the actual rim and the cheek pigment intact.
    trough = np.exp(-(((x - 30.8) / 15.8) ** 4) - ((y - 292.1) / 5.4) ** 4) * mid
    clean = np.array([209, 170, 153], np.float32) + 0.37 * band.clip(-9, 9)[..., None]
    rgb[:] = mix(rgb, clean, 0.51 * trough[..., None])
    # Sparse high-pass freckles remain tied to the face throughout expression.
    hairless = mid * smooth(385, 349, y)
    # Select rounded high-frequency dark pigment from the projection.
    # Reject broad shadows, nostrils, and the corners of the eyes.
    bridge = smooth(246, 272, y) * smooth(299, 289, y) * smooth(34, 12, x) * mid
    freckle_zone = np.maximum(cheek, bridge) * (1 - nostril) * (1 - eyelid)
    freckles = (blur(lum, 0.65) - blur(lum, 3.7)).clip(-16, 0) * freckle_zone
    # The source itself already contains pigment. Ease off the extra
    # high-pass contrast here while leaving lateral freckles and pores alone.
    freckles *= 1 - 0.85 * smooth(50, 27, x) * smooth(251, 266, y) * smooth(304, 291, y)
    rgb += freckles[..., None] * np.array([1.22, 1.66, 1.50], np.float32)
    # Blend the unobserved upper chest into the same neck chart in linear
    # light. Preserve fine chroma detail at the join and the throat.
    low_neck = smooth(182, 147, y) * smooth(1230, 1390, np.arange(width)[:, None])
    stone = np.array([210, 173, 150], np.float32) + (0.46 * band)[..., None]
    rgb[:] = mix(rgb, stone, low_neck[..., None])
    # Thin vascular tint at the wet margin and a diffuse follicle shadow
    # below the 3D lashes. No copied lash silhouettes on the skin.
    meniscus, lash, fold, lower, inner_lid = lid_pigment(h, part, width, frame)
    rgb[:] = mix(rgb, np.array([205.0, 169.0, 160.0], np.float32), meniscus[..., None] * 0.57)
    rgb[:] = mix(rgb, np.array([200, 156, 137], np.float32), 0.24 * inner_lid[..., None])
    rgb *= (1 - 0.43 * lash - 0.25 * fold)[..., None]
    rgb -= fold[..., None] * np.array([-2, 4, 7], np.float32)
    rgb -= lower[..., None] * np.array([11, 12, 10], np.float32)
    blend_forehead(rgb, center)
    pad_chart(rgb, mask, [210, 175, 155], 15)
    # A short pink return around the aperture transitions to the recessed
    # inner wall. Match the elliptical UV ring in line_mouth exactly.
    ly, lx = (a + 0.5 for a in np.mgrid[:edge_y, edge_x:width])
    rim = smooth(
        0.66,
        1.04,
        np.hypot((lx / width - ORAL_CENTER[0]) / WET_RADII[0], (ly / width - ORAL_CENTER[1]) / WET_RADII[1]),
    )
    rgb[lining] = mix(np.array([58, 19, 24]), np.array([170, 120, 115]), rim[..., None])

    # Resolve tangent-space pores on the full front of the face. A coarser
    # cell size is mixed onto the nose and chin, with a separate anisotropic
    # octave for vertical lip grooves and no tiled relief on the eye margins.
    fine = np.tile(pores(rng), ((width + 255) // 256,) * 2)[:width, :width]
    broad = cv2.resize(pores(rng), (512, 512), interpolation=cv2.INTER_CUBIC)
    coarse = np.tile(broad, ((width + 511) // 512,) * 2)[:width, :width]
    ridges = blur(rng.standard_normal((width // 8, width), dtype=np.float32), 0.55)
    ridges = cv2.resize(ridges, (width, width), interpolation=cv2.INTER_CUBIC)
    # Stagger and curve the shallow lip striations outward from the midline.
    rows, cols = np.mgrid[:width, :width].astype(np.float32)
    ridges = cv2.remap(
        ridges,
        cols + 1.6 * np.sin(0.071 * rows + 0.039 * cols),
        rows,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    intensity = (1 - 0.92 * eyelid) * (1 - 0.72 * lip) * (1 - cavity)
    exposed = np.clip(hairless + 0.27 * ear + 0.26 * smooth(50, 109, z), 0, 1)
    pores_high = mix(fine, coarse, 0.64 * np.maximum(nose, jaw))
    relief = pores_high * intensity * exposed * (0.067 + 0.036 * nose)
    # Freckles belong to the color chart. Use the same physical pore field
    # for normal slope, local occlusion, roughness and the oil response.
    # The lower return unfolds when the jaw drops under a held seal.
    # Carry the fine vertical creases across the unobserved strip too,
    # so a single highlight cannot span the whole expanded surface.
    margin = wet * smooth(228, 232, y) * smooth(239, 235, y)
    relief += ridges * 0.23 * grooves - 0.74 * fold - 0.16 * lower
    relief += margin * (0.13 * ridges + 0.12 * fine)
    rgb += (margin * (4 * ridges + 3 * fine))[..., None]
    pore_cavity = np.clip(-pores_high * 0.28, 0, 1) * intensity * exposed
    dy, dx = np.gradient(relief)
    correction = mix(d["macro"], blur(d["macro"], 3.2), (0.85 * lower_edge)[..., None])
    correction *= (1 - 0.46 * eyelid)[..., None]
    deviation = (correction * 0.76 - np.stack((dx, dy), axis=2)).clip(-0.45, 0.45)
    # The moisture film fills the finest striations at the contact line.
    # Keep the vertical ridges across the drier body of the lip.
    deviation *= (1 - 0.13 * wet - 0.40 * wet**2 - 0.66 * bowl - 0.79 * low_neck)[..., None]
    deviation *= (1 - 0.67 * inner_lid)[..., None]
    # The mesh carries the turn into the chin. Limit the tangent correction
    # here to about seven degrees, leaving headroom for UASTC block fitting.
    # A radial roll-off preserves the direction and the finer pore slopes.
    band = lower_edge > 0
    slope2 = (deviation[band] ** 2).sum(1)
    gain = (1 + (slope2 / 0.12**2) ** 2) ** -0.25
    deviation[band] *= mix(1, gain, lower_edge[band])[:, None]
    blend_forehead(deviation, center, tangent=True)
    n = np.dstack((deviation, np.sqrt(1 - (deviation**2).sum(2)))) * 127.5 + 127.5
    pad_chart(n, mask, [128, 128, 255], 15)
    n[lining] = [128, 128, 255]
    normal = rgb8(n)
    # Four independent linear channels. Alpha carries oil, never opacity.
    crease = smooth(3, 32, local_shade)
    ao = (
        1
        - 0.29 * crease * (0.38 + 0.62 * np.maximum(orbital, ear)) * (1 - 0.6 * trough)
        - 0.30 * nostril
        - 0.16 * inner
        - 0.63 * cavity
    ).clip(0.22, 1)
    rough = 0.52 + 0.032 * jaw + 0.021 * forehead + 0.022 * cheek - 0.103 * t_zone - 0.064 * nose
    ao *= 1 - 0.15 * lash - 0.23 * fold - 0.09 * lower
    rough = mix(rough, 0.29, np.maximum(tip, meniscus))
    ao *= 1 - 0.10 * pore_cavity
    rough = (rough + 0.048 * pore_cavity).clip(0.28, 0.60)
    thin = np.maximum.reduce((ear, alae.astype(ear.dtype), eyelid, lip))
    trans = thickness_channel(d["thickness_mm"], thin)
    # On the solid tip and bridge, short grazing rim-light paths can pass
    # through a single fold. Apply the measured attenuation a second time
    # for the underlying cartilage. Preserve the thin lower alar wall.
    trans = mix(trans, trans * trans, nose * smooth(265, 268, y))
    oil = (0.16 + 0.27 * meniscus + 0.12 * t_zone + 0.26 * tip + 0.073 * nose - 0.052 * pore_cavity).clip(
        0.10, 0.88
    )
    # Thin, dry skin on the nasal slope of the mobile lid. Keep the wet
    # meniscus separate from the glints on the bridge and the inner brow.
    rough = mix(rough, 0.64, inner_lid)
    oil = mix(oil, 0.045, inner_lid)
    ao = mix(ao, 0.39, bowl)
    ao = mix(ao, 0.94 - 0.15 * wet, gloss)
    ao = mix(ao, np.maximum(ao, 0.955), corners)
    ao = mix(ao, 0.21, cavity)
    ao *= 1 - 0.26 * smooth(1890, 1922, rows) * low_neck
    rough = mix(rough, 0.69, bowl)
    # Low roughness and high independent oil activate the narrow wet-lip
    # lobe in RealisticSkinMaterial. Only the oral cavity stays recessed.
    dew = 0.62 * wet + 0.38 * smooth(23, 4, x)
    rough = mix(rough, (0.286 - 0.04 * dew + 0.015 * ridges * grooves).clip(0.238, 0.30), gloss)
    # The wet coating thins before the two folds meet at the corners.
    coating = 0.79 + 0.19 * dew - 0.05 * wet * smooth(9, 20, x)
    tip_fade = 0.052 * corners * smooth(18.5, 22.4, x)
    rough += tip_fade * gloss
    coating -= tip_fade
    oil = mix(oil, coating, gloss)
    rough = mix(rough, 0.635, dry_rim)
    oil = mix(oil, 0.044, dry_rim)
    rough = mix(rough, 0.51, cavity)
    oil = mix(oil, 0.066, np.maximum(bowl, cavity))
    trans *= (1 - 0.50 * bowl) * (1 - 0.73 * cavity)
    orm = np.stack((ao, rough, trans, oil), axis=2) * 255
    blend_forehead(orm, center)
    pad_chart(orm, mask, [255, 135, 0, 44], 15)
    orm[lining] = mix(np.array([52, 127, 8, 18]), np.array([184, 69, 120, 224]), rim[..., None])
    _shade_nostrils(h, rgb, orm)
    # Downsample independently to avoid alpha premultiplication of data.
    maps = {"skin_albedo": rgb8(rgb), "skin_normal": normal, "skin_orm_sss": rgb8(orm)}
    if neck is not None:
        _chest_channels(maps, neck, frame)
    return maps


def chart_v(y):
    """Redistribute only covered scalp and low neck, keeping the face 1:1.

    Vertically translate the full-resolution facial band by exactly 176
    pixels. Match both first derivatives at the transitions and retain a
    strictly positive Jacobian, even at the extreme chart boundaries.
    """

    def taper(x, extent, removed):
        s = 1 - 1.2 * removed / extent
        t = (x / extent).clip(0.0, 1.0)
        return extent * (s * t + (1 - s) * t**6 / 6)

    return np.where(
        y <= 400, taper(y, 400, 176), np.where(y >= 1340, 1536 - taper(2048 - y, 708, 336), y - 176)
    )


def _chart_rows(y, u):
    """Keep the mucosal island in normalized UVs while tapering the scalp.

    Distribute the extra rows above the temple, leaving the facial band
    and the neck unchanged. Apply the very same monotone map to texels.
    """
    start, _, _, bottom = ORAL_LINING_RECT
    edge = bottom * 2048
    regular = chart_v(y)
    offset = bottom * 1536 - chart_v(np.asarray(edge))
    reserved = np.where(y <= edge, 0.75 * y, regular + offset * smooth(400, edge, y))
    return mix(regular, reserved, smooth(start - 0.025, start, u))


def runtime_uv(part):
    uv = part.uv.copy()
    if part.material == "Skin":
        uv[:, 1] = _chart_rows(uv[:, 1] * 2048, uv[:, 0]) / 1536.0
    return uv


def runtime_skin(raw, height=1536):
    import cv2

    y = np.arange(2049, dtype=float)
    inverse = np.interp(np.arange(1536) + 0.5, chart_v(y), y) - 0.5
    u, v = np.meshgrid(np.arange(2048, dtype=np.float32), inverse.astype(np.float32))
    # Only a narrow band of columns lies in the smooth shoulder.
    top = np.arange(225) + 0.5
    start = ORAL_LINING_RECT[0]
    for col in range(int((start - 0.025) * 2048), round(start * 2048)):
        v[:225, col] = np.interp(top, _chart_rows(y, (col + 0.5) / 2048), y) - 0.5
    v[:225, round(start * 2048) :] = np.interp(top, _chart_rows(y, 1), y)[:, None] - 0.5
    runtime = cv2.remap(rgb8(raw), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if height != 1536:
        runtime = cv2.resize(runtime, (2048, height), interpolation=cv2.INTER_AREA)
    return runtime


def lid_pigment(h, p, size, frame):
    """Trace the wet edge, roots and tarsal fold in the fitted lid's millimeters.

    Rasterize the initial field in the neutral skin chart. Following the
    attached triangles keeps the crease on the mobile lid during a blink.
    """
    rim, _, _ = feature_loops(h)
    roots = lash_loops(h)[1]
    xyz = (frame.local(p.xyz) if frame is not None else p.xyz) * 1000
    wet, lash, crease, trough, inner = np.zeros((5, size, size), np.float32)
    for mirrored in (False, True):
        sign = -1 if mirrored else 1
        edges = xyz[anchors(p, h.mirror[rim] if mirrored else rim)]
        index = anchors(p, h.mirror[roots] if mirrored else roots)[:, 3:]
        ridge = xyz[index]
        blink = CHANNELS.index("eyeBlinkRight" if mirrored else "eyeBlinkLeft")
        delta = p.morph[blink]
        closed = xyz + (delta @ frame.rotation.T if frame is not None else delta) * 1000
        shut = closed[index[0]]
        start, end = sign * edges[0, [0, -1], 0]
        inside = ((xyz - edges.mean((0, 1))) ** 2).sum(1) < 32.0**2
        faces = p.faces[inside[p.faces].any(1)]
        for v, u, i, w in pixels(p.uv[faces] * size - 0.5, size, size):
            x, y, _ = bary(xyz[faces[i]], w).T
            x *= sign
            t = ((x - start) / (end - start)).clip(0, 1)
            slope = np.exp(-(((x - start - 0.6) / 8.3) ** 2) - ((y - 6.5) / 4.8) ** 2)
            inner[v, u] = np.maximum(inner[v, u], slope * smooth(9.5, 7.9, y) * smooth(5, 11, x))
            upper, lower = [np.interp(x, sign * edge[:, 0], edge[:, 1]) for edge in edges]
            margin = np.minimum(abs(y - upper), abs(y - lower))
            wet[v, u] = np.exp(-((margin / 0.32) ** 2)) * smooth(0, 0.12, np.sin(np.pi * t))
            height, depth = [y - np.interp(x, sign * row[:, 0], row[:, 1]) for row in ridge]
            # Let the upper shadow sweep into the temporal corner. The
            # lower row has sparse, shallow follicles and no solid line.
            top = np.exp(-(((height + 0.18) / 0.48) ** 2)) * smooth(0.03, 0.25, t)
            bottom = np.exp(-((depth / 0.58) ** 2)) * smooth(0.27, 0.50, t)
            # Both returns occlude light at the commissures. Let the
            # shadow extend over the corner, independent of lash length.
            distance = np.minimum.reduce(
                [((x - sign * tip[0]) / 2.2) ** 2 + ((y - tip[1]) / 1.34) ** 2 for tip in edges[0, [0, -1]]]
            )
            line = (top + 0.205 * bottom) * smooth(1, 0.986, t)
            lash[v, u] = np.maximum(line, 0.42 * np.exp(-distance))
            arch = 1.48 + 1.46 * np.sin(np.pi * t) ** 0.61
            # Split stretch between the open and closed placement. The
            # mobile tarsus elongates as the crease unfolds on closure.
            bx, by, _ = bary(closed[faces[i]], w).T
            unfolded = by - np.interp(sign * bx, sign * shut[:, 0], shut[:, 1])
            d = mix(height, unfolded / 1.85, 0.42) - arch
            taper = smooth(0.02, 0.20, t) * smooth(0.99, 0.80, t)
            crease[v, u] = taper * (0.83 * np.exp(-((d / 0.35) ** 2)) + 0.17 * np.exp(-((d / 1.28) ** 2)))
            under = lower - y
            trough[v, u] = np.exp(-(((under - 1.72) / 1.27) ** 2)) * smooth(0.03, 0.32, t) * smooth(1, 0.9, t)
    return blur(wet, 0.65), blur(lash, 0.86), blur(crease, 0.72), blur(trough, 1.22), blur(inner, 1.0)
