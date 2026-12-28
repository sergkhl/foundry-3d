"""Repair a skinned rest atlas and optionally sync its static GLB.

Run in Blender before fitting the face. Defect repair is restricted to masked
UV texels. Porcelain shading and authored chart painting are separate opt-ins.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avatar_rig_kit._face3d import check_paths, load_config, mix, open_base, ramp
from avatar_rig_kit._face3d_parts import LinedFace, classify
from avatar_rig_kit._face3d_texture import (
    dilate_mask,
    encode_png,
    pack_png_into_node,
    pbr_nodes,
    rasterize_uv_triangles,
    read_image_u8,
)
from avatar_rig_kit._gltf import Document


def _sor_laplace(img, fill, domain, iters, omega=1.68):
    """Red-black SOR, touching only active texels, with zero flux at UV cuts."""
    out = img.copy()
    y, x = np.nonzero(fill)
    w = img.shape[1]
    pix = out.reshape(-1, out.shape[-1])
    padded = np.pad(domain, 1)
    passes = []
    for parity in (0, 1):
        sel = ((x + y) & 1) == parity
        a, b = y[sel], x[sel]
        pos = a * w + b
        neighbors = []
        degree = np.zeros(len(a), np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ok = padded[a + 1 + dy, b + 1 + dx]
            degree += ok
            neighbors.append((np.where(ok, pos + dy * w + dx, 0), ok[:, None]))
        active = degree > 0
        passes.append(
            (pos[active], [(ids[active], ok[active]) for ids, ok in neighbors], 1.0 / degree[active, None])
        )
    for _ in range(iters):
        for pos, neighbors, reciprocal in passes:
            if not len(pos):
                continue
            avg = sum(pix[ids] * ok for ids, ok in neighbors) * reciprocal
            pix[pos] += omega * (avg - pix[pos])
    return out


def harmonic_inpaint(
    rgb_u8: np.ndarray,
    fill_mask: np.ndarray,
    domain_mask: np.ndarray,
    *,
    levels: int = 5,
) -> np.ndarray:
    """Coarse-to-fine multigrid harmonic Dirichlet inpainting on a masked UV island crop.

    - Known pixels (`domain_mask & ~fill_mask`) stay exact Dirichlet boundary conditions.
    - Pixels outside `domain_mask` never contribute (zero-flux Neumann seam border).
    - Smoothly bridges narrow scars across cheek blush AND large forehead hair patches.
    """
    fill_mask = fill_mask & domain_mask
    if not fill_mask.any():
        return rgb_u8.copy()
    known = domain_mask & ~fill_mask
    if not known.any():
        return rgb_u8.copy()

    mean_known = rgb_u8[known].astype(np.float32).mean(axis=0)
    # Build 2x coarse-to-fine pyramid
    pyr_dom = [domain_mask]
    pyr_fill = [fill_mask]
    pyr_known = [known]
    pyr_img = [rgb_u8.astype(np.float32)]

    for _ in range(levels - 1):
        d_prev, f_prev, k_prev, i_prev = pyr_dom[-1], pyr_fill[-1], pyr_known[-1], pyr_img[-1]
        h, w = d_prev.shape
        if min(h, w) < 16:
            break
        ph, pw = h + (h & 1), w + (w & 1)
        dp = np.pad(d_prev, ((0, ph - h), (0, pw - w)), constant_values=False)
        fp = np.pad(f_prev, ((0, ph - h), (0, pw - w)), constant_values=False)
        kp = np.pad(k_prev, ((0, ph - h), (0, pw - w)), constant_values=False)
        ip = np.pad(i_prev, ((0, ph - h), (0, pw - w), (0, 0)), constant_values=0.0)

        d_sub = dp.reshape(ph // 2, 2, pw // 2, 2).any(axis=(1, 3))
        k_cnt = kp.reshape(ph // 2, 2, pw // 2, 2).sum(axis=(1, 3))
        k_sub = k_cnt > 0
        f_sub = d_sub & ~k_sub & fp.reshape(ph // 2, 2, pw // 2, 2).any(axis=(1, 3))

        i_sum = (ip * kp[:, :, None]).reshape(ph // 2, 2, pw // 2, 2, ip.shape[-1]).sum(axis=(1, 3))
        i_sub = np.where(
            k_sub[:, :, None], i_sum / np.maximum(k_cnt[:, :, None], 1), mean_known[None, None, :]
        )
        pyr_dom.append(d_sub)
        pyr_fill.append(f_sub)
        pyr_known.append(k_sub)
        pyr_img.append(i_sub.astype(np.float32))

    # Solve from coarsest to finest
    cur = pyr_img[-1].copy()
    cur[pyr_fill[-1]] = mean_known
    cur = _sor_laplace(cur, pyr_fill[-1], pyr_dom[-1], iters=180, omega=1.65)

    for lvl in range(len(pyr_dom) - 2, -1, -1):
        h, w = pyr_dom[lvl].shape
        up = np.repeat(np.repeat(cur, 2, axis=0), 2, axis=1)[:h, :w]
        nxt = pyr_img[lvl].copy()
        nxt[pyr_fill[lvl]] = up[pyr_fill[lvl]]
        iters = 90 if lvl > 0 else 120
        cur = _sor_laplace(nxt, pyr_fill[lvl], pyr_dom[lvl], iters=iters, omega=1.68)

    out = rgb_u8.copy()
    out[fill_mask] = np.clip(np.rint(cur[fill_mask]), 0, 255).astype(np.uint8)
    return out


def iris_color(pts, cfg, sign):
    """Restore the warm/cool iris gradients in local polar coordinates."""
    a, b = cfg["center"]
    rx, rz = cfg["radii"]
    u, v = (pts[:, 0] - sign * a) / rx, (pts[:, 2] - b) / rz
    ink, deep, jewel, glow = cfg["left" if sign > 0 else "right"]
    r = np.hypot(u, v)
    angle = np.arctan2(v, u)
    base = mix(deep, jewel, ramp(0.62, -0.13, v))
    base = mix(base, glow, ramp(-0.05, -0.84, v))
    rays = 0.48 * np.sin(29 * angle + 6 * r) + 0.28 * np.cos(41 * angle - 13 * r) + 0.24 * np.cos(16 * angle)
    base += (13 * rays * np.exp(-(((r - 0.70) / 0.19) ** 2)))[:, None]
    base = mix(base, ink, 0.65 * ramp(0.22, 0.96, v))
    base = mix(base, deep, 0.69 * ramp(0.76, 0.96, r))
    base = mix(base, ink, ramp(0.885, 0.988, r))
    px, pz = cfg["pupil"]
    pupil = np.hypot(u / px, (v - 0.035) / pz)
    base = mix(base, deep, 0.45 * ramp(1.55, 0.96, pupil))
    base = mix(base, np.array(ink) * 0.63, ramp(1.1, 0.89, pupil))
    moon = np.exp(-(((r - 0.66) / 0.054) ** 2)) * ramp(-0.31, -0.63, v)
    base = mix(base, [255, 254, 221], 0.51 * moon)
    # Underlight and pinpoint flecks. The larger reflections are actual discs.
    for dx, dz, w, h, k in [
        (0.36, -0.56, 0.092, 0.062, 0.94),
        (0.54, -0.38, 0.04, 0.06, 0.94),
        (-0.49, -0.45, 0.056, 0.04, 0.78),
        (0.23, 0.42, 0.063, 0.046, 0.9),
    ]:
        base = mix(base, [255] * 3, k * ramp(1.3, 0.5, np.hypot((u - dx) / w, (v - dz) / h)))
    return base


def complexion(pts, ring, lip_dist, cfg):
    c = cfg["clean"]
    x, y, z = pts.T
    x = np.abs(x)

    def spot(center, radii):
        return np.exp(-(((x - center[0]) / radii[0]) ** 2) - ((z - center[1]) / radii[1]) ** 2)

    # Reconstruct a continuous low-frequency complexion across UV cuts, even
    # under the fringe. Local tints have independent falloff in physical space.
    depth = ramp(-200, -78, y)
    base = mix(c["skin"], c["temple"], 0.60 * depth + 0.18 * ramp(1350, 1440, z))
    base = mix(base, c["neck"], ramp(1247, 1225, z))
    base = mix(base, c["cheek"], c["blush"] * spot(c["cheek_center"], c["cheek_radius"]))
    base = mix(base, [253, 176, 150], 0.30 * spot(c["nose"], [9, 6]))
    base = mix(base, [184, 107, 88], 0.47 * spot(c["nose"], [1.12, 1.32]))
    base = mix(base, [255, 251, 239], 0.50 * spot([0, c["nose"][1] + 3.3], [1.33, 2.24]))
    # Lip colour follows the chart edge, not the normal of the folded seam.
    lip = spot([0, cfg["mouth"]["center"][2]], [16.0, 4.8]) * ramp(-179, -195, y)
    base = mix(base, c["lip"], 0.31 * lip)
    end = cfg["mouth"]["corner"]
    taper = 1 - 0.80 * ramp(end - 2.7, end + 0.55, x)
    base = mix(base, c["lip_line"], 0.93 * taper * ramp(1.95, 0.03, lip_dist))
    rim = ring - cfg["eye"]["sclera_rings"]
    shadow = ramp(cfg["eye"]["center"][1] - 8.3, cfg["eye"]["center"][1] + 22.7, z)
    sclera = mix(c["sclera"], c["sclera_shadow"], shadow)
    base = mix(base, [183, 91, 85], 0.54 * np.exp(-(((rim - 1.36) / 0.78) ** 2)))
    return mix(sclera, base, ramp(0.72, 1.31, rim))


def paint(name, pts, attrs, cfg):
    c = cfg["clean"]
    x, y, _ = pts.T
    rough = c["matte"]
    if name == "skin":
        rgb = complexion(pts, attrs[:, 0], attrs[:, 1], cfg)
    elif name == "iris":
        rgb = iris_color(pts, cfg["eye"], np.sign(x.mean()))
        rough = c["iris_roughness"]
    elif name in ("glint", "back_glint"):
        rgb = [255] * 3
    elif name == "lash":
        rgb = mix(c["lash"], [102, 34, 35], 0.63 * ramp(59, 93, abs(x)))
    elif name == "teeth":
        rgb = mix(c["enamel"], [204, 136, 139], 0.75 * ramp(-189, -174, y))
    elif name == "tongue":
        rgb = mix(c["tongue"], [145, 37, 64], ramp(-187, -156, y))
        rgb = mix(
            rgb, [255, 179, 175], 0.54 * np.exp(-(((y + 183) / 3.8) ** 2) - ((abs(x) - 3.5) / 2.1) ** 2)
        )
    elif name == "cavity":
        rgb = mix(c["cavity"], [131, 46, 54], 0.6 * ramp(-170, -195, y))
    elif name == "back_eye":
        rgb = c["sclera"]
    else:
        rgb = c[name]
    return rgb, round(rough * 255)


def lip_distance(face, pixels, tags):
    """Distance to the open UV boundary in texels, independent of edge length.

    Two loops can share a position on the welded input yet have different
    coordinates along the lip. Use the boundary of the skin chart itself.
    """
    n = face.cfg["clean"]["size"]
    junction = set(np.intersect1d(face.skin, face.cavity))
    edges = []
    for fi in face.skin_faces:
        ids = face.faces[fi]
        for a, b in zip(ids, ids[1:] + ids[:1]):
            if face.vert[a] in junction and face.vert[b] in junction:
                edges.append((a, b))
    lines = face.uv[edges] * n
    d = np.full(len(pixels), 1.0e4)
    uv = np.column_stack((pixels % n, pixels // n)) + 0.5
    ids = np.flatnonzero(
        (tags == "skin")
        & np.all(uv >= lines.min((0, 1)) - 4, axis=1)
        & np.all(uv <= lines.max((0, 1)) + 4, axis=1)
    )
    for a, b in lines:
        edge = b - a
        delta = uv[ids] - a
        t = np.clip((delta @ edge) / max(edge @ edge, 1.0e-12), 0, 1)
        d[ids] = np.minimum(d[ids], np.linalg.norm(delta - t[:, None] * edge, axis=1))
    return d


def _paint_charts(face):
    """Sample visible charts and edge padding via closest barycentric projection.

    Padding seeds include subpixel triangles. Interior samples always take
    priority over the margin of a different island.
    """
    size = face.cfg["clean"]["size"]
    uv = face.uv * size
    steps = face.cfg["clean"]["padding"]
    # Store only the triangle number and barycentrics for each accepted sample.
    triangles = np.array([tri.loops[:] for tri in face.me.loop_triangles])
    labels = face.chart[[tri.polygon_index for tri in face.me.loop_triangles]]
    dist = np.full(size * size, np.inf, np.float32)
    tri = np.full(size * size, -1, np.int32)
    weight = np.empty((size * size, 3), np.float32)
    for j in np.flatnonzero(labels != "rigid"):
        a, b, c = corners = uv[triangles[j]]
        i0, j0 = np.maximum(np.floor(corners.min(0)).astype(int) - steps, 0)
        i1, j1 = np.minimum(np.ceil(corners.max(0)).astype(int) + steps, size)
        yy, xx = np.mgrid[j0:j1, i0:i1].reshape(2, -1)
        ii = yy * size + xx
        samples = np.column_stack((xx + 0.5, yy + 0.5))
        ab, ac = b - a, c - a
        det = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(det) < 1e-9:
            continue
        dx, dy = (samples - a).T
        u, w = (dx * ac[1] - dy * ac[0]) / det, (dy * ab[0] - dx * ab[1]) / det
        bary = np.column_stack((1 - u - w, u, w))
        # Euclidean distance to the nearest edge if outside.
        outside = bary.min(1) < 0
        d = np.zeros(len(ii))
        if outside.any():
            q = samples[outside]
            best = np.full(len(q), np.inf)
            value = np.zeros((len(q), 3))
            for k in range(3):
                other = (k + 1) % 3
                edge = corners[other] - corners[k]
                delta = q - corners[k]
                t = np.clip((delta @ edge) / (edge @ edge), 0, 1)
                err = ((delta - t[:, None] * edge) ** 2).sum(1)
                mask = err < best
                best[mask] = err[mask]
                value[mask] = 0
                value[mask, k] = 1 - t[mask]
                value[mask, other] = t[mask]
            d[outside] = best
            bary[outside] = value
        use = (d < dist[ii]) & (d <= steps**2)
        pos = ii[use]
        dist[pos], tri[pos], weight[pos] = d[use], j, bary[use]

    pixels = np.flatnonzero(tri >= 0)
    corners = triangles[tri[pixels]]
    ids = face.vert[corners]
    w = weight[pixels]
    pts = np.einsum("ij,ijk->ik", w, face.p[ids])
    tags = labels[tri[pixels]]
    attrs = np.column_stack(((face.eye_ring[ids] * w).sum(1), lip_distance(face, pixels, tags)))
    rgb = np.zeros((len(pixels), 3))
    rough = np.zeros(len(pixels), np.uint8)
    for name in sorted(set(tags)):
        mask = tags == name
        for side in [1, -1] if name == "iris" else [0]:
            sel = mask & (pts[:, 0] * side >= 0)
            rgb[sel], rough[sel] = paint(name, pts[sel], attrs[sel], face.cfg)
    sclera = (tags == "back_eye") | ((tags == "skin") & (attrs[:, 0] <= face.cfg["eye"]["sclera_rings"]))
    return pixels, np.clip(rgb.round(), 0, 255).astype(np.uint8), rough, sclera


def stylized_porcelain_flatten(nrm, rgh, mtl, mask, clean):
    """Set the requested cel finish only on the supplied shell and UV gutter."""
    nrm[mask] = (128, 128, 255)
    rgh[mask] = np.clip(round(255 * clean.get("skin_roughness", clean.get("matte", 0.90))), 0, 255)
    mtl[mask] = np.clip(round(255 * clean.get("skin_metallic", 0.0)), 0, 255)


def _projection_mask(face, xyz, candidates, radius):
    """Distance to the actual glasses projection in the local XZ plane."""
    mask = np.zeros_like(candidates)
    if not face.glasses:
        return mask
    pts = face.src[list(face.glasses)]
    plane = face.cfg["head"].get("clearance_y", pts[:, 1].min())
    # Do not project arms running back along the temples onto the cheeks.
    rims = pts[pts[:, 1] < plane + radius][:, [0, 2]].astype(np.float32)
    if not len(rims):
        return mask
    iy, ix = np.nonzero(candidates)
    points = xyz[iy, ix][:, [0, 2]]
    chunk = max(1, 2**21 // len(rims))
    for i in range(0, len(points), chunk):
        region = slice(i, i + chunk)
        x, z = points[region].T
        dist = (x[:, None] - rims[:, 0]) ** 2 + (z[:, None] - rims[:, 1]) ** 2
        mask[iy[region], ix[region]] = dist.min(1) <= radius**2
    return mask


def _local_residual(values, domain, radius):
    """Difference from the mean of valid neighbours, ignoring other islands."""
    data = np.pad(values, radius, mode="edge")
    good = np.pad(domain, radius)
    h, w = domain.shape
    total = np.zeros_like(values, np.float32)
    count = np.zeros((h, w), np.float32)
    for y in (0, radius, 2 * radius):
        for x in (0, radius, 2 * radius):
            if y == x == radius:
                continue
            ok = good[y : y + h, x : x + w]
            total += data[y : y + h, x : x + w] * ok
            count += ok
    return np.where(count >= 3, values - total / np.maximum(count, 1), 0)


def _defects(face, rgb, nrm, rgh, mtl, xyz, editable):
    """Classify PBR outliers independently from the cel albedo thresholds."""
    c = face.cfg["clean"]
    rf, gf, bf = rgb.astype(np.float32).transpose(2, 0, 1)
    lum = 0.2126 * rf + 0.7152 * gf + 0.0722 * bf
    rg, gb = rf - gf, gf - bf
    sx, sy, sz = xyz.transpose(2, 0, 1)
    sx = sx - face.mid
    dev = np.linalg.norm(nrm.astype(np.float32) - np.array([128, 128, 255], np.float32), axis=2)
    rough = rgh.astype(np.float32) / 255
    near = np.zeros_like(editable)
    if c["clean_glasses_projection"]:
        near = _projection_mask(face, xyz, editable, c.get("glasses_band_mm", 6.5))
    n_limit = c.get("normal_defect_thresh", 7.5)
    r_limit = c.get("roughness_defect_thresh", 0.72)
    if (
        face.cfg["version"] == 2
        or face.cfg["rig"]["shader_mode"] == "stylized-pbr"
        or not c["stylized_porcelain_flatten"]
    ):
        # A curved normal map and globally satin finish are valid skin. Use
        # local evidence for scars and glossy rings, independent of skin tone.
        radius = max(1, int(c.get("local_radius_px", 5)))
        nr = _local_residual(dev, editable, radius)
        rr = _local_residual(rough, editable, radius)
        lr = _local_residual(lum, editable, radius)
        normal = editable & (nr >= n_limit)
        gloss = editable & (rough < r_limit) & (rr < -c.get("roughness_drop", 0.12))
        glasses = near & ((lr < -c.get("glasses_lum_drop", 6.5)) | (nr > 4) | (rr < -0.06))
        hair = editable & (lr < -c.get("forehead_lum_drop", 6.5)) & ((nr > 4) | (rr < -0.06))
        speck = editable & (_local_residual(mtl.astype(np.float32), editable, radius) > 24)
    else:
        # Original matte reference palette. Keep both blush fields intact.
        ref = editable & (dev < 3) & (rough > 0.82) & (sz > 1285) & (sz < 1330) & (sy < -175) & (lum > 215)
        baseline = float(np.median(lum[ref])) if ref.any() else 227.0
        blush = (
            editable
            & (sz >= 1320)
            & (sz <= 1358)
            & (abs(sx) >= 24)
            & (abs(sx) <= 66)
            & (sy < -172)
            & (rf >= 226)
            & (rg >= 17.5)
            & (gb <= 9.5)
            & (dev < 6)
        )
        normal = editable & (dev >= n_limit)
        glasses = (
            near
            & ~blush
            & (sy < -165)
            & (sz > 1310)
            & (sz < 1415)
            & (
                (lum < baseline - c.get("glasses_lum_drop", 6.5))
                | (rg < c.get("glasses_rg_min", 15.5))
                | (gb > c.get("glasses_gb_max", 10.5))
                | (dev >= 5)
            )
        )
        gloss = editable & ~blush & (rough < r_limit) & ((lum < baseline - 8.5) | (rg < 15) | (gb > 10.5))
        zone = (
            (sz >= c.get("forehead_z_mm", 1384))
            | (abs(sx) >= c.get("temple_x_mm", 62))
            | (sy >= c.get("rear_y_mm", -166))
        )
        hair = (
            editable
            & zone
            & (
                (lum < baseline - c.get("forehead_lum_drop", 6.5))
                | (rf < 230)
                | (rg < 14)
                | (dev >= 5)
                | (rough < 0.76)
            )
        )
        speck = editable & ((lum < 208) | ((gb > 12.5) & (rg < 15)))
    signals = {"normal": normal, "glasses": glasses, "rough_bleed": gloss, "hair": hair, "speck": speck}
    mask = dilate_mask(np.logical_or.reduce(list(signals.values())), c.get("defect_dilate_px", 3)) & editable
    return mask, {f"sig_{name}_texels": int(m.sum()) for name, m in signals.items()}


def defect_inpaint(rgb, nrm, rgh, mtl, mask, domain):
    """Repair only flagged texels in place, with exact known-pixel boundaries."""
    if not mask.any():
        return
    maps = np.dstack((rgb, nrm, rgh, mtl))
    repaired = harmonic_inpaint(maps, mask, domain)
    use = mask & domain
    rgb[use] = repaired[use, :3]
    nrm[use] = repaired[use, 3:6]
    rgh[use] = repaired[use, 6]
    mtl[use] = repaired[use, 7]


def _diagnostics(folder, before, after, changed, protected):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    overlay = before.copy()
    overlay[changed] = before[changed] * 0.45 + np.array([255, 40, 80]) * 0.55
    overlay[protected] = before[protected] * 0.65 + np.array([40, 220, 120]) * 0.35
    for name, image in (("before", before), ("after", after), ("mask_overlay", overlay)):
        (folder / f"uv_{name}.png").write_bytes(encode_png(image))


def _skin_repair(face, maps, skin, xyz, other, diag_dir):
    rgb, nrm, _, _ = maps
    h, w = skin.shape
    c = face.cfg["clean"]
    eye = face.cfg["eye"]
    wall, eye_xyz = rasterize_uv_triangles(face.me, face.eye_wall, w, h, face.src)
    protected = set(face.lip)
    for _ in range(int(c.get("lip_protect_rings", 1))):
        protected.update({j for i in protected for j in face.adj[i]} & set(face.skin))
    lips, _ = rasterize_uv_triangles(face.me, protected, w, h)
    gutter = dilate_mask(skin, int(c.get("gutter_px", 2))) & ~other & ~skin & ~wall
    yy, xx = np.nonzero(skin | gutter)
    if not len(yy):
        raise ValueError("No face UV coverage")
    # Keep the legacy crop origin. Changing the alignment by even one
    # texel changes how samples pair at the coarse pyramid levels.
    pad = 8
    crop = np.s_[
        max(0, yy.min() - pad) : min(h, yy.max() + 1 + pad),
        max(0, xx.min() - pad) : min(w, xx.max() + 1 + pad),
    ]
    crgb, cnrm, crgh, cmtl = (v[crop] for v in maps)
    before = crgb.copy() if diag_dir else None
    nose = face.cfg["head"].get("nose", face.cfg["parts"].get("head"))
    fixed = dilate_mask(lips[crop], 1) | wall[crop] | other[crop]
    if nose is not None:
        fixed |= np.linalg.norm(xyz[crop] - np.asarray(nose, np.float32), axis=2) <= c.get(
            "nose_protect_mm", 4.5
        )
    editable = skin[crop] & ~fixed
    mask, stats = _defects(face, crgb, cnrm, crgh, cmtl, xyz[crop], editable)
    domain = skin[crop] & ~wall[crop] & ~other[crop]
    if c["stylized_porcelain_flatten"]:
        # The finish replaces the other three channels in the next pass.
        crgb[:] = harmonic_inpaint(crgb, mask, domain)
    else:
        defect_inpaint(crgb, cnrm, crgh, cmtl, mask, domain)

    if c["clean_sclera"] and wall.any():
        white = np.array(eye.get("ivory", c.get("sclera", [253, 250, 247])))
        shade = np.array(eye.get("upper_shade", c.get("sclera_shadow", [231, 231, 236])))
        z = eye_xyz[wall, 2]
        mid = eye["pole"][2] if "pole" in eye else float(np.median(z))
        rgb[wall] = np.rint(mix(white, shade, ramp(mid - 7, mid + 22, z))).astype(np.uint8)
        nrm[wall] = (128, 128, 255)
        stats["sclera_texels"] = int(wall.sum())
    if gutter.any():
        zone = (skin | wall | gutter)[crop] & ~other[crop]
        crgb[:] = harmonic_inpaint(crgb, gutter[crop], zone, levels=3)
    if diag_dir:
        _diagnostics(diag_dir, before, crgb, mask, fixed)
    stats.update(
        defect_texels=int(mask.sum()), defect_share=round(float(mask.sum()) / max(1, int(editable.sum())), 4)
    )
    return stats


def _tint_parts(face, maps):
    rgb, nrm, rgh, mtl = maps
    h, w = rgh.shape
    stats = {}
    for name, spec in face.cfg["clean"].get("part_tints", {}).items():
        ids = face.region(name)
        if not ids:
            continue
        mask, _ = rasterize_uv_triangles(face.me, ids, w, h)
        others, _ = rasterize_uv_triangles(face.me, set(range(len(face.src))) - ids, w, h)
        mask &= ~others
        if not mask.any():
            continue
        full = dilate_mask(mask, int(spec.get("gutter_px", 1))) & ~others
        med = np.maximum(np.median(rgb[mask].astype(np.float32), axis=0), 1.0)
        target = np.asarray(spec["target_rgb"], dtype=np.float32)
        tinted = target * np.power(np.maximum(rgb[full] / med, 0.05), spec.get("contrast_gamma", 0.65))
        rgb[full] = np.clip(np.rint(tinted), 0, 255).astype(np.uint8)
        if spec.get("flatten_normal", False):
            nrm[full] = (128, 128, 255)
        for key, channel in (("roughness", rgh), ("metallic", mtl)):
            if key in spec:
                channel[full] = np.clip(round(spec[key] * 255), 0, 255)
        stats[name] = {
            "texels": int(full.sum()),
            "before_median_rgb": med.tolist(),
            "after_mean_rgb": rgb[mask].mean(0).round(1).tolist(),
        }
    return stats


def clean_pbr_maps(obj, cfg: dict, diag_dir: Path | None = None) -> dict:
    """Resolve the atlas once. Neither pass changes geometry, weights or UVs."""
    face = classify(obj, cfg)
    me = obj.data
    me.calc_loop_triangles()
    nodes = pbr_nodes(me.materials[0])
    if set(nodes) != {"rgb", "nrm", "rgh", "mtl"}:
        raise ValueError("Expected Base Color, Normal, Roughness and Metallic image maps")
    if nodes["rgb"].image.colorspace_settings.name != "sRGB" or any(n.image.is_float for n in nodes.values()):
        raise ValueError("Expected byte PBR maps with sRGB base color")
    w, h = nodes["rgb"].image.size
    if any(tuple(node.image.size) != (w, h) for node in nodes.values()):
        raise ValueError("PBR maps must have matching atlas dimensions")
    rgb = read_image_u8(nodes["rgb"].image)
    nrm = read_image_u8(nodes["nrm"].image)
    scalar = read_image_u8(nodes["rgh"].image)
    packed = nodes["rgh"] == nodes["mtl"]
    if packed:
        rgh, mtl = scalar[:, :, 1], scalar[:, :, 2]
    else:
        rgh = scalar[:, :, 0].copy()
        mtl = read_image_u8(nodes["mtl"].image)[:, :, 0].copy()
    maps = rgb, nrm, rgh, mtl
    c = face.cfg["clean"]
    repair, flatten = c["defect_inpaint"], c["stylized_porcelain_flatten"]
    stats = {
        "defect_inpaint": repair,
        "stylized_porcelain_flatten": flatten,
        "sclera_texels": 0,
        "defect_texels": 0,
        "flatten_texels": 0,
        "parts": {},
    }

    # Fused charts have authored object-space tints and exact edge padding.
    # Only apply that complete repaint when explicitly using the cel finish.
    legacy_palette = face.cfg["version"] == 1 and face.cfg["rig"]["shader_mode"] == "cel"
    if isinstance(face, LinedFace) and legacy_palette and flatten:
        if (w, h) != (c["size"], c["size"]):
            raise ValueError("Atlas dimensions differ from clean.size")
        idx, color, rough, sclera = _paint_charts(face)
        mask = np.zeros((h, w), bool)
        mask.flat[idx] = True
        stylized_porcelain_flatten(nrm, rgh, mtl, mask, c)
        rgh.flat[idx] = rough
        stats.update(flatten_texels=len(idx), skin_texels=len(idx))
        if repair:
            paint_mask = ~sclera | c["clean_sclera"]
            if diag_dir:
                y, x = np.divmod(idx, w)
                crop = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
                before = rgb[crop].copy()
            rgb.reshape(-1, 3)[idx[paint_mask]] = color[paint_mask]
            stats["painted_chart_texels"] = int(paint_mask.sum())
            stats["sclera_texels"] = int((paint_mask & sclera).sum())
            if diag_dir:
                pinned = np.zeros_like(mask)
                pinned.flat[idx[~paint_mask]] = True
                _diagnostics(diag_dir, before, rgb[crop], mask[crop] & ~pinned[crop], pinned[crop])
    elif repair or flatten:
        shell = face.shell_set
        other, _ = rasterize_uv_triangles(me, set(range(len(me.vertices))) - shell, w, h)
        if repair:
            skin, xyz = rasterize_uv_triangles(me, set(face.skin), w, h, face.src)
            stats["skin_texels"] = int(skin.sum())
            stats.update(_skin_repair(face, maps, skin, xyz, other, diag_dir))
        domain, _ = rasterize_uv_triangles(me, shell, w, h)
        domain = dilate_mask(domain, int(c.get("gutter_px", 2))) & ~other
        if repair and not flatten:
            # Skin and sclera are dielectrics. Remove metallic projection
            # noise without replacing any roughness or normal samples.
            target = int(np.clip(round(c.get("skin_metallic", 0.0) * 255), 0, 255))
            metal_noise = domain & (mtl > target + int(c.get("metallic_tolerance", 0.02) * 255))
            mtl[metal_noise] = target
            stats["metallic_noise_texels"] = int(metal_noise.sum())
        if flatten:
            stylized_porcelain_flatten(nrm, rgh, mtl, domain, c)
            stats["flatten_texels"] = int(domain.sum())
    if repair:
        stats["parts"] = _tint_parts(face, maps)
    return {
        "rgb": rgb,
        "nrm": nrm,
        "rgh": rgh,
        "mtl": mtl,
        "occlusion": scalar[:, :, 0] if packed else None,
        "nodes": tuple(nodes[k] for k in ("rgb", "nrm", "rgh", "mtl")),
        "stats": stats,
    }


def patch_glb_pbr_textures(in_glb, out_glb, *, base_png, normal_png, orm_png):
    """Replace embedded image views. Preserve all non-image payload bytes."""
    check_paths(in_glb, out_glb)
    doc = Document.read(in_glb)
    data = doc.data
    mat = data["materials"][0]
    pbr = mat["pbrMetallicRoughness"]
    replacements = {}
    for ref, payload in (
        (pbr["baseColorTexture"], base_png),
        (mat["normalTexture"], normal_png),
        (pbr["metallicRoughnessTexture"], orm_png),
    ):
        image = data["images"][data["textures"][ref["index"]]["source"]]
        image["mimeType"] = "image/png"
        replacements[image["bufferView"]] = payload
    if len(replacements) != 3:
        raise ValueError("Expected three independent PBR image views")
    original, doc.binary = doc.binary, bytearray()
    for i, view in enumerate(doc.views):
        start = view.get("byteOffset", 0)
        payload = replacements[i] if i in replacements else original[start : start + view["byteLength"]]
        doc.align()
        view.update(byteOffset=len(doc.binary), byteLength=len(payload))
        doc.binary.extend(payload)
    Path(out_glb).parent.mkdir(exist_ok=True, parents=True)
    doc.write(out_glb)
    return {
        "patched_views": len(replacements),
        "in_mb": round(Path(in_glb).stat().st_size / 2**20, 2),
        "out_mb": round(Path(out_glb).stat().st_size / 2**20, 2),
    }


def main():
    import bpy

    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "config", "out-blend"):
        ap.add_argument("--" + key, required=True, type=Path)
    for key in ("in-model", "out-model", "diag-dir"):
        ap.add_argument("--" + key, type=Path)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    if bool(args.in_model) != bool(args.out_model):
        ap.error("--in-model and --out-model must be used together")
    check_paths(*vars(args).values())
    t0 = time.monotonic()
    cfg = load_config(args.config)
    obj = open_base(args.input)
    res = clean_pbr_maps(obj, cfg, args.diag_dir)
    base, normal, rough, metal = res["nodes"]
    base_png, normal_png = encode_png(res["rgb"]), encode_png(res["nrm"])
    orm_png = None
    if args.in_model or rough == metal:
        occlusion = res["occlusion"] if res["occlusion"] is not None else np.full_like(res["rgh"], 255)
        orm_png = encode_png(np.dstack((occlusion, res["rgh"], res["mtl"])))
    args.out_blend.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.out_blend.parent) as temp:
        folder = Path(temp)
        pack_png_into_node(base, folder, base_png, "sRGB", "CleanBaseColor.png")
        pack_png_into_node(normal, folder, normal_png, "Non-Color", "CleanNormal.png")
        if rough == metal:
            pack_png_into_node(rough, folder, orm_png, "Non-Color", "CleanORM.png")
        else:
            pack_png_into_node(rough, folder, encode_png(res["rgh"]), "Non-Color", "CleanRoughness.png")
            pack_png_into_node(metal, folder, encode_png(res["mtl"]), "Non-Color", "CleanMetallic.png")
        obj["face3d_porcelain"] = cfg["clean"]["stylized_porcelain_flatten"]
        bpy.ops.wm.save_as_mainfile(filepath=str(args.out_blend.resolve()), relative_remap=False)
    patch = None
    if args.in_model:
        patch = patch_glb_pbr_textures(
            args.in_model, args.out_model, base_png=base_png, normal_png=normal_png, orm_png=orm_png
        )
    print(
        "CLEAN_SUMMARY",
        json.dumps(
            {
                "seconds": round(time.monotonic() - t0, 2),
                "out_blend": str(args.out_blend),
                "glb_patch": patch,
                **res["stats"],
            }
        ),
    )


if __name__ == "__main__":
    main()
