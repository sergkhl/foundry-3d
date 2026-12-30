"""Measurements on the packed facial surface and decoded oral charts."""

import numpy as np
from portrait import SMILE


def front_faces(points, triangles, origin, size, span):
    """Return one visible triangle index per orthographic pixel, or -1.

    Treat both sides as occluders. Only the nearest triangle at a sample
    can contribute to the visible area. Include skin and the wet return
    of the lip so a tooth hidden behind either cannot count as exposed.
    """
    width, height = size
    p = (points - origin) * (height / span) * [1, -1, 1]
    p[:, :2] += (np.array(size) - 1) * 0.5
    tri = p[triangles]
    lo = np.maximum(0, np.ceil(tri[:, :, :2].min(1)).astype(int))
    hi = np.minimum(size, np.floor(tri[:, :, :2].max(1)).astype(int) + 1)
    inside = np.all(hi > lo, axis=1)
    lo, hi, tri = lo[inside], hi[inside], tri[inside]
    spans = hi - lo
    counts = spans.prod(1)
    ids = np.repeat(np.arange(len(counts)), counts)
    k = np.arange(len(ids)) - np.repeat(counts.cumsum() - counts, counts)
    x = lo[ids, 0] + k % spans[ids, 0]
    y = lo[ids, 1] + k // spans[ids, 0]
    a, b, c = tri.transpose(1, 0, 2)
    e, f = b - a, c - a
    dx, dy = x - a[ids, 0], y - a[ids, 1]
    det = (e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])[ids]
    ok = abs(det) > 1.0e-10
    det[~ok] = 1
    u = (dx * f[ids, 1] - dy * f[ids, 0]) / det
    v = (dy * e[ids, 0] - dx * e[ids, 1]) / det
    ok &= (u >= 0) & (v >= 0) & (u + v <= 1)
    address = (y * width + x)[ok]
    z = (a[ids, 2] + u * e[ids, 2] + v * f[ids, 2])[ok]
    front = np.full(width * height, -np.inf)
    np.maximum.at(front, address, z)
    # Exactly one hit per sample, including projected shared edges.
    closest = front[address] == z
    hits = np.full(width * height, -1, int)
    hits[address[closest]] = np.flatnonzero(inside)[ids[ok][closest]]
    return hits.reshape(height, width)


def projected_areas(points, triangles, groups, origin):
    """Trace parallel rays through an 80 mm square at 0.25 mm spacing."""
    step = 0.25
    hits = front_faces(points, triangles, origin, (320, 320), 0.08)
    visible = triangles[hits[hits >= 0]]
    return {
        name: float(np.isin(visible, groups[name]).all(1).sum() * step**2)
        for name in ("MaxillaryArch", "MandibularArch", "Tongue", "MouthCavity")
    }


def measure(mesh, groups, landmarks):
    attrs, tri, morphs = mesh
    p = attrs["POSITION"].astype(float)
    face = landmarks["face"]
    c = np.array(face["mouthCenter"])
    eyes = np.array([landmarks["joints"][side + "Eye"] for side in ("left", "right")])
    eye_y = eyes[:, 1].mean()
    width = np.ptp(p[groups["UpperLidLeft"], 0])
    mouth = np.ptp(p[groups["UpperContact"], 0])
    ratio = (p[:, 1].max() - eye_y) / (eye_y - face["chin"][1])
    shapes = {"neutral": {}, "smile": SMILE, "jawOpen": {"jawOpen": 1}}
    area = {}
    for name, selection in shapes.items():
        q = p + sum(morphs[key] * gain for key, gain in selection.items())
        area[name] = projected_areas(q, tri, groups, c)
    # Allow subpixel light through the crease, but no open slit at rest.
    if sum(area["neutral"].values()) > 0.5 or area["smile"]["MaxillaryArch"] < 60:
        raise ValueError(f"Lost lip seal or smile aperture: {area}")
    for name, minimum in zip(
        ("MaxillaryArch", "MandibularArch", "Tongue", "MouthCavity"), (95, 15, 86, 125), strict=True
    ):
        if area["jawOpen"][name] < minimum:
            raise ValueError(f"Occluded {name} in jawOpen: {area}")
    spacing = np.ptp(eyes[:, 0]) / width
    if not (0.94 < ratio < 1.06 and 1.85 < spacing < 2.16 and 0.73 < mouth / np.ptp(eyes[:, 0]) < 0.9):
        raise ValueError("Facial landmark proportions")
    if morphs["jawOpen"][groups["MaxillaryArch"]].any():
        raise ValueError("Upper teeth move with jaw")
    for name in ("MandibularArch", "Tongue"):
        if morphs["jawOpen"][groups[name], 1].mean() >= -0.002:
            raise ValueError(f"{name} does not descend with the jaw")
    return {
        "eyeCrownOverChinEye": float(ratio),
        "ipdMm": float(np.ptp(eyes[:, 0]) * 1000),
        "eyeWidthMm": float(width * 1000),
        "mouthWidthMm": float(mouth * 1000),
        "visibleAreaMm2": area,
    }


def oral_materials(mesh, groups, maps):
    """Sample the delivered colour, roughness and masks on actual triangles."""
    attrs, tri, _ = mesh
    result = {}
    for name in ("MaxillaryArch", "MandibularArch", "Tongue", "MouthCavity"):
        use = np.isin(tri, groups[name]).all(1)
        uv = attrs["TEXCOORD_0"][tri[use]].mean(1)

        def sample(img, uv=uv):
            x, y = np.clip((uv * len(img)).astype(int), 0, len(img) - 1).T
            return img[y, x]

        if not len(uv) or sample(maps["tint"]).any():
            raise ValueError(f"Missing or tinted oral chart: {name}")
        color = sample(maps["albedo"])[:, :3].astype(float)
        rough = sample(maps["orm"])[:, 1].astype(float) / 255
        info = {"tintMax": 0, "meanRGB": color.mean(0).round(2).tolist()}
        if name.endswith("Arch"):
            enamel = np.linalg.norm(color - [230, 223, 214], axis=1) < 16
            rose = np.linalg.norm(color - [179, 103, 100], axis=1) < 16
            if enamel.mean() < 0.33 or rose.mean() < 0.08 or abs(rough[enamel].mean() - 0.25) > 0.04:
                raise ValueError(f"Incorrect enamel or gum paint: {name}")
            info["enamelRoughness"] = float(rough[enamel].mean())
            info["enamelRGB"] = np.median(color[enamel], axis=0).tolist()
            info["gumRGB"] = np.median(color[rose], axis=0).tolist()
        elif name == "Tongue":
            if np.linalg.norm(color.mean(0) - [156, 83, 82]) > 22:
                raise ValueError("Incorrect tongue paint")
        elif color[:, 0].min() < 38 or (color[:, 0] - color[:, 1]).mean() < 27:
            raise ValueError("Black or desaturated oral cavity")
        result[name] = info
    return result
