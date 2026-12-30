"""Surface registration in head-local metres for both protagonist binds.

The two modular skulls have different statures and cranial dimensions. Fit
the bone-local frame once, before the skin bind. Apply the same transform
to gear so the sockets, cap, strip roots and spring pivots stay coincident.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .._tooling import read_glb, read_primitive, require
from .._wearable_geometry import TriangleIndex
from ._geometry import Scalp, hairline_elevation, smooth, tuck_slivers, unit

BASES = ("protagonist-masculine", "protagonist-feminine")
# Robust normal-distance fit of the registered crown against both Head
# LODs. Keep the midline invariant. Values are frozen with the landmarks.
HEAD_FITS = {
    BASES[0]: {"scale": [1, 1, 1], "offsetM": [0, 0, 0]},
    BASES[1]: {"scale": [0.9131, 0.8849, 0.8927], "offsetM": [0, 0.000267, 0.00167]},
}
CENTER = np.array([0, 0.092, -0.004])
RADII = np.array([0.080, 0.096, 0.103])
BAND_SLOPE = 0.234
BAND_Y = 0.101
GOGGLE_OFFSET = np.array([0, 0.008, 0.0015])


def _tree(p, f):
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromPolygons(p.tolist(), f.tolist(), all_triangles=True)


def _cast(tree, center, directions):
    """Return radial hit lengths, using infinity on an open edge."""
    rays = directions.tolist()
    return np.fromiter((tree.ray_cast(center, ray)[3] or np.inf for ray in rays), float, len(rays))


def _read(doc, mesh):
    attrs, faces, _ = read_primitive(doc, mesh)
    return attrs["POSITION"].astype(float), faces


def _nearest(tree, points):
    hits, normals, _, _ = zip(*(tree.find_nearest(p) for p in points.tolist()), strict=True)
    return np.array(hits), np.array(normals)


def _spring_scale(positions, faces, reach, obstacles):
    """Bound each moving corner against a common plane per triangle pair.

    A skinned triangle stays inside the convex hull of its three corner
    spheres. The two face normals and nine edge cross products suffice for
    the static pair. Choose the plane retaining the most of the proposed
    motion, then reduce only corners that could reach the obstacle.
    """
    scale = np.ones(len(positions))
    active = faces[(reach[faces] > 0).any(axis=1)]
    vertices = positions[active]
    extent = reach[active, None]
    pairs = TriangleIndex(obstacles).pairs((vertices - extent).min(1), (vertices + extent).max(1))
    for i, j in pairs:
        p, q = vertices[i], obstacles[j]
        a, b = p - np.roll(p, 1, axis=1), q - np.roll(q, 1, axis=1)
        axes = np.concatenate(
            (
                np.cross(a[:, 0], a[:, 1])[:, None],
                np.cross(b[:, 0], b[:, 1])[:, None],
                np.cross(a[:, :, None], b[:, None]).reshape(len(p), 9, 3),
            ),
            axis=1,
        )
        axes /= np.maximum(np.linalg.norm(axes, axis=2, keepdims=True), 1e-18)
        u, v = p @ axes.swapaxes(1, 2), q @ axes.swapaxes(1, 2)
        distances = np.concatenate((v.min(1, keepdims=True) - u, u - v.max(1, keepdims=True)), axis=2)
        ratio = distances / np.maximum(extent[i], 1e-12)
        best = ratio.min(1).argmax(1)
        allowed = ratio[np.arange(len(i)), :, best]
        require(allowed.min() > 0, "Spring bind starts inside an obstacle")
        np.minimum.at(scale, active[i], allowed)
    return scale


def _contact_weights(triangles, other):
    """Barycentrics at a triangle intersection, including an edge of either surface.

    One end of a chord can touch the helix while the other touches the
    webbing. Moving the entire chord back and forth never clears both.
    """

    def dot(a, b):
        return (a * b).sum(-1)

    def edge_hits(left, right):
        a = left
        u = np.roll(left, -1, axis=1) - a
        o = right[:, :1]
        e1, e2 = (right[:, j : j + 1] - o for j in (1, 2))
        h = np.cross(u, e2)
        det = dot(e1, h)
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=abs(det) > 1e-18)
        q = np.cross(a - o, e1)
        x = dot(a - o, h) * inv
        y = dot(u, q) * inv
        t = dot(e2, q) * inv
        mask = (inv != 0) & (t >= 0) & (t <= 1) & (x >= 0) & (y >= 0) & (x + y <= 1)
        return t * mask, mask, np.stack((1 - x - y, x, y), axis=2) * mask[..., None]

    t, mask, _ = edge_hits(triangles, other)
    _, _, bary = edge_hits(other, triangles)
    weights = mask - t + np.roll(t, 1, axis=1) + bary.sum(1)
    total = weights.sum(1, keepdims=True)
    return np.where(total > 0, weights / np.maximum(total, 1), 1 / 3)


def _cap_object(p, f, uv):
    import bpy

    data = bpy.data.meshes.new("Scalp_Cap")
    data.from_pydata((p[:, [0, 2, 1]] * [1, -1, 1]).tolist(), [], f.tolist())
    data.update()
    layer = data.uv_layers.new(name="UVMap")
    st = uv[f.ravel()] * [1, -1] + [0, 1]
    layer.data.foreach_set("uv", st.astype(np.float32).ravel())
    obj = bpy.data.objects.new(data.name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.hide_render = True
    return obj


class Registration:
    def __init__(self, library: Path, *, load=read_glb):
        self.physical_heads = {}
        self.trees = {}
        self.bodies = {}
        self.geometry = {}
        for base in BASES:
            folder = library / "bases" / base
            landmarks = json.loads((folder / "landmarks.json").read_text())
            pivot = np.array(landmarks["joints"]["head"])
            require(
                np.allclose(pivot, landmarks["sockets"]["Socket_Head"]["worldPos"], atol=1e-6, rtol=0),
                "Socket_Head and head pivot disagree",
            )
            if base == BASES[0]:
                self.head = pivot
                self.brow = np.asarray(landmarks["face"]["browCenter"]) - pivot
            for tier in ("desktop", "mobile"):
                key = base.replace("-", "_")
                doc = load(folder / f"{key}_{tier}.glb")
                p, f = _read(doc, "Head")
                fit = HEAD_FITS[base]
                # Nonuniform scaling can change which point is nearest.
                # Retain the original surface for physical distance checks.
                self.physical_heads[base, tier] = _tree(p - pivot, f)
                p = (p - pivot - fit["offsetM"]) / fit["scale"]
                self.trees[base, tier] = _tree(p, f)
                self.geometry[self.trees[base, tier]] = p[f]
                p, f = _read(doc, "Body")
                p = (p - pivot - fit["offsetM"]) / fit["scale"]
                self.bodies[base, tier] = _tree(p, f)
                self.geometry[self.bodies[base, tier]] = p[f]
        self.reference = self.trees[BASES[0], "desktop"]
        self.scalp = Scalp(CENTER, RADII, sampler=self._sample)
        self._fit_cap(library, load)
        self.gear = {}
        self.bands = {}
        for tier in ("desktop", "mobile"):
            helmet = library / "wearables/explorer-helmet" / f"explorer_helmet_{tier}.glb"
            doc = load(helmet)
            p, f = _read(doc, "Helmet_Shell")
            q, g = _read(doc, "Helmet_Visor")
            shell = _tree(np.vstack((p, q)), np.vstack((f, g.astype(int) + len(p))))
            self.geometry[shell] = np.vstack((p[f], q[g]))
            goggles = library / "wearables/forehead-goggles" / f"forehead_goggles_{tier}.glb"
            p, f = _read(load(goggles), "Forehead_Goggles")
            strap = _tree(p + GOGGLE_OFFSET, f)
            self.gear[tier] = (shell, strap)
            self.geometry[strap] = p[f] + GOGGLE_OFFSET
            # Use the actual inner edge breakpoints for each tessellation.
            x, y, z = np.unique(p, axis=0).T
            border = (np.abs(y - BAND_SLOPE * z - BAND_Y + 0.0085) < 1e-5) & (x >= -1e-6)
            a = np.arctan2(x[border], z[border])
            dirs = unit(np.column_stack((np.sin(a), BAND_SLOPE * np.cos(a), np.cos(a))))
            wall = _cast(strap, GOGGLE_OFFSET + [0, BAND_Y, 0], dirs)
            inner = abs(np.hypot(x[border], z[border]) - wall * np.hypot(dirs[:, 0], dirs[:, 2])) < 0.0001
            self.bands[tier] = np.sort(a[inner & (a > 0.60)])

    def _sample(self, directions):
        distance = _cast(self.reference, CENTER, directions)
        # Outside the cranial dome some hanging ends aim through open
        # neck loops. Use the neck-independent transported frame there.
        radii = 1 / np.linalg.norm(directions / RADII, axis=1)
        distance = np.where(np.isfinite(distance), distance, radii)
        return CENTER + distance[:, None] * directions, unit(directions / RADII**2)

    def _fit_cap(self, library, load):
        # Keep the shared bake's topology, UVs and geodesic distances.
        # Slide its straight frontal edge along the skull to follow the
        # follicles, easing out the displacement well before the crown.
        folder = library / "bases" / BASES[0]
        path = folder / "protagonist_masculine_scalp_cap.glb"
        a, f, _ = read_primitive(load(path), "Scalp_Cap")
        require("_HAIR_GROWTH" in a and "_RADIAL_OFFSET_M" in a, "Missing shrinkwrap bake")
        p = a["POSITION"].astype(float) - self.head
        x, y, z = (p - CENTER).T
        yaw = np.rad2deg(np.arctan2(x, z))
        elev = np.rad2deg(np.arctan2(y, np.hypot(x, z)))
        influence = smooth(49, 30, abs(yaw)) * smooth(0.156, 0.129, p[:, 1])
        mask = influence > 0
        rim = np.rad2deg(np.arctan2(0.037, np.hypot(x, z)))
        new = elev + influence * (hairline_elevation(yaw) + 3.5 - rim)
        p[mask] = self.scalp.trace(yaw[mask], new[mask])[0]
        self.cap = self.seat(p, cap=True)
        self.faces = f.astype(np.uint32)
        self.growth = a["_HAIR_GROWTH"].ravel().astype(float)
        self.uv = a["TEXCOORD_0"].astype(float)
        self.surface = _cap_object(self.cap, self.faces, self.uv)

    def seat(self, p, *, cap=False):
        """Intersect the four physical seating intervals along a common normal."""
        anchor, n = _nearest(self.reference, p)
        direction = unit(anchor - CENTER)
        axis = unit(0.5 * n + 0.5 * unit(direction / RADII**2))
        low, high = (-np.inf, np.inf)
        for (base, _), tree in self.trees.items():
            closest, normal = _nearest(tree, anchor)
            scale = np.asarray(HEAD_FITS[base]["scale"])
            factor = np.maximum((axis * normal).sum(1), 0.1) / np.linalg.norm(normal / scale, axis=1)
            d = ((closest - anchor) * normal).sum(1) / np.maximum((axis * normal).sum(1), 0.1)
            low = np.maximum(low, d + (0.00041 if cap else 0.00038) / factor)
            high = np.minimum(high, d + (0.00149 if cap else 0.00239) / factor)
        return anchor + axis * ((low + high) * 0.5)[:, None]

    def clearance(self):
        return {
            "geometryStyle": "cards",
            "sourceHeadM": self.head.tolist(),
            "headFits": HEAD_FITS,
            "foreheadOffsetM": GOGGLE_OFFSET.tolist(),
            "foreheadPitchRad": 0.0,
            "crownRadiusM": float(np.max(abs(self.cap[:, 0]))),
            "browZ": float(self.brow[2]),
            "helmetSafeTuck": 1.0,
        }

    def spring_scale(self, tier, poses, faces, motion):
        """Limit travel in the neutral pose and both equipment poses."""
        # Transform a spherical travel bound into either nonuniform head
        # frame and back. Reserve an extra margin for float32 delivery.
        stretch = max(max(f["scale"]) / min(f["scale"]) for f in HEAD_FITS.values())
        radius = motion * stretch * 1.04 + np.where(motion > 0, 0.000001, 0.0)
        skin = [self.geometry[table[base, tier]] for base in BASES for table in (self.trees, self.bodies)]
        limits = []
        for p, travel, item in zip(poses, radius, (None, *self.gear[tier]), strict=True):
            obstacles = np.vstack(skin if item is None else [*skin, self.geometry[item]])
            limits.append(_spring_scale(p, faces, travel, obstacles))
        return np.minimum.reduce(limits)

    def dress(self, positions, roots, cards):
        """Seat roots in the tangent plane, preserving the radial strip profiles."""
        p = positions.copy()
        first = 0
        attached = roots.copy()
        flatten = []
        for card in cards:
            cols = card.columns
            stop = first + cols * card.seated_rows
            attached[first:stop] = True
            if card.region == "earline":
                # Stop the lower edge just above the actual helix. A
                # nearest-point correction alone can wrap it onto the
                # ear, or push several neighbours away from the scalp.
                strip = p[first + cols : first + len(card.points) * cols].reshape(-1, cols, 3)
                edge = strip[np.arange(len(strip)), strip[:, :, 1].argmin(axis=1)]
                z = edge[:, 2] * 1000
                helix = np.interp(
                    z,
                    [-45, -32, -26, -17, -8, 0, 8, 14, 21, 35],
                    [62, 91, 94, 95.7, 96.3, 95.7, 94, 91.5, 85, 72],
                )
                edge[:, 1] = np.maximum(edge[:, 1], helix * 0.001)
                strip[np.arange(len(strip)), strip[:, :, 1].argmin(axis=1)] = edge
            if card.region == "front_loc":
                # A round section cannot be projected to a plane without
                # folding. Flatten the first rings into narrow ellipses,
                # retaining a small signed thickness on either side of
                # the seated guide. Release past the last seated ring.
                center = card.points[: card.seated_rows]
                rings = p[first:stop].reshape(len(center), cols, 3)
                normal = unit((center - CENTER) / RADII**2)
                height = ((rings - center[:, None]) * normal[:, None]).sum(2)
                rings -= normal[:, None] * height[..., None]
                scale = 0.00027 / np.maximum(abs(height).max(1), 1e-6)
                flatten.append(
                    (
                        slice(first, stop),
                        (normal[:, None] * (height * scale[:, None])[..., None]).reshape(-1, 3),
                    )
                )
            elif card.profile in ("tube", "cross"):
                # Normal projection alone collapses a tubular root onto
                # one line when a long lock leaves the skull tangentially.
                origin = card.points[0]
                n = unit((origin - CENTER) / RADII**2)
                side = np.cross(n, card.points[1] - origin)
                if np.linalg.norm(side) < 1e-6:
                    side = np.cross(n, np.eye(3)[abs(n).argmin()])
                side = unit(side)
                tangent = np.cross(n, side)
                if card.profile == "tube":
                    theta = np.arange(cols) % card.sides * (2 * np.pi / card.sides)
                else:
                    theta = np.array([1, 5, 3, 7]) * (np.pi / 4)
                frame = side * np.cos(theta[:, None]) + tangent * np.sin(theta[:, None])
                end = first + cols
                # Keep the phase nearest the transported first free row.
                if np.sum((p[end : end + cols] - card.points[1]) * frame) < 0:
                    frame *= -1
                p[first:end] = origin + frame * (card.width * 0.145)
            first += cols * len(card.points)
        p[attached] = self.seat(p[attached])
        for section, thickness in flatten:
            p[section] += thickness
        for tree in self.trees.values():
            q, n = _nearest(tree, p)
            clearance = ((p - q) * n).sum(1)
            deficit = np.maximum(0.0008 - clearance, 0)
            deficit[attached] = 0
            p += n * deficit[:, None]
        return p

    def helmet(self, p, tier, roots):
        """Nest the crown inside the dome, passing long locks through its lower ring."""
        shell, _ = self.gear[tier]
        y = p[:, 1]
        axis = unit(p - CENTER)
        hit = _cast(shell, CENTER, axis)
        body = _cast(self.reference, CENTER, axis)
        clearance = np.where(np.isfinite(body), np.maximum(0.002, hit - body - 0.0008), 0.024)
        height = np.linalg.norm(p - CENTER, axis=1) - body
        # A soft knee leaves roots and already snug strips in place.
        compress = np.maximum(0, height - 0.58 * clearance)
        offset = compress**2 / (0.42 * clearance + compress)
        crown = axis * np.where(np.isfinite(hit), offset, 0)[:, None]
        # Preserve the drape and free ends below the neck opening. The
        # rear of the ring is narrower than the widest part of the dome.
        x, _, z = p.T
        a = np.abs(np.arctan2(x, z))
        radius = np.hypot(x, z)
        ring = np.interp(
            a, np.deg2rad([0, 44, 64, 85, 118, 145, 180]), [0.141, 0.109, 0.098, 0.094, 0.093, 0.095, 0.097]
        )
        opening = ring + 0.011 * smooth(0.035, 0.061, y)
        amount = np.maximum(0, radius - opening + 0.006)
        tuck = amount**2 / (0.006 + amount)
        neck = np.column_stack((x, np.zeros_like(x), z)) / np.maximum(radius, 1e-8)[:, None]
        neck *= (tuck * smooth(-0.046, 0.008, y))[:, None]
        blend = smooth(0.061, 0.098, y)[:, None]
        q = p - blend * crown - (1 - blend) * neck
        q[roots] = p[roots]
        return q

    def goggles(self, p, tier, roots, cards):
        """Fit the underlayers to the contact strip and compress only nearby sections."""
        _, strap = self.gear[tier]
        x, y, z = (p - GOGGLE_OFFSET).T
        radius = np.hypot(x, z)
        angle = np.abs(np.arctan2(x, z))
        band = np.abs(y - BAND_Y - BAND_SLOPE * z)
        origin = GOGGLE_OFFSET + [0, BAND_Y, 0]
        direction = unit(np.column_stack((x, BAND_SLOPE * z, z)))
        wall = _cast(strap, origin, direction) * np.hypot(direction[:, 0], direction[:, 2])
        wall = np.where(np.isfinite(wall), wall, 0.112)
        front = smooth(0.87, 0.50, angle)
        wall += (np.minimum(wall, 0.113) - wall) * front
        strength = smooth(0.048 + 0.031 * front, 0.019 + 0.024 * front, band)
        excess = np.maximum(0, radius - wall + 0.005 + 0.002 * front)
        compression = (excess**2 / (0.004 + excess)) * strength
        radial = np.column_stack((x, np.zeros_like(x), z)) / np.maximum(radius, 1e-8)[:, None]
        compression[roots] = 0
        q = p - radial * compression[:, None]
        start = 0
        for card in cards:
            end = start + len(card.points) * card.columns
            if card.region == "brush":
                # Match the vertices of the inner webbing. Leave a subpixel
                # depth bias to avoid z-fighting. The first row stays rooted.
                section = q[start:end].reshape(-1, 3, 3)
                phi = self.bands[tier]
                count = len(section) - 1
                # Cross the centre seam of the webbing very slightly so
                # an exactly axial ray cannot fall between two open edges.
                a = np.r_[phi, np.pi + 0.009]
                while len(a) < count:
                    i = np.diff(a).argmax()
                    a = np.insert(a, i + 1, (a[i] + a[i + 1]) / 2)
                require(len(a) == count, "Webbing subdivision exceeds reserved brush rows")
                a *= np.sign(section[0, 1, 0])
                rays = unit(np.column_stack((np.sin(a), BAND_SLOPE * np.cos(a), np.cos(a))))
                wall = _cast(strap, origin, rays)
                center = origin + (wall - 0.00008)[:, None] * rays
                v = np.sign(section[3, 2, 1] - section[3, 0, 1])
                section[1:] = center[:, None] + np.array([[0, -0.0063, 0], [0, 0, 0], [0, 0.0063, 0]]) * v
            start = end
        return q

    def resolve(self, p, faces, tier, roots, seams, gear=None, *, rest=None):
        """Resolve triangle contacts and aspect ratios with shared seam constraints."""
        heads = [self.trees[base, tier] for base in BASES]
        copies = np.vstack(seams) if seams else np.empty((0, 2), dtype=int)
        for iteration in range(112):
            mesh = _tree(p, faces)
            contacts = [(tree, mesh.overlap(tree)) for tree in heads]
            if gear:
                contacts.append((gear, mesh.overlap(gear)))
            hits = sum(len(pairs) for _, pairs in contacts)
            a, b, c = p[faces].transpose(1, 0, 2)
            area = np.cross(b - a, c - a)
            size = np.linalg.norm(area, axis=1)
            length2 = np.maximum.reduce([np.sum(d * d, axis=1) for d in (a - b, b - c, c - a)])
            poor = size < 0.014 * length2
            if not (hits or poor.any()):
                if rest is None:
                    break
                fractions = tuck_slivers(rest, p, faces, minimum=0.0118)
                poor = fractions > 0
                if not poor.any():
                    break
                # Correct the offending triangle at the witness weight,
                # applying only the corresponding end-pose displacement.
                idx = faces[poor]
                t = fractions[poor]
                original = rest[idx]
                final = p[idx]
                a, b, c = (original + (final - original) * t[:, None, None]).transpose(1, 0, 2)
                area[poor] = np.cross(b - a, c - a)
                size[poor] = np.linalg.norm(area[poor], axis=1)
                delta = original - np.roll(original, 1, axis=1)
                before = np.sum(delta * delta, axis=2).max(1)
                length2[poor] = (1 - t) * before + t * length2[poor]
                jacobian = t
            else:
                jacobian = 1.0
                a, b, c = p[faces[poor]].transpose(1, 0, 2)
            if poor.any():
                idx = faces[poor]
                gradients = np.cross(np.stack((b - c, c - a, a - b), axis=1), unit(area[poor])[:, None])
                gradients[roots[idx]] = 0
                deficit = np.maximum(0.021 * length2[poor], 4e-9) - size[poor]
                step = deficit / np.maximum(jacobian * np.sum(gradients**2, (1, 2)), 1e-10)
                np.add.at(p, idx, gradients * np.minimum(step, 0.12)[:, None, None])
            for tree, contact in contacts:
                if not contact:
                    continue
                left, right = np.asarray(contact).T
                idx = faces[left]
                tri = p[idx]
                other = self.geometry[tree][right]
                weight = _contact_weights(tri, other)
                point = (tri * weight[..., None]).sum(1)
                weight[roots[idx]] = 0
                if tree is gear:
                    normal = CENTER - point
                    if gear is self.gear[tier][1]:
                        normal[:, 1] = 0
                    else:
                        normal[:, 1] *= smooth(0.05, 0.096, point[:, 1])
                else:
                    normal = np.cross(other[:, 1] - other[:, 0], other[:, 2] - other[:, 0])
                amount = 0.00084 if iteration < 12 else 0.00039 if iteration < 64 else 0.00019
                delta = unit(normal) * amount / np.maximum((weight**2).sum(1, keepdims=True), 0.09)
                corrections = np.zeros_like(p)
                count = np.zeros(len(p))
                np.add.at(corrections, idx, delta[:, None] * weight[..., None])
                np.add.at(count, idx, weight > 0.18)
                p += corrections / np.maximum(count, 1)[:, None]
            p[copies] = p[copies].mean(1, keepdims=True)
        require(not (hits or poor.any()), f"Unresolved {tier} contacts or slivers: {hits}, {poor.sum()}")
        return p
