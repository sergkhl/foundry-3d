"""UV-guided repair and deformation fields for a welded mouth and integrated lash.

The supplied chart samples determine which vertex slots can be reused.
All poses are returned to the common face writer in millimetres.
"""

from __future__ import annotations

import itertools

import numpy as np

from ._face3d import SIDES, mix, ramp


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-10)


def blur(p, adj, indices, iterations, strength=0.5):
    if not len(indices):
        return
    dest, src = np.array([(a, b) for a in indices for b in sorted(adj[a])]).T
    count = np.bincount(dest, minlength=len(p))
    for _ in range(iterations):
        s = np.zeros_like(p)
        np.add.at(s, dest, p[src])
        p[indices] += strength * (s[indices] / count[indices, None] - p[indices])


def zipper(outer, inner, closed=True):
    """Bridge clockwise concentric loops of different resolutions without poles."""
    i = j = 0
    m, n = len(outer) - int(not closed), len(inner) - int(not closed)
    while i < m or j < n:
        a, b = outer[i % len(outer)], inner[j % len(inner)]
        if (i + 1) * n == (j + 1) * m:
            i += 1
            j += 1
            yield [b, inner[j % len(inner)], outer[i % len(outer)], a]
        elif (i + 1) * n < (j + 1) * m:
            i += 1
            yield [b, outer[i % len(outer)], a]
        else:
            j += 1
            yield [b, inner[j % len(inner)], a]


def restore_lip_boundary(h, basis):
    """Unpinch only the fused lip seam, keeping all exterior faces and UVs.

    A single source point may be on the palate AND the floor. Resolve the
    two sides from the distinct UV loops, then redistribute the degenerate
    lining between this real skin boundary and the intact back of the mouth.
    Each original vertex slot and all its skin weights survive.
    """
    import bpy

    settings = h.cfg["lining"]
    x, y, z = h.p.T
    slit = np.intersect1d(h.cavity, h.skin)
    front = h.cavity[y[h.cavity] < settings["cut_y"]]
    seam = set(slit)
    extra = set(front)
    skin_loops = np.concatenate([h.faces[f] for f in h.skin_faces])
    split = h.cfg["parts"]["lip_split_v"]
    cuts = {}
    for l in skin_loops:
        i = h.vert[l]
        if i in seam:
            cuts.setdefault((i, int(h.uv[l, 1] < split)), []).append(l)
    # Corner poles have the same x as the last sample on either lip.
    poles = set()
    for sign in (1, -1):
        tip = max((i for i in seam if sign * x[i] > 0), key=lambda i: (sign * x[i], y[i], z[i]))
        poles.add(tip)
    upper = sorted((k for k in cuts if k[1] and k[0] not in poles), key=lambda k: x[k[0]])
    lower = sorted((k for k in cuts if not k[1] and k[0] not in poles), key=lambda k: -x[k[0]])
    left, right = sorted([k for k in cuts if k[0] in poles], key=lambda k: x[k[0]])
    boundary = [left] + upper + [right] + lower
    # The 2D skin parameterization already encodes the closed lip loop.
    if len(upper) != len(lower) or len(boundary) <= len(slit):
        raise ValueError("Mouth cut does not identify a welded UV seam")
    cfg = h.cfg["mouth"]
    _, dy, mz = cfg["center"]
    width = cfg["corner"]
    samples = np.array(settings["lip_samples"]) * width / settings["lip_samples"][-1]
    profile = np.r_[-samples[:0:-1], samples]
    lips = np.r_[profile, profile[-2:0:-1]]
    sizes = [len(lips), settings["roll_samples"], settings["throat_samples"]]
    if len(boundary) != len(lips) or sum(sizes) != len(front):
        raise ValueError("Lining sample counts must match the seam and the reusable vertices")
    target, role = [], []
    for ring, n in enumerate(sizes):
        angle = np.arange(n) * 2 * np.pi / n
        u = lips / width if not ring else -np.cos(angle)
        v = np.sign(np.sin(angle)) * np.sqrt(np.maximum(0, 1 - u * u))
        xx = u * [width, width + 1.0, width + 4.4][ring]
        yy = dy + np.array([0.0, 3.1, 10.7])[ring] + [7.5, 6.7, 4.4][ring] * u**2
        zz = mz + [1.95, 1.95, 1.8][ring] * u**2 + [0.0, 1.45, 7.8][ring] * v
        if ring == 0 and h.cfg["rig"]["lip_seam"] == "sealed_recess":
            yy += cfg.get("recess_mm", 1.3) * (1 - u * u)
        target.extend(np.column_stack((xx, yy, zz)))
        role.extend(np.column_stack((np.full(n, ring), u, v)))
    target, role = np.array(target), np.array(role)

    # Match the compressed inner samples to an anatomically coherent rest
    # surface. Penalize abrupt changes across original skinning neighborhoods.
    verts = np.array(sorted(front))
    neighbors = np.array([(i, j) for i in verts for j in sorted(h.adj[i])])
    delta = target[None, :, :] - h.p[verts, None, :]
    costs = delta**2 @ np.array([1.0, 0.23, 0.30])
    assignment = np.full(len(verts), -1)
    for pair in np.argsort(costs.ravel(), kind="stable"):
        i, j = divmod(pair, len(verts))
        if assignment[i] == -1 and j not in assignment:
            assignment[i] = j
    # Fit by local exchanges using pair costs to keep old neighborhoods
    # together. The arch coordinate changes continuously from roof to floor.
    region = np.unique(neighbors)
    fixed = np.setdiff1d(region, verts)
    xyz = np.vstack((target, h.p[fixed]))
    q = np.clip(x[fixed] / width, -1, 1)
    top = z[fixed] >= mz + 1.95 * q * q - 0.5
    arc = np.where(top, 1, -1) * np.sqrt(1 - q * q)
    v = np.r_[role[:, 2], arc]
    ds = np.linalg.norm(xyz[None, :, :] - xyz[:, None, :], axis=2)
    jump = abs(v[None, :] - v[:, None])
    paircost = 2500 * np.maximum(0, 10 * jump - 1.73 * ds) ** 2 + 0.042 * ds**2
    rows = np.full(len(x), -1)
    rows[np.r_[verts, fixed]] = np.arange(len(region))
    adj = np.zeros((len(verts), len(region)))
    adj[rows[neighbors[:, 0]], rows[neighbors[:, 1]]] = 1
    for _ in range(400):
        state = np.r_[assignment, len(verts) + np.arange(len(fixed))]
        energy = costs[:, assignment] + adj @ paircost[state[:, None], assignment[None, :]]
        diff = energy - energy.diagonal()[:, None]
        swaps = diff + diff.T + 2 * adj[:, : len(verts)] * paircost[assignment[:, None], assignment[None, :]]
        i, j = np.unravel_index(np.argmin(swaps), swaps.shape)
        if swaps[i, j] > -1.0e-7:
            break
        assignment[i], assignment[j] = assignment[j], assignment[i]
    allocate = verts[np.argsort(assignment)]
    basis[allocate] = target
    rings = np.split(allocate, np.cumsum(sizes[:-1]))
    new_indices = h.vert.copy()
    for k, i in zip(boundary, rings[0]):
        new_indices[cuts[k]] = i

    # Follow the cut edge of the old palate in clockwise order.
    remove = {f for f in h.inner_faces if any(h.vert[l] in extra for l in h.faces[f])}
    back = np.setdiff1d(h.vertices(sorted(remove)), front)
    angle = np.arctan2((z[back] - mz - 2) / 14, -x[back] / 23)
    back = back[np.argsort(angle % (2 * np.pi))]
    # There are two longitudinal UV seams inside the mouth. Follow them
    # on *both* halves to prevent interpolation across the atlas cut.
    seams = [
        i
        for i in back
        if np.ptp([h.uv[l, 0] for f in h.inner_faces for l in h.faces[f] if h.vert[l] == i]) > 0.02
    ]
    left, right = sorted(seams, key=lambda i: x[i])
    back = np.roll(back, -np.flatnonzero(back == left)[0])
    divider = int(np.flatnonzero(back == right)[0])
    lining = []
    for outside, inside in itertools.pairwise(rings):
        lining.extend(zipper(outside, inside))
    last = rings[-1]
    mid = len(last) // 2
    lining.extend(zipper(last[: mid + 1], back[: divider + 1], False))
    lining.extend(zipper(np.r_[last[mid:], last[0]], np.r_[back[divider:], back[0]], False))
    rings.append(back)
    # Reparameterize the lining between the two original UV boundaries.
    # Each half of a new ring is an interpolation of matching arcs on the UV
    # chart. The back seam remains inside the original cavity texture.
    tex = {}
    for f in remove:
        for l in h.faces[f]:
            u, v = h.uv[l]
            if v >= h.cfg["parts"]["cavity_bounds"][1]:
                tex.setdefault((h.vert[l], int(u > h.cfg["parts"]["throat_split_u"])), []).append(h.uv[l])
    charts = {}
    phase = {}
    for upper_side in (0, 1):

        def edge_uv(v, upper_side=upper_side):
            return np.mean(tex.get((v, upper_side), tex.get((v, 1 - upper_side))), axis=0)

        front_uv = np.array([edge_uv(k[0]) for k in boundary])
        back_uv = np.array([edge_uv(i) for i in rings[-1]])
        for ring, t in zip(rings, [0, 0.14, 0.49, 1]):
            bphase = np.r_[
                np.linspace(0, 0.5, divider + 1), np.linspace(0.5, 1, len(back) - divider + 1)[1:-1]
            ]
            a = bphase if t == 1 else np.arange(len(ring)) / len(ring)
            first = np.column_stack(
                [np.interp(a, np.arange(len(front_uv)) / len(front_uv), r, period=1) for r in front_uv.T]
            )
            last = np.column_stack([np.interp(a, bphase, r, period=1) for r in back_uv.T])
            for j, i in enumerate(ring):
                charts[i, upper_side] = first[j] * (1 - t) + last[j] * t
                phase[i] = np.sin(a[j] * 2 * np.pi)
    # Preserve face indices as well as UVs and normals for every intact face.
    old = h.me
    old_normals = np.array([n.vector[:] for n in old.corner_normals])
    polygons, coords, custom = [], [], []
    insert = iter(lining)

    def append_lining(poly):
        branch = int(sum(phase[i] for i in poly) > 0)
        polygons.append(poly)
        coords.append([charts[i, branch] for i in poly])
        custom.append(np.zeros((len(poly), 3)))

    for i, loops in enumerate(h.faces):
        if i in remove:
            append_lining(next(insert))
        else:
            polygons.append(new_indices[loops].tolist())
            coords.append(h.uv[loops])
            custom.append(old_normals[loops])
    for poly in insert:
        append_lining(poly)
    uv, normals = np.vstack(coords), np.vstack(custom)
    me = bpy.data.meshes.new(old.name + "_Face")
    me.from_pydata([v.co[:] for v in old.vertices], [], polygons, shade_flat=False)
    me.materials.append(old.materials[0])
    me.uv_layers.new(name=old.uv_layers.active.name).data.foreach_set("uv", uv.astype(np.float32).ravel())
    me.update()
    if me.validate(verbose=True, clean_customdata=False):
        raise ValueError("Invalid mesh after lining repair")
    groups = [g.name for g in h.obj.vertex_groups]
    h.obj.data = me
    # Mesh vertex group definitions are part of Mesh in current Blender.
    for name in groups:
        if not h.obj.vertex_groups.get(name):
            h.obj.vertex_groups.new(name=name)
    for i, vert in enumerate(old.vertices):
        for group in vert.groups:
            h.obj.vertex_groups[group.group].add([i], group.weight, "REPLACE")
    h.me = me
    h.working_vert = np.array([l.vertex_index for l in me.loops])
    h.original_normals = normals
    h.new_adj = [set() for _ in basis]
    for e in me.edges:
        a, b = e.vertices
        h.new_adj[a].add(b)
        h.new_adj[b].add(a)
    if old.users == 0:
        bpy.data.meshes.remove(old)

    return allocate, role


def neighborhood(adj, start, allowed, depth):
    allowed = set(allowed)
    seen = layer = set(start)
    total = []
    for _ in range(depth):
        layer = ({b for a in layer for b in adj[a]} & allowed) - seen
        seen = seen | layer
        total.append(np.array(sorted(layer), int))
    return total


def diffuse(array, p, adj, region, iterations=25, hold=0.015):
    """Weighted Dirichlet extension into surrounding skin, in place."""
    if not len(region):
        return
    edges = np.array([(a, b) for a in region for b in sorted(adj[a])])
    dst, src = edges.T
    weights = 1 / np.maximum(0.75, np.linalg.norm(p[dst] - p[src], axis=1)) ** 1.3
    weights /= np.bincount(dst, weights, minlength=len(p))[dst]
    dst = np.searchsorted(region, dst)
    rest = array[region].copy()
    for _ in range(iterations):
        values = np.zeros_like(rest)
        np.add.at(values, dst, weights[:, None] * array[src])
        array[region] = (1 - hold) * values + hold * rest


class Mouth:
    def __init__(self, h, basis):
        self.h = h
        self.p = basis
        self.cfg = c = h.cfg["mouth"]
        self.width = c["corner"]
        self.mz = c["center"][2]
        self.inside, self.role = restore_lip_boundary(h, basis)
        self.rim = self.inside[self.role[:, 0] == 0]
        self.face = np.setdiff1d(h.skin, h.cavity)
        self.palate = np.setdiff1d(h.cavity, self.inside)
        self.teeth = h.indices["teeth"]
        self.tongue = h.indices["tongue"]
        self.lip_layers = neighborhood(h.new_adj, self.rim, self.face, 6)
        self.relax = np.unique(np.concatenate(self.lip_layers[:4]))
        self.contour()
        self.mouth_field()

    def contour(self):
        p = self.p
        x, y, z = p.T
        # Smooth the quantized contour around the scan's fused contact line.
        # Blend towards the original sculpt by the fourth adjacent edge loop.
        lip = self.lip_layers[0]
        phase = np.array(
            [
                np.mean([self.role[j, 2] for j, a in enumerate(self.rim) if i in self.h.new_adj[a]])
                for i in lip
            ]
        )
        for k, layer in enumerate(self.lip_layers[:3]):
            q = np.minimum(1.0, abs(x[layer]) / self.width)
            sign = np.sign(phase) if k == 0 else np.sign(z[layer] - self.mz - 1.8 * q * q + 0.12)
            arc = self.mz + 1.95 * q**2
            target = arc + sign * ([1.0, 2.45, 4.6][k]) * (1 - 0.24 * q * q)
            z[layer] = (z[layer] * k + target) / (k + 1)
            # A subtle vermilion volume in front of the contact line.
            upper = self.cfg["center"][1] - [1.43, 2.35, 3.35][k] + 0.032 * x[layer] ** 2
            lower = self.cfg["center"][1] - [0.40, -0.48, -2.1][k] + 0.032 * x[layer] ** 2
            y[layer] = (k * y[layer] + np.where(sign > 0, upper, lower)) / (k + 1)
        blur(p, self.h.new_adj, self.relax, 4, 0.37)
        # The scan's tooth insert is a single joined plate. Turn it into a
        # rounded upper dental arch, set back from the lip.
        teeth = self.teeth
        t = x[teeth] / 18
        z[teeth] = (
            self.mz + (z[teeth] - z[teeth].min()) * 0.79 - self.cfg["upper_teeth_exposure"] + 1.23 * t * t
        )
        y[teeth] -= 1.22
        blur(p, self.h.adj, teeth, 1, 0.16)
        # Shape the tongue into a rounded spatula (root is fixed in the throat).
        ids = self.tongue
        s = ramp(-172, -189, y[ids])
        x[ids] *= 1 + 0.28 * s
        y[ids] -= 2.35 * s
        z[ids] = self.mz - 7.65 + (z[ids] - 1267) * 1.12
        blur(p, self.h.adj, ids, 1, 0.15)

    def mouth_field(self):
        """Contact-line coordinates for lip-specific and shared motion fields."""
        x, y, z = self.p.T
        u = np.clip(x / self.width, -1, 1)
        dz = z - self.mz - 1.95 * u * u
        high = np.sign(dz)
        upper = (high > 0).astype(float)
        arc = high * np.sqrt(np.maximum(0, 1 - u * u))
        lining, u[self.inside], arc[self.inside] = self.role.T
        upper[self.inside] = 0.5 + 0.5 * np.sign(arc[self.inside])
        self.u = u
        self.arc = arc
        self.upper = upper
        self.lower = 1 - upper
        self.out = np.zeros(len(x))
        self.out[self.face] = 1
        self.out *= ramp(-140.0, -182.0, y)
        self.jaw = self.out * ramp(1281, 1255, z) * ramp(82, 45, abs(x))
        self.jaw[self.palate] = ramp(self.mz + 12, self.mz - 9, z[self.palate])
        self.lip = self.out * ramp(39, 17, abs(x)) * ramp(22, 3, abs(dz))
        self.lip[self.inside] = np.choose(lining.astype(int), [1.0, 0.90, 0.46])
        self.corner = self.lip * abs(u) ** 1.65
        self.center = self.lip * (1.0 - u * u)

    def open(self):
        _x, _y, z = self.p.T
        d = np.zeros_like(self.p)
        c = self.cfg
        amp = c["opening"]
        # Rotate chin down and a little back. The aperture is prescribed along
        # the two sides of the contact curve, independent of scan asymmetry.
        d[:, 2] = -amp * 0.78 * self.jaw
        d[:, 1] = (4.5 + 0.11 * (self.mz - z)) * self.jaw
        a = self.inside
        ring, u, v = self.role.T
        factor = np.choose(ring.astype(int), [1, 0.98, 0.84])
        d[a, 2] = amp * (-0.425 + 0.5 * v * abs(v) ** 0.45 + 0.054 * u**2) * factor
        d[a, 1] = (1.85 - 1.80 * v * abs(v) ** 0.45) * factor
        d[a, 0] = 1.65 * u * factor
        # Spread displacement over both cheeks and the entire lower jaw.
        ids = self.face
        w = self.lip[ids]
        d[ids, 2] = d[ids, 2] * (1 - w) + w * amp * (-0.425 + 0.5 * self.arc[ids] + 0.054 * self.u[ids] ** 2)
        d[ids, 1] = d[ids, 1] * (1 - w) + w * (1.85 - 1.8 * self.arc[ids])
        d[ids, 0] = w * 1.65 * self.u[ids]
        diffuse(d, self.p, self.h.new_adj, self.relax, 50, 0.045)
        d[self.teeth, 2] = 0.2
        d[self.tongue, 2] = -11.35
        d[self.tongue, 1] = 1.85
        return d

    def keys(self, K):
        p = self.p
        c = self.cfg
        x, y, z = p.T
        a = self.inside
        K["jawOpen"] = self.open()
        d = K["jawForward"]
        d[:, 1] = -5.8 * self.jaw - 1.5 * self.lip * self.lower
        d[:, 2] = 0.8 * self.jaw
        d[a, 1] = -self.lip[a] * (3.0 - 1.6 * self.arc[a])
        d[self.tongue, 1] = -3.2
        # Lip seal is the additive antagonist of the opening on the contact
        # curve only. The mandible and chin can still remain dropped.
        d = K["mouthClose"]
        d[:] = -K["jawOpen"] * self.lip[:, None]
        d[:, 1] -= 1.0 * self.lip
        d[self.tongue] = 0
        d[self.teeth] = 0
        d = K["tongueOut"]
        i = self.tongue
        s = ramp(-151, -188, y[i])
        d[i, 1] = -c["tongue_extension"] * s
        d[i, 0] = x[i] * (-0.19 * s + 0.08 * ramp(-182, -190, y[i]))
        d[i, 2] = c["tongue_lift"] * s - c["tongue_drop"] * ramp(-182, -191.5, y[i])
        d[i, 2] += 1.0 * s * (1 - (x[i] / 11) ** 2)
        # A rounded fan at the tip with a shallow longitudinal trough.
        d[i, 0] -= 0.105 * x[i] * np.exp(-(((y[i] + 177.0) / 4.7) ** 2))
        d[i, 2] += 1.05 * ramp(-187, -191, y[i]) * (x[i] / 2.8) ** 2
        extension = p + d
        blur(extension, self.h.adj, i, 2, 0.28)
        d[i] = extension[i] - p[i]
        # Part the lips a little around the tongue even at low jaw weights.
        d[a, 2] += 0.82 * self.arc[a]
        diffuse(d, p, self.h.new_adj, self.relax, 24, 0.045)
        for sign, side in SIDES:
            w = ramp(-4.5, 8.2, sign * x)
            d = K["jaw" + side]
            d[:, 0] = sign * c["jaw_slide"] * self.jaw
            d[a, 0] = sign * c["jaw_slide"] * (0.5 - 0.4 * self.arc[a])
            d[self.tongue, 0] = sign * 4.8
            d[:, 1] = sign * x * 0.064 * self.jaw
            d = K["mouth" + side]
            d[:, 0] = sign * c["mouth_slide"] * self.lip
            d[:, 1] = sign * x * 0.26 * self.lip
            contact = w * self.corner
            bulge = w * self.lip
            d = K["mouthSmile" + side]
            d[:, 0] = sign * 4.4 * contact
            d[:, 2] = c["smile"] * contact - 0.26 * w * self.center
            # Subtle upward arch to the visible tooth edge when grinning.
            d[self.teeth, 2] = 1.65 * w[self.teeth] * (x[self.teeth] / 16) ** 2
            d[:, 1] = 2.75 * contact
            d = K["mouthFrown" + side]
            d[:, 0] = sign * 1.1 * contact
            d[:, 2] = -c["frown"] * contact + 0.8 * w * self.center
            d[:, 1] = 0.9 * contact
            d = K["mouthDimple" + side]
            d[:, 0] = sign * 2.6 * contact
            d[:, 1] = 4.2 * contact
            d[:, 2] = 1.55 * contact
            d = K["mouthStretch" + side]
            d[:, 0] = sign * c["stretch"] * contact
            d[:, 1] = 3.0 * contact
            d[:, 2] = -0.6 * contact
            d = K["mouthPress" + side]
            d[:, 1] = -2.1 * bulge
            d[:, 2] = -np.clip(z - self.mz - 1.95 * self.u**2, -4, 4) * 0.47 * bulge
            for name, part, dist in [("LowerDown", self.lower, -5.9), ("UpperUp", self.upper, 5.2)]:
                d = K["mouth" + name + side]
                f = w * part * self.lip * (1 - self.u**4)
                d[:, 2] = dist * f
                d[:, 1] = 1.5 * f
                d[:, 0] = 0.72 * sign * f
        for name, amount, project, gap in [
            ("mouthPucker", c["pucker_narrow"], c["protrusion"], 0.0),
            ("mouthFunnel", c["funnel_narrow"], c["protrusion"] * 0.88, c["funnel_gap"]),
        ]:
            d = K[name]
            d[:, 0] = -amount * x * self.lip
            d[:, 1] = -self.lip * (project + 1.0 * self.u**2)
            d[:, 2] = self.lip * (gap * self.arc - 2.0 * self.u**2)
            d[self.teeth, 2] = 0.95 * gap
            d[self.tongue, 2] = -gap * 0.56
        for name, sign, w in [("Upper", 1, self.upper), ("Lower", -1, self.lower)]:
            d = K["mouthRoll" + name]
            d[:, 1] = 3.8 * self.lip * w * (1 - self.u**4)
            d[:, 2] = -sign * 1.0 * self.center * w
            d = K["mouthShrug" + name]
            # Both lips translate at the line of contact. The independent
            # upper/lower lift builds on either side, with no crossing.
            h = (z - self.mz - 1.95 * self.u**2) * sign
            shrug = self.lip * ramp(-6.5, 6.5, h)
            d[:, 2] = 4.35 * shrug * (1 - 0.72 * self.u**2)
            d[:, 1] = -2.5 * shrug
            d[:, 2] -= 0.92 * self.corner * sign
        # Extend each motion smoothly from the seam to its skin surroundings.
        for name, d in K.items():
            if name.startswith(("mouth", "jaw")) and name != "jawOpen":
                diffuse(d, p, self.h.new_adj, self.relax, 20, 0.14)


class Eyes:
    """Socket pole rings give a continuous parameter normal to the eyelid."""

    def __init__(self, h, p):
        self.h = h
        self.p = p
        self.c = h.cfg["eye"]
        self.cx, self.cz = self.c["center"]
        self.r = h.eye_ring
        self.ax = np.abs(p[:, 0])
        self.side = np.sign(p[:, 0])
        self.eye_skin = np.setdiff1d(h.skin, h.lash)
        self.contour()

    def surface(self, x, z):
        # Depth along the concave socket, in reflected eye coordinates.
        y, a, b, c, d = self.c["socket_curve"]
        return y + a * x + b * x * x + c * z + d * z * z

    def contour(self):
        h, p = self.h, self.p
        x, y, z = p.T
        if h.cfg["rig"]["eye_mode"] == "spherical_eyeball":
            self.mobile = np.empty(0, dtype=int)
            return
        for poly in h.components["glint"]:
            c = p[poly].mean(0)
            # The eye light is a real triangle fan. Regularize its projected
            # contour to compensate for the low precision of the scan.
            mid = max(poly, key=lambda i: len(h.adj[i]))
            rim = poly[poly != mid]
            radius = np.ptp(z[rim]) * 0.5
            angle = np.arctan2(z[rim] - c[2], x[rim] - c[0])
            order = rim[np.argsort(angle)]
            theta = np.arange(len(order)) * 2 * np.pi / len(order)
            angle0 = np.mean(np.sort(angle) - theta)
            large = radius > 4
            radius *= 0.76 if large else 0.67
            c[2] += 1.65 if large else 0.63
            x[order] = c[0] + radius * np.cos(theta + angle0) * 0.97
            z[order] = c[2] + radius * np.sin(theta + angle0)
            x[mid], z[mid] = c[0], c[2]
        for iris in h.components["iris"]:
            rx, rz = self.c["radii"]
            sign = np.sign(x[iris].mean())
            dx, dz = x[iris] - sign * self.cx, z[iris] - self.cz
            rr = np.hypot(dx / rx, dz / rz)
            # Regularize the outer contour and retain the rolled edge.
            radius = np.where([len(h.adj[i]) == 3 for i in iris], 1.0, 0.946)
            scale = np.where(rr > 0.72, radius / np.maximum(rr, 0.2), 1)
            x[iris] = sign * self.cx + dx * scale
            z[iris] = self.cz + dz * scale
        self.mobile = np.r_[h.indices["glint"], h.indices["iris"]]
        self.ax = abs(x)
        dx, dz = self.ax - self.cx, z - self.cz
        # Recess the pupil. The limbal edge curves back at the last bevel.
        dep = self.surface(dx, dz) - 0.006 * dx * dx - 0.0017 * dz * dz
        y[self.mobile] = dep[self.mobile]
        y[h.indices["glint"]] -= 1.35
        for s in h.components["iris"]:
            bevel = [i for i in s if len(h.adj[i]) == 3]
            y[bevel] += 1.38
        # Soften angular scan steps, keeping the actual attachments intact.
        if h.cfg["rig"]["lash_mode"] == "ribbon":
            blur(p, h.adj, h.lash, 2, 0.19)
        blur(p, h.adj, h.indices["brow"], 2, 0.28)
        brow = h.indices["brow"]
        z[brow] -= 3.5
        z[brow] = 1381 + (z[brow] - 1381) * 0.88
        y[brow] += 1.25
        # Follow the brow ridge more closely at the temples.
        y[brow] += 2.0 * ramp(57, 75, self.ax[brow])
        blur(p, h.adj, h.indices["crease"], 2, 0.2)
        self.ax = abs(x)
        # Keep the scan's seventh, hidden fan at its original depth. It
        # travels with the visible highlights on the same side as well.
        self.mobile = np.r_[self.mobile, h.indices["back_glint"]]

    def lid(self, sign, mode, d):
        h, p = self.h, self.p
        c = self.c
        _x, y, z = p.T
        ax = self.ax
        side = self.side == sign
        region = self.eye_skin[side[self.eye_skin]]
        layers = self.r
        inner = region[layers[region] <= 4]
        outer = np.sort(region[(layers[region] > 4) & (layers[region] < 11) & (z[region] > 1284)])
        lash = h.lash[side[h.lash]]
        crease = h.indices["crease"][side[h.indices["crease"]]]
        # Canthi remain the anchors of the closing curve. The front lip of
        # the top lid crosses the lower lip by a fraction of a millimetre.
        s = (ax - c["lid_center"][0]) / c["lid_radius"]
        amt = np.clip(1 - s * s, 0, 1)
        t = z - c["lid_center"][1]
        high = ramp(-3.5, 4.5, t)
        if mode == "blink":
            line = c["close_z"] + 6.85 * s * s + 0.9 * s
            slit = line + (1 - 2 * high) * 0.21
            close = slit - z
            q = ax - 45
            y0, a, b = c["lid_depth"]
            depth = y0 + a * q + b * q * q
            f = np.choose(np.minimum(layers, 4), [0, 0.25, 0.89, 0.993, 1.0])
            d[inner, 2] = (close * f)[inner]
            # Keep the folded lid edge in front of the sclera.
            depth += (1 - 2 * high) * 0.78
            dep = depth + np.choose(np.minimum(layers, 4), [0, 0, 3.7, 1.5, 0])
            d[inner, 1] = ((dep - y) * ramp(1, 2, layers))[inner]
            # Shallow the inside canthus instead of creasing the nose bridge.
            d[inner, 1] -= (1.55 * ramp(32, 23, ax) * ramp(1, 3, layers))[inner]
            diffuse(d, p, h.new_adj, outer, 65, 0.006)
            # In each section bend the integrated lash band around its
            # centreline. The lateral flick retains a shorter swept tip.
            a = ax[lash]
            arch = np.interp(a, c["lash_x"], c["lash_z"])
            centre = c["close_z"] + 6.55 * np.minimum(1.12, s[lash] ** 2) + 0.9 * s[lash]
            wing = ramp(73, 87, a)
            centre += 0.65 + wing * np.clip((a - 81) * 0.33, -0.5, 6)
            target = centre + (z[lash] - arch) * (0.55 + 0.04 * wing)
            # Lower the outer tuft slightly as it rotates, taper the tips.
            tuft = ramp(72, 81, a) * ramp(1344, 1357, z[lash])
            target -= 3.35 * tuft
            d[lash, 2] = target - z[lash]
            seating = 4.3 if h.cfg["rig"]["lash_mode"] == "ribbon" else 0.65
            d[lash, 1] = (depth[lash] - seating - y[lash]) * 0.73
            d[lash, 1] *= 1 - ramp(74, 86, a)
            d[lash, 0] = -sign * 3.6 * ramp(80, 98, a) + sign * 2.8 * tuft
            # Anchors are shared with the lid at both tips.
            shared = np.intersect1d(h.skin, lash)
            d[shared, 1] = np.clip(d[shared, 1], -3.0, 1.8)
            # The inner lash root is welded to the sixth skin loop.
            # Solve the adjacent skin again with the root fixed so it
            # cannot turn the corner of the upper lid inside out.
            corner = np.sort(outer[(ax[outer] < 39) & (z[outer] < 1361) & (z[outer] > 1310)])
            diffuse(d, p, h.new_adj, corner, 18, 0.01)
            closed = p + d
            blur(closed, h.new_adj, corner, 2, 0.3)
            d[corner] = closed[corner] - p[corner]
            # Tuck the detached fold behind the lid, including its thin tip.
            d[crease, 1:] = c["crease_tuck"]
            # The iris and the highlights stay together behind the eyelids.
            move = self.mobile[side[self.mobile]]
            d[move, 1] = 4.6
            d[move, 2] = -2.1
        else:
            if mode == "wide":
                shift = c["wide"] * (1.55 * high - 0.55) * amt**0.64
                d[inner, 2] = (shift * ramp(0, 2, layers))[inner]
                d[inner, 1] = (-0.15 * shift * ramp(0, 2, layers))[inner]
                d[lash, 2] = c["wide"] * amt[lash] ** 0.65
                d[lash, 1] = -0.12 * d[lash, 2]
                d[crease, 2] = c["wide"] * amt[crease] ** 0.65
                d[crease, 1] = -0.12 * d[crease, 2]
                diffuse(d, p, h.new_adj, outer, 40, 0.04)
            else:
                # Gentle smooth anime cheek-squint arch on the eyelid skin rim (layers >= 3),
                # keeping recessed white sclera (layers <= 2) behind the iris so Happy and
                # Angry read smoothly without either a flat hard cut or a central lid mound.
                low = 1.0 - high
                rim_w = ramp(2.0, 3.0, layers)
                smile_arch_z = (c["close_z"] + 1.2) - 2.4 * np.minimum(1.1, s * s)
                lower_lift = np.maximum(0.0, smile_arch_z - z) * np.clip(1.0 - 0.55 * s * s, 0.0, 1.0) * low
                upper_drop = -0.36 * c["squint"] * (0.30 + 0.70 * amt**0.75) * high
                d[inner, 2] = (
                    (lower_lift + upper_drop) * rim_w
                    + (0.45 * lower_lift + 0.55 * upper_drop) * (1.0 - rim_w) * ramp(0, 2, layers)
                )[inner]
                d[inner, 1] = (
                    -2.3 * np.clip(1.0 - 0.85 * s * s, 0.0, 1.0) * low * rim_w
                    + 1.8 * low * (1.0 - rim_w) * ramp(0, 2, layers)
                    - 0.14 * upper_drop * rim_w
                )[inner]
                lash_w = 0.30 + 0.70 * amt[lash] ** 0.72
                d[lash, 2] = -0.36 * c["squint"] * lash_w
                d[lash, 1] = -0.10 * d[lash, 2]
                crease_w = 0.30 + 0.70 * amt[crease] ** 0.72
                d[crease, 2] = -0.34 * c["squint"] * crease_w
                d[crease, 1] = -0.10 * d[crease, 2]
                move = self.mobile[side[self.mobile]]
                d[move, 1] = 2.2
                diffuse(d, p, h.new_adj, outer, 48, 0.035)

    def keys(self, K):
        _x, _y, z = self.p.T
        c = self.c
        for sign, side in SIDES:
            ids = self.mobile[self.side[self.mobile] == sign]
            dx, dz = self.ax[ids] - self.cx, z[ids] - self.cz
            for name, u, v in [
                ("In", -c["gaze_in"], 0),
                ("Out", c["gaze_out"], 0),
                ("Up", 0, c["gaze_up"]),
                ("Down", 0, -c["gaze_down"]),
            ]:
                d = K["eyeLook" + name + side]
                d[ids, 0] = u * sign
                d[ids, 2] = v
                d[ids, 1] = self.surface(dx + u, dz + v) - self.surface(dx, dz)
                if name == "In":
                    # Ease the inner socket depth slightly so medial iris stays cleanly rounded
                    # without clipping behind the nasal eye-socket wall at full 1.0 gaze.
                    d[ids, 1] -= 0.75
            for mode in ("blink", "wide", "squint"):
                self.lid(sign, mode, K["eye" + mode.title() + side])


def brows_cheeks(h, p, K, mouth):
    c = h.cfg["face"]
    x, y, z = p.T
    ax = abs(x)
    skin = np.isin(np.arange(len(x)), mouth.face)

    def field(lateral, name, exponent=2):
        center, height, rx, rz = c[name]
        return np.exp(-(((lateral - center) / rx) ** exponent) - ((z - height) / rz) ** 2)

    for sign, side in SIDES:
        brow = (h.part == "brow") & (sign * x > 0)
        ridge = field(ax, "brow_ridge", 4) * skin * ramp(-5, 21, sign * x) * ramp(-135, -177, y)
        inside = ramp(*reversed(c["brow_range"]), ax)
        if h.cfg["rig"]["brow_mode"] == "surface_skin":
            w = np.maximum(0.86 * ridge, brow)
            h.brow_skin.update(np.flatnonzero(w > 0.6))
        else:
            w = 0.42 * ridge + brow
        dz = c["brow_inner"] * inside * w
        K["browInnerUp"][:, 2] += dz
        K["browInnerUp"][:, 1] -= 0.135 * dz
        d = K["browOuterUp" + side]
        d[:, 2] = c["brow_outer"] * (1 - inside) * w
        d[:, 1] = -0.2 * d[:, 2]
        d = K["browDown" + side]
        d[:, 2] = -c["brow_down"] * (1.54 * inside - 0.41) * w
        d[:, 0] = -sign * 6.4 * w
        d[:, 1] = -1.2 * w
        # The cheek field fades before the socket edge or throat.
        cheek = field(sign * x, "cheek") * skin * ramp(-119, -178, y) * ramp(1, 6, h.eye_ring)
        d = K["cheekPuff"]
        d[:, 0] += sign * 0.83 * c["cheek_puff"] * cheek
        d[:, 1] -= c["cheek_puff"] * cheek
        d[:, 2] += 1.65 * cheek
        d[:, 0] -= 2.6 * mouth.lip * mouth.u * 0.5
        d[:, 1] -= 1.15 * mouth.lip
        up = field(sign * x, "under_eye") * ramp(0, 12, sign * x) * skin * ramp(-120, -155, y)
        d = K["cheekSquint" + side]
        d[:, 2] = c["cheek_raise"] * up
        d[:, 1] = -2.8 * up
        d = K["noseSneer" + side]
        sneer = field(sign * x, "nose") * ramp(-180, -195, y) * skin
        d[:, 0] = sign * 1.6 * sneer
        d[:, 1] = -0.95 * sneer
        d[:, 2] = c["sneer"] * sneer
        d += 0.065 * K["mouthUpperUp" + side]
        d[:, 2] += 0.78 * mouth.center * ramp(-6, 6, sign * x)


def shade(h, p, mouth):
    """Keep the source split normals outside the face. Use soft directional
    contours over the small quantized facets of the lids, nose and lips."""
    me = h.me
    me.update()
    x, y, z = p.T
    template = unit(np.column_stack((0.0055 * x, -np.ones(len(p)), 0.0035 * (z - 1330))))
    normals = np.array([v.normal[:] for v in me.vertices])
    loops = h.working_vert
    out = h.original_normals
    use = np.zeros(len(x), bool)
    use[h.head] = True
    use |= np.isin(h.part, ["brow", "crease", "teeth", "tongue", "iris", "glint"])
    blend = ramp(-117, -178, y) * 0.68
    blend[mouth.inside] = 0.86
    blend[h.lash] = 0.85
    blend[h.eye_ring < 5] = 0.93
    blend[h.part == "brow"] = 0.84
    blend[h.part == "crease"] = 0.96
    blend[h.part == "tongue"] = 0.6
    blend[h.part == "teeth"] = 0.9
    normals = unit(mix(normals, template, blend))
    normals[np.isin(h.part, ["iris", "glint"])] = [0, -1, 0.24]
    sel = use[loops]
    out[sel] = normals[loops[sel]]
    me.normals_split_custom_set(unit(out).tolist())
    me.update()


def fit_lining(face):
    base = face.p.copy()
    mouth = Mouth(face, base)
    mouth.keys(face.keys)
    eyes = Eyes(face, base)
    eyes.keys(face.keys)
    brows_cheeks(face, base, face.keys, mouth)
    face.base = base + face.center
    face.lip = set(mouth.rim)
    face.lining = mouth


def shade_lining(face):
    if face.cfg["rig"]["shader_mode"] == "cel":
        shade(face, face.base - face.center, face.lining)
    else:
        # Zeros for newly created corners request smooth geometry normals.
        face.me.normals_split_custom_set(face.original_normals.tolist())
        face.me.update()
