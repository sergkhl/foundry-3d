"""Form the glazed shells over a continuous, articulated pressure garment.

All dimensions are millimetres. The roll of each plate follows the same
support triangles as the ribbed liner. Broad faces, cut chamfers and the
undercut return are distinct courses on the editable mesh.
"""

import itertools

import numpy as np
from avatar_rig_kit._tooling import smooth, unit
from surface import Surface


def boundary(grid):
    return np.r_[grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]]


def shell(
    p,
    b,
    part,
    top,
    foot,
    outward,
    *,
    face="plate",
    bevel=2.4,
    wall="metal",
    edge="plate",
    support=None,
    plated=True,
    lining=None,
):
    """Roll a mitred lip around a curved rectangular blank."""
    ny, nx = top.shape[:2]
    order = np.arange(nx * ny).reshape(ny, nx)
    rim = boundary(order)
    # The two outer courses form a full thickness edge. Pull the top
    # highlight in along both directions at each mitred corner.
    along = np.gradient(top, axis=1)
    down = np.gradient(top, axis=0)
    n = unit(np.cross(along, down))
    flip = (n * outward).sum() < 0
    if flip:
        n *= -1
    coords = top.copy()
    for i, scale in ((0, 1), (-1, -1)):
        coords[:, i] += unit(along[:, i]) * (bevel * scale)
        coords[i, :] += unit(down[i]) * (bevel * scale)
    a = p.loft(coords, part, face, flip=flip, wrap=False, vs=np.linspace(0, 1, ny))
    p.guides.setdefault("polish", []).append((a.ravel(), n.reshape(-1, 3)))
    if support is not None:
        support.bind(p, a.ravel())
    last = boundary(a)
    bottom = foot.reshape(-1, 3)[rim]
    lip = top.reshape(-1, 3)[rim]
    if plated and (not b.mobile or lining is not None):
        chine = lip - unit(lip - bottom) * bevel
        ring = p.add(chine, part)
        p.join(last, ring, edge, 0, 1, flip=not flip)
        if support is not None:
            p.guides["stays"].extend(zip(ring, support.face[rim], support.weights[rim], strict=True))
        last = ring
    if lining is not None:
        inner = p.loft(foot, part, lining, flip=not flip, wrap=False)
        lower = boundary(inner)
        if support is not None:
            support.bind(p, inner.ravel())
    else:
        lower = p.add(bottom, part)
        if support is not None:
            p.guides["stays"].extend(zip(lower, support.face[rim], support.weights[rim], strict=True))
    p.join(last, lower, wall, 0, 1, flip=not flip)
    if not b.mobile and plated and lining is None:
        # Retain the correspondence between all three courses. The desktop
        # export can dissolve a station without splitting the bevel at a seam.
        p.guides.setdefault("shells", []).append((part, a, last, lower, face, edge, wall, flip))
    return a


def panel(block, b, part, uv, *, chart="body", sign=0, lift=14, seat=3.2, normal=None, swell=1.8, **kwargs):
    """Lift the crown away from the substrate while retaining its skin trace."""
    ny, nx = uv.shape[:2]
    support = block.sample(uv.reshape(-1, 2), chart, sign)
    xyz = support.position.reshape(ny, nx, 3)
    n = support.normal.reshape(ny, nx, 3)
    direction = n if normal is None else unit(0.21 * n + np.asarray(normal))
    bow = (1 - np.linspace(-1, 1, nx) ** 2) * swell
    top = xyz + (np.broadcast_to(lift, (ny, nx)) + bow)[:, :, None] * direction
    if part == "greave":
        # Press an angular centre rib between the two lateral chamfers.
        u = np.abs(np.linspace(-1, 1, nx))
        profile = np.interp(u, [0, 0.18, 0.54, 0.69, 0.86, 1], [12, 6.2, 0.5, -0.5, -0.5, 0])
        top += profile[None, :, None] * np.linspace(0.64, 1.12, ny)[:, None, None] * [0, 0, 1]
    foot = xyz + seat * direction
    register = {
        "cuisses": "thigh",
        "greave": "greave",
        "toe": "claw",
        "bracer": "shield",
        "vertebra": "spine",
        "haunch": "pelvis",
        "scapula": "truss",
        "hip": "pelvis",
        "poleyn": "claw",
        "pauldron": "truss",
        "lumbar": "spine",
        "sacrum": "spine",
        "fauld": "spine",
        "calf": "shield",
        "counter": "claw",
        "hamstring": "pelvis",
    }
    if part in register:
        kwargs["face"] = register[part]
    return shell(block.p, b, part, top, foot, n, support=support, **kwargs)


def blank(sections, cols, *, centre=0, side=1):
    """Sections give left and right chart fractions, heights and centre sag."""
    t = np.linspace(0, 1, cols)
    rows = []
    for left, lo, right, hi, arc in sections:
        u = left + (right - left) * t
        v = lo + (hi - lo) * t + 4 * t * (1 - t) * arc
        rows.append(np.c_[centre + side * u, v])
    return np.array(rows)


def armour(p, b):
    block = Surface(p)
    gorget(p, b)
    breastplate(block, b)
    dorsal(block, b)
    vambraces(block, b)
    lower_shells(block, b)
    pelvis(block, b)


def neck_frame(points):
    """Azimuth and outward rays about the cervical axis, 14 mm behind the origin."""
    x, _, z = np.moveaxis(points, -1, 0)
    back = z + 14
    radius = np.hypot(x, back)
    rays = np.stack([x / radius, np.zeros_like(x), back / radius], axis=-1)
    return np.degrees(np.arctan2(abs(x), back)), rays, radius


def pressure_seal(b, points, row):
    """Fit the seven liner courses between the moving jaw and the rigid flanges."""
    angle, rays, radius = neck_frame(points)
    side = b.pick([89, 75, 70.5, 70, 70, 68, 66.5], [79, 66, 63, 62, 61, 58, 58])
    nape = b.pick([81, 68, 68, 70, 71, 69, 64.5], [75, 62.5, 62, 65.8, 67, 65, 59])
    target = side[row] + (nape[row] - side[row]) * smooth(90, 136, angle)
    # Ease under the base of the plates. The inner return ends above
    # the widening base of the neck so the seal never doubles back.
    if row == 1:
        points[:, 1] -= 5 * smooth(95, 125, angle)
    if row == 6:
        points[:, 1] += 14 * smooth(90, 125, angle)
    cheek = smooth(39, 62, angle) * (1 - smooth(68, 102, angle))
    inset = b.pick(2.5, 3.5) * cheek * (0.4 if row >= 5 else 1)
    if not b.fem:
        chin = smooth(32, 51, angle)
        relief = (4, 4, 0.65, 0.65, 0.65, 1.1, 1.1)
        inset += relief[row] * chin * (1 - smooth(64, 91, angle))
        if row == 1:
            points[:, 1] -= 2 * chin * (1 - smooth(95, 124, angle))
    shift = (target - radius) * smooth(32, 82, angle) - inset
    return points + rays * shift[..., None]


def cheek_guards(b, outer, inner, heights):
    """Sweep both walls under the loose hair and keep the leading edges proud."""
    angle, rays, _ = neck_frame((outer + inner) * 0.5)
    h = np.asarray(heights)[:, None]
    # Outer radii at the base and lip, from the cheek to the centre back.
    bends = [45, 67, 83, 105, 122, 142, 158, 180]
    low = b.pick([99, 96, 95, 91, 87, 85.5, 85.5, 88], [95, 91, 86, 82, 79.5, 78, 78.5, 82.5])
    high = b.pick([99, 90, 88, 85.5, 84, 84, 84.5, 86], [92, 85, 82, 79, 77, 76.5, 77.5, 79])
    start = np.interp(angle, bends, low)
    face = start + (np.interp(angle, bends, high) - start) * h
    cheek = smooth(34, 57, angle) * (1 - smooth(68, 94, angle))
    ear = smooth(66, 84, angle) * (1 - smooth(102, 124, angle))
    face -= b.pick(6.4, 9) * cheek + b.pick(2.8, 3.5) * ear
    depth = b.pick(10.85, 10.05) + (1 - h) * 0.4
    blend = smooth(30, 56, angle)
    for course, goal in ((outer, face), (inner, face - depth)):
        target = rays * goal[..., None]
        target[..., 1] = course[..., 1]
        target[..., 2] -= 14
        course += blend[..., None] * (target - course)
        course[..., 2] += b.pick(4, 9.5) * (1 - smooth(33, 67, angle)) * (1 - h) ** 2
    return outer, inner


def gorget(p, b):
    """Paired flared cheek guards. The gap leaves the steel trachea exposed."""
    mm = b.pick
    for s in [-1, 1]:
        # Sweep the opening and the outside chamfer back under the cheek.
        # A second chamfer breaks the rim above the ears and nape.
        arc = [0, 0.036, 0.112, 0.182, 0.28, 0.42, 0.54, 0.67, 0.798, 0.9, 1]
        if b.mobile:
            arc = [0, 0.075, 0.223, 0.377, 0.534, 0.69, 0.848, 1]
        t = np.array(arc)
        outer, inner, axes = [], [], []
        heights = b.lod([0, 0.22, 0.68, 1], [0, 1])
        for h in heights:
            angle = np.deg2rad(32 + 6 * h + t * (145 - 6 * h) + 4.8 * h**3 * np.maximum(0, 1 - t / 0.12))
            ca = np.cos(angle)
            sa = np.sin(angle)
            front = ca.clip(0, 1)
            cut = np.interp(t, [0, 0.052, 0.21, 0.51, 0.95, 1], [-16, -2, 8, 6, 2, -1])
            y0 = mm(1496, 1429) - mm(49, 41) * front**2 + (1 - h) * np.maximum(0, -ca) * 3
            y0 += np.interp(t, [0, 0.06, 0.22, 0.42, 0.80, 1], [8, 0, -3, 0, -3, 0])
            y1 = mm(1536, 1468) - mm(16, 12) * front**2 + cut
            y = y0 + (y1 - y0) * h
            radius = mm(102, 87) - h * mm(8, 6)
            axis = np.c_[s * sa, np.zeros_like(sa), ca]
            z = np.where(ca > 0, mm(80, 69) - 8 * h, mm(107, 96) - 5 * h)
            pos = np.c_[s * sa * radius, y, ca * z - 1.5] + axis * b.lod(0, 3.0)
            inner.append(pos)
            ledge = np.interp(t, [0, 0.11, 0.29, 0.41, 0.78, 1], [0, 3, 2, 0, 1.5, 0])
            outer.append(pos + (mm(16, 13) + ledge[:, None] - h * 3) * axis)
            axes.append(axis)
        face, lining = cheek_guards(b, np.array(outer), np.array(inner), heights)
        shell(
            p,
            b,
            "flange",
            face,
            lining,
            np.array(axes),
            lining="band",
            face="gorget",
            wall="metal",
            edge="plate",
            bevel=mm(3.2, 2.7),
        )
    # Recessed louvres. The satin rim of the gasket stands proud of them.
    for j in range(4):
        y = mm(1471, 1406) + mm(11.2, 10) * j
        x = mm(17, 14.5) + 1.85 * j
        z = mm(72, 62) - 0.93 * j
        lip = np.array([0, 1, -0.09])
        p.box(
            np.array([0, y, z + 1.2]),
            [1, 0, 0],
            lip,
            [2 * x, 6.6, 4.2],
            "louvre",
            "metal",
            bevel=not b.mobile,
            chamfer=0.4,
        )
    if not b.mobile:
        for sign in (-1, 1):
            n = np.array([sign * 0.42, 0, 0.91])
            at = np.array([sign * mm(43, 37), mm(1518, 1453), mm(65, 56)])
            p.disk(at, n, mm(6, 5), 5.5, "louvre", "gold", 10, rim="metal", bevel=0.72)


def breastplate(block, b):
    # These masks are cut back from the underarm. The gusset itself
    # stays on the continuous substrate with the original roll weights.
    for s in (-1, 1):
        sections = [
            (0.029, 0.199, 0.107, 0.14, -0.002),
            (0.007, 0.259, 0.141, 0.203, -0.011),
            (0.006, 0.312, 0.145, 0.298, -0.008),
            (0.006, 0.386, 0.141, 0.372, 0.001),
            (0.006, 0.457, 0.12, 0.447, 0.001),
            (0.006, 0.527, 0.077, 0.506, 0.002),
        ]

        uv = blank(sections, b.lod(8, 5), centre=0.5, side=s)
        panel(
            block,
            b,
            "cuirass",
            uv,
            face="welt",
            lift=16,
            seat=b.lod(6.3, 9),
            bevel=3.4,
            normal=[0.33 * s, 0.044, 1],
            swell=5.5,
        )
        clavicle = [
            (0.0025, 0.004, 0.092, 0.008, -0.004),
            (0.004, 0.056, 0.113, 0.065, -0.004),
            (0.004, 0.108, 0.108, 0.094, 0.009),
            (0.0025, 0.179, 0.105, 0.118, 0.009),
        ]
        uv = blank(
            [clavicle[i] for i in (0, 2, 3)] if b.mobile else clavicle, b.lod(6, 4), centre=0.5, side=s
        )
        panel(
            block,
            b,
            "clavicle",
            uv,
            lift=15,
            seat=b.lod(5, 8.2),
            bevel=2.7,
            face="cuff",
            normal=[0.14 * s, 0.72, 0.79],
        )
        # Facet the forward end of the shoulder strap just above the
        # clavicle, leaving a flexible fabric turn over the acromion.
        buckle = [
            (0.138, 0.016, 0.164, 0.024, -0.001),
            (0.123, 0.027, 0.162, 0.038, -0.002),
            (0.115, 0.054, 0.164, 0.067, 0.002),
            (0.116, 0.082, 0.166, 0.102, 0.001),
            (0.123, 0.119, 0.158, 0.134, 0.002),
        ]
        strap = blank(buckle, b.lod(6, 4), centre=0.5, side=s)
        if b.mobile:
            strap = strap[[0, len(strap) // 2, -1]]
        run = np.linspace(0, 1, len(strap))[:, None]
        lift = np.interp(run, [0, 0.45, 1], (12.5, 13.5, 15)) + b.lod(0, 0.9)
        seat = np.interp(run, [0, 0.45, 1], (4.5, 5.0, 5.4)) + b.lod(0, 1.6)
        panel(
            block,
            b,
            "epaulette",
            strap,
            lift=lift,
            seat=seat[..., None],
            bevel=1.85,
            face="truss",
            swell=1.5,
            normal=[s * 0.4, 0.61, 0.9],
        )
    sternum(block)
    abdomen(block, b)


def sternum(block):
    """One welded fork and keel. A raised centre facet catches the key light."""
    p = block.p
    section = [
        (0.232, 0.0063),
        (0.271, 0.0036),
        (0.318, 0.0032),
        (0.386, 0.0030),
        (0.45, 0.0028),
        (0.518, 0.0023),
    ]
    uv = []
    for i, (v, w) in enumerate(section):
        uv.extend([(0.5 - w, v), (0.5, v if i else 0.216), (0.5 + w, v)])
    shaft = np.arange(len(uv)).reshape(-1, 3)
    arms = []
    for sign in [-1, 1]:
        first = len(uv)
        for u, v in [(0.038, 0.177), (0.018, 0.2)]:
            uv.extend([(0.5 + sign * (u + 0.002), v + 0.005), (0.5 + sign * (u - 0.002), v - 0.006)])
        arm = np.arange(first, first + 4).reshape(-1, 2)
        arms.append(
            np.vstack([arm if sign < 0 else arm[:, ::-1], shaft[0, :2] if sign < 0 else shaft[0, 1:]])
        )
    sample = block.sample(uv)
    top = sample.position.copy()
    top[:, 2] += 10
    top[shaft[:, 1], 2] += 1.25
    ids = p.add(top, "sternum")
    sample.bind(p, ids)
    for sheet in [shaft, *arms]:
        for i in range(1, len(sheet)):
            p.join(ids[sheet[i - 1]], ids[sheet[i]], "gold", 0, 1, flip=True, wrap=False)
    rim = np.r_[
        arms[0][:-1, 0],
        shaft[:, 0],
        shaft[-1, 1],
        shaft[::-1, 2],
        arms[1][-2::-1, 1],
        arms[1][:, 0],
        arms[0][-2::-1, 1],
    ]
    lower = p.add(sample.position[rim] + [0, 0, 6.5], "sternum")
    p.join(ids[rim], lower, "metal", 0, 1, flip=True)
    p.guides["stays"].extend(zip(lower, sample.face[rim], sample.weights[rim], strict=True))


def abdomen(block, b):
    for s in (-1, 1):
        for i in range(3):
            v = [0.552, 0.658, 0.766][i]
            shift = 0.066 if not i else 0.042
            sections = [
                (0.0055, v, 0.12, v - shift, 0.008),
                (0.0055, v + 0.037, 0.127, v - shift + 0.038, 0.016),
                (0.006, v + 0.094, 0.108, v + 0.086 - shift, 0.014),
            ]
            uv = blank(sections, b.lod(6, 3), centre=0.5, side=s)
            panel(block, b, "fauld", uv, lift=15, seat=b.lod(8.8, 10.2), normal=[0.12 * s, 0, 1], bevel=2.1)


def dorsal(block, b):
    """Individual chevron-shaped vertebrae between the shoulder blades."""
    for side in (-1, 1):
        sections = [
            (0.466, 0.109, 0.363, 0.09, -0.004),
            (0.468, 0.156, 0.357, 0.133, -0.008),
            (0.468, 0.203, 0.357, 0.179, -0.008),
            (0.463, 0.288, 0.369, 0.248, 0.009),
            (0.459, 0.314, 0.397, 0.298, 0.012),
        ]
        uv = blank(sections, b.lod(7, 4), centre=0.5, side=side)
        panel(
            block,
            b,
            "scapula",
            uv,
            lift=13.5,
            seat=b.lod(6.3, 7.8),
            bevel=2.8,
            face="cuff",
            normal=[0.34 * side, 0.24, -1],
            swell=3,
        )
        for j, (high, low) in enumerate([(0.34, 0.461), (0.487, 0.587), (0.613, 0.708), (0.737, 0.828)]):
            delta = 0.048 if j < 2 else 0.032
            rows = [
                (0.469, high, 0.376, high - delta, 0.012),
                (0.471, high + 0.048, 0.374, high - delta + 0.048, 0.02),
                (0.466, low + 0.009, 0.379, low - delta + 0.009, 0.012),
            ]
            if b.mobile and j > 0:
                rows = rows[::2]
            uv = blank(rows, b.lod(6, 3), centre=0.5, side=side)
            panel(
                block, b, "lumbar", uv, lift=12.5, seat=b.lod(4.2, 8.5), normal=[0.29 * side, 0, -1], bevel=2
            )
    levels = [0.09, 0.1643, 0.2297, 0.2972, 0.3666, 0.4557, 0.5484, 0.645, 0.748, 0.847]
    for j, (a, z) in enumerate(itertools.pairwise(levels)):
        w = 0.028 * (1 - (abs(j - 3)) * 0.027)
        arc = 0.012
        rows = [
            (-w * 0.83, a, w * 0.83, a, arc),
            (-w, a + 0.017, w, a + 0.017, arc),
            (-w * 0.88, z - 0.027, w * 0.88, z - 0.027, arc * 1.32),
            (-w * 0.64, z - 0.017, w * 0.64, z - 0.017, arc * 1.35),
        ]
        uv = blank(rows if not b.mobile else rows[::3], b.lod(5, 3))
        uv[:, :, 0] %= 1
        panel(
            block,
            b,
            "vertebra",
            uv,
            lift=19.6,
            seat=5.4,
            normal=[0, 0, -1],
            bevel=2.0,
            face="plate" if j % 3 else "cuff",
            swell=4.1,
            wall="band",
        )


def vambraces(block, b):
    """A free inner arm, a two-stage deltoid and a tapered hard gauntlet."""
    for sign in (-1, 1):
        shoulder = [
            (0.288, 0.123, 0.712, 0.123, -0.01),
            (0.263, 0.143, 0.737, 0.143, -0.007),
            (0.248, 0.166, 0.752, 0.166, -0.005),
            (0.261, 0.188, 0.739, 0.188, 0.009),
            (0.302, 0.204, 0.698, 0.204, 0.017),
        ]
        forearm = [
            (0.32, 0.635, 0.68, 0.635, -0.017),
            (0.252, 0.67, 0.748, 0.67, -0.013),
            (0.24, 0.758, 0.76, 0.758, 0.019),
            (0.278, 0.845, 0.722, 0.845, 0.017),
            (0.327, 0.875, 0.673, 0.875, 0.018),
        ]
        bicep = [
            (0.31, 0.269, 0.69, 0.269, 0.008),
            (0.302, 0.317, 0.698, 0.317, 0.012),
            (0.36, 0.373, 0.64, 0.373, 0.004),
        ]
        if b.mobile:
            shoulder = shoulder[::2]
            forearm = [forearm[i] for i in (0, 1, 3, 4)]
        for part, rows, lift, seat, cols in [
            ("pauldron", shoulder, 15.5, b.lod(6.6, 10.7), 6),
            ("bracer", forearm, 12.3, b.lod(6.4, 10.2), 6),
            ("coude", bicep, b.lod(11.0, 12.5), b.lod(6.4, 8.2), 4),
        ]:
            uv = blank(rows, b.lod(13, cols))
            a = 2 * np.pi * uv[:, :, 0]
            radial = np.stack([a * 0, -np.cos(a), -np.sin(a)], axis=2)
            panel(
                block,
                b,
                part,
                uv,
                normal=radial,
                chart="sleeve",
                sign=sign,
                face="cuff",
                bevel=2.15,
                lift=lift,
                seat=seat,
                swell=2.4,
            )


def lower_shells(block, b):
    """Floating knee joint, tapering greave, armoured last and rear counter."""
    for sign in (-1, 1):

        def sculpt(part, rows, height, *, chart="leg", cols=12, dye="cuff", sign=sign, **options):
            seat = 7.7 if part in ("hamstring", "calf") else 5.0
            if b.mobile:
                if part in ("counter", "calf", "hamstring", "pelvis", "instep"):
                    return
                rows = (
                    [rows[0], rows[len(rows) // 2], rows[-1]]
                    if part != "cuisses"
                    else [rows[i] for i in (0, 2, 3, 4)]
                )
            elif part == "cuisses":
                # Follow the pressure liner across the mid-thigh bend. The
                # former straight return cut the corner on deep landings.
                rows.insert(3, (0.363, 0.412, 0.749, 0.429, 0.006))
            uv = blank(rows, b.lod(cols, 6))
            if not b.mobile and part == "cuisses":
                # Shorten only the inside return. Keep the full chamfer and
                # the leading edge thickness on the outside of each leg.
                seat += 2.45 * smooth(0.636, 0.745, uv[:, :, :1])
            if b.mobile and part == "cuisses":
                # Follow the thigh meridians on the lower resolution liner.
                uv[:, :, 0] = np.arange(5, 11) / 14
                uv[:, :, 1] = np.array([0.297, 0.388, 0.484, 0.54])[:, None]
            if b.mobile and part == "poleyn":
                uv = blank(
                    [
                        (0.427, 0.714, 0.786, 0.714, 0),
                        (0.427, 0.79, 0.786, 0.79, 0),
                        (0.49, 0.844, 0.728, 0.844, 0.003),
                    ],
                    5,
                )
                uv[:2, :, 0] = np.array([6, 7.23, 8.5, 9.77, 11]) / 14
                height = 15.2
            panel(
                block,
                b,
                part,
                uv,
                chart=chart,
                sign=sign,
                face=dye,
                lift=height,
                seat=b.lod(seat, 11.7 if part in ("cuisses", "poleyn") else 8.2),
                bevel=2.35,
                **options,
            )

        sculpt(
            "cuisses",
            [
                (0.383, 0.264, 0.726, 0.307, 0.012),
                (0.34, 0.301, 0.766, 0.326, 0.009),
                (0.357, 0.364, 0.75, 0.38, 0.002),
                (0.372, 0.494, 0.748, 0.499, 0.012),
                (0.431, 0.527, 0.712, 0.547, 0.036),
            ],
            14.8,
        )
        sculpt(
            "poleyn",
            [
                (0.435, 0.719, 0.755, 0.711, -0.013),
                (0.414, 0.758, 0.784, 0.755, -0.016),
                (0.447, 0.81, 0.767, 0.808, 0.014),
                (0.519, 0.85, 0.687, 0.854, 0.016),
            ],
            11.9,
            cols=10,
            swell=4,
        )
        sculpt(
            "hamstring",
            [
                (0.073, 0.254, 0.225, 0.207, 0.027),
                (0.063, 0.321, 0.307, 0.291, 0.025),
                (0.084, 0.492, 0.288, 0.475, -0.009),
                (0.088, 0.567, 0.254, 0.535, 0.003),
            ],
            13.1,
            cols=9,
        )
        sculpt(
            "greave",
            [
                (0.354, 0.552, 0.646, 0.552, -0.044),
                (0.314, 0.65, 0.717, 0.65, -0.041),
                (0.326, 0.75, 0.718, 0.75, 0.012),
                (0.328, 0.846, 0.708, 0.846, 0.026),
                (0.338, 0.902, 0.686, 0.902, 0.026),
                (0.361, 0.949, 0.639, 0.949, 0.023),
            ],
            14,
            chart="boot",
            cols=13,
            dye="plate",
            swell=5,
        )
        sculpt(
            "calf",
            [
                (0.058, 0.645, 0.135, 0.676, 0.005),
                (0.015, 0.717, 0.188, 0.734, 0.005),
                (0.02, 0.767, 0.2, 0.799, -0.01),
                (0.032, 0.85, 0.207, 0.87, -0.018),
                (0.055, 0.917, 0.152, 0.923, 0.008),
            ],
            12.2,
            chart="boot",
            cols=7,
        )
        # Leave the Achilles tendon free between two oblique guards.
        # The lateral blade is longer, keyed into the high side of the
        # greave. Neither return runs around the moving ankle.
        sculpt(
            "calf",
            [
                (0.812, 0.594, 0.881, 0.619, -0.002),
                (0.773, 0.675, 0.919, 0.674, 0.005),
                (0.746, 0.766, 0.924, 0.771, 0.004),
                (0.753, 0.854, 0.905, 0.858, 0.002),
                (0.782, 0.921, 0.883, 0.933, 0.009),
            ],
            13.4,
            chart="boot",
            cols=8,
            swell=2.6,
        )
        # A pair of quarters rises from the welt into an angular ankle
        # guard. Mirror the UV direction to keep the heel and the flex
        # channels aligned on both sides of the last.
        quarter = [
            (0.031, 0.162, 0.288, 0.151, 0.002),
            (0.019, 0.222, 0.283, 0.207, -0.002),
            (0.028, 0.283, 0.276, 0.277, 0.009),
            (0.052, 0.342, 0.293, 0.345, 0.002),
            (0.083, 0.407, 0.284, 0.414, 0.004),
            (0.121, 0.463, 0.269, 0.478, 0.007),
            (0.162, 0.495, 0.222, 0.523, 0.008),
        ]
        for side in (1, -1):
            rows = quarter if side == 1 else [(1 - lo, y, 1 - hi, z, bow) for lo, y, hi, z, bow in quarter]
            sculpt("counter", rows, 9.8, chart="boot", cols=9, swell=1.55)
        sculpt(
            "toe",
            [
                (0.331, 0.168, 0.669, 0.168, 0.001),
                (0.304, 0.214, 0.696, 0.214, 0.005),
                (0.345, 0.277, 0.655, 0.277, 0.006),
                (0.402, 0.322, 0.598, 0.322, 0.008),
            ],
            10.6,
            chart="boot",
            cols=13,
            dye="plate",
            swell=1.3,
        )
        sculpt(
            "instep",
            [
                (0.348, 0.347, 0.652, 0.347, -0.004),
                (0.336, 0.396, 0.664, 0.396, 0.016),
                (0.387, 0.482, 0.613, 0.482, 0.012),
            ],
            9.2,
            chart="boot",
            cols=9,
            swell=1,
        )


def pelvis(block, b):
    """Sacral shield and the two split hip guards tucked below the waist lock."""
    if b.mobile:
        return
    for s in [-1, 1]:
        for part, sections, dye in [
            (
                "haunch",
                [
                    (0.469, 0.313, 0.382, 0.303, 0.019),
                    (0.478, 0.486, 0.364, 0.43, 0.056),
                    (0.471, 0.677, 0.366, 0.586, 0.046),
                    (0.424, 0.853, 0.383, 0.72, 0.032),
                ],
                "cuff",
            ),
            (
                "hip",
                [
                    (0.06, 0.354, 0.132, 0.315, 0),
                    (0.057, 0.493, 0.162, 0.427, 0.012),
                    (0.086, 0.725, 0.163, 0.562, 0.004),
                ],
                "plate",
            ),
        ]:
            panel(
                block,
                b,
                part,
                blank(sections, 7, centre=0.5, side=s),
                chart="seat",
                lift=12.0,
                seat=7.4,
                bevel=1.8,
                face=dye,
            )
    shield = blank(
        [
            (-0.034, 0.937, 0.034, 0.937, 0),
            (-0.037, 0.957, 0.037, 0.957, 0.003),
            (-0.023, 0.986, 0.023, 0.986, 0.007),
        ],
        7,
    )
    shield[:, :, 0] %= 1
    panel(block, b, "sacrum", shield, lift=15.3, seat=8.1, face="cuff", normal=[0, 0, -1])
