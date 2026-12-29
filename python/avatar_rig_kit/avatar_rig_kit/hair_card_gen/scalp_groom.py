"""Bake the four single-draw protagonist grooms from the canonical Scalp_Cap.

From a checkout with the workspace dependencies, Blender 5.3 and KTX-Software
installed, run this file with uv and --output DIR. The driver renders the
strand passes once, evaluates both LODs in Blender, then encodes and verifies
the eight files. No Blender import or executable is needed for NumPy previews.

Public geometry is in glTF bind space (meters, Y up, +Z forward). The styling
coordinates below are head-local millimeters. Cap UVs run from left to right
and hairline to nape. Each lock has two paths with identical topology. The
compressed path is combed over the source UV grid, including the bun and long
ends, so no spring or secondary mesh is needed to tuck a style.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "avatar_rig_kit.hair_card_gen"

from .. import _tooling as tools
from .._gltf import ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER, Document
from .._portrait import area_resize, linear_to_srgb, normals, rgb8, srgb_to_linear
from . import atlas_baker, curves_groom
from ._geometry import HairGuide, HairMesh, bishop_frames, grid, resample_guide, smooth, unit

STYLES = ("hair_swept_part", "hair_textured_crop", "hair_feathered_layers", "hair_bound_knot")
CHUNKS = ("bangs", "crown", "sides", "back", "ponytail")
BASE = tools.FOUNDRY_ROOT / "assets-library/bases/protagonist-human"
CUTOFF = 0.35
# The first column is a completely opaque dense weave for the continuous
# scalp and tie. The other columns are progressively finer Cycles locks.
LANES = 6
_V_PROFILE = ((-1, 0.24, 0), (0, 0, 0), (1, 0.24, 0))
_MITER_LIMIT_RAD = 1.5


@dataclass(frozen=True, eq=False)
class ScalpCap:
    points: np.ndarray
    normals: np.ndarray
    head: np.ndarray
    brow: np.ndarray

    def sample(self, u, v, lift=0):
        """Bilinear surface samples. Orient lift along the interpolated unit normal."""
        u, v = np.broadcast_arrays(u, v)
        if not (np.all((0 <= u) & (u <= 1)) and np.all((0 <= v) & (v <= 1))):
            raise ValueError("Scalp_Cap UV outside the unit square")
        x, y = u * 56, v * 56
        i, j = np.minimum(x.astype(int), 55), np.minimum(y.astype(int), 55)
        dx, dy = (x - i)[..., None], (y - j)[..., None]

        def interp(data):
            top = data[j, i] * (1 - dx) + data[j, i + 1] * dx
            bottom = data[j + 1, i] * (1 - dx) + data[j + 1, i + 1] * dx
            return top * (1 - dy) + bottom * dy

        n = unit(interp(self.normals))
        return interp(self.points) + n * np.asarray(lift)[..., None], n


def load_scalp(base: Path = BASE) -> ScalpCap:
    """Decode the actual Meshopt cap. Do not assume a particular vertex order."""
    base = Path(base)
    landmarks = json.loads((base / "landmarks.json").read_text(encoding="utf-8"))
    head = np.asarray(landmarks["joints"]["head"])
    if not np.allclose(head, landmarks["sockets"]["Socket_Head"]["worldPos"], atol=1e-6, rtol=0):
        raise ValueError("Socket_Head and head pivot disagree")
    doc = tools.read_glb(base / "protagonist_scalp_cap.glb")
    streams, triangles, _ = tools.read_primitive(doc, "Scalp_Cap")
    uv = streams["TEXCOORD_0"].astype(float)
    cells = np.rint(uv * 56).astype(int)
    order = cells @ [1, 57]
    if (
        len(uv) != landmarks["scalpVertexCount"]
        or triangles.shape != (6272, 3)
        or not np.array_equal(np.sort(order), np.arange(57**2))
        or np.any((cells < 0) | (cells > 56))
        or not np.allclose(cells / 56, uv, atol=1e-5)
    ):
        raise ValueError("Expected the canonical 57 x 57 Scalp_Cap UV grid")
    idx = order.argsort().reshape(57, 57)
    xyz = streams["POSITION"][idx].astype(float)
    if not np.allclose(xyz[0, 28], landmarks["scalpCap"]["foreheadHairline"], atol=1e-6, rtol=0):
        raise ValueError("Scalp_Cap hairline and landmarks disagree")
    return ScalpCap(
        (xyz - head) * 1000, unit(streams["NORMAL"][idx]), head, np.asarray(landmarks["face"]["browCenter"])
    )


@dataclass(frozen=True, eq=False)
class Lock:
    """A dressed guide and its alternate, compact path on the scalp."""

    guide: HairGuide
    tuck_uv: np.ndarray
    lane: int
    roll: float
    chain: int
    tuck_route: Literal["cap", "brow", "front_ear", "rear_ear"] = "cap"


@dataclass(frozen=True, eq=False)
class Groom:
    mesh: HairMesh
    hat_tuck: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    chains: tuple[np.ndarray, ...]
    clearance: dict


def clearance(cap: ScalpCap, style: str) -> dict:
    """Registration of the one survey band, in Socket_Head coordinates."""
    dy, dz, radius = {
        STYLES[0]: (3.0, 1.0, 90.0),
        STYLES[1]: (-2.0, -0.5, 87.5),
        STYLES[2]: (4.5, -1.0, 91.0),
        STYLES[3]: (0.0, 0.5, 88.5),
    }[style]
    return {
        "foreheadOffsetM": [0.0, dy / 1000, dz / 1000],
        "foreheadPitchRad": 0.0,
        "crownRadiusM": radius / 1000,
        "browZ": float(cap.brow[2]),
        "helmetSafeTuck": 1.0,
        "geometryStyle": "cards",
    }


def _part(style, v):
    if style == STYLES[0]:
        return 0.69 - 0.16 * smooth(0, 0.55, v)
    return 0.476 + 0.042 * np.sin(v * 6.5)


def _loft(style, u, v):
    """A shaped inner mass. The ridge splits into two lobes at the part."""
    top, side, back = {
        STYLES[0]: (22, 10, 13),
        STYLES[1]: (12, 6, 13),
        STYLES[2]: (21, 12, 15),
        STYLES[3]: (13, 9, 16),
    }[style]
    dome = smooth(0.03, 0.23, v) * smooth(0.72, 0.45, v) * smooth(0.5, 0.18, abs(u - 0.5))
    mass = side + (top - side) * dome + (back - side) * smooth(0.52, 0.78, v)
    if style in (STYLES[0], STYLES[2]):
        recess = 4.0 if style == STYLES[2] else 7.5
        mass -= recess * np.exp(-(((u - _part(style, v)) / 0.048) ** 2)) * smooth(0.59, 0.36, v)
    # A second, lower roll supports the sweeping bangs all the way out
    # to the temples. The forehead and nape boundaries stay on the cap.
    roll = smooth(0.23, 0.10, v) * smooth(0.45, 0.33, abs(u - 0.5))
    mass += (2.8 if style in (STYLES[0], STYLES[2]) else 4) * roll
    edge = smooth(0, 0.078, np.minimum(u, 1 - u)) * smooth(0, 0.063, v) * smooth(0.94, 0.8, v)
    return 2.0 + (mass - 2.0) * edge


def guide_chunks(cap: ScalpCap, style: str, *, seed: int = 31603) -> dict[str, list[Lock]]:
    """Author independent flows. Extra guide layers have their own part and tip."""
    if style not in STYLES:
        raise ValueError(f"Unknown hairstyle {style!r}")
    swept, crop, long, knot = (style == name for name in STYLES)
    groups = {key: [] for key in CHUNKS}
    rng = np.random.default_rng(seed)

    def add(region, path, width, tuck, chain, layers=2, lane=1, *, tuck_route="cap"):
        p, uv = np.asarray(path, float), np.asarray(tuck, float)
        if p.ndim == 1:
            p = p.reshape(-1, 3)
        # The packed HairGuide remains in public meter units. Roll and
        # secondary lock spacing are sampled once, before choosing an LOD.
        for layer in range(layers):
            q = p.copy()
            if layer:
                t = np.linspace(0, 1, len(q))
                across, out = _frames(q, region == "ponytail")
                s = (-1 if layer == 1 else 1) * (0.26 + rng.uniform(-0.048, 0.048))
                q += (across * (width * s) + out * (1.45 + 0.75 * layer)) * smooth(0, 0.32, t)[:, None]
                q[-1] += (q[-1] - q[-2]) * rng.uniform(-0.18, 0.14)
            g = HairGuide(cap.head + q * 0.001, width * (1, 0.58, 0.39)[layer] * 0.001, region=region)
            groups[region].append(
                Lock(
                    g,
                    uv,
                    min(5, lane + layer + int(rng.integers(2))),
                    rng.uniform(-0.24, 0.24),
                    chain,
                    tuck_route,
                )
            )

    def flow(region, u, v, width, chain, lift, *, tail=(), layers=2, lane=1):
        u, v = np.broadcast_arrays(u, v)
        p, _ = cap.sample(u, v, _loft(style, u, v) + lift)
        if len(tail):
            p = np.vstack((p, tail))
        add(region, p, width, np.column_stack((u, v)), chain, layers, lane)

    if swept:
        # A low curved forelock, a high crest and a shorter opposing wing.
        # Successive tips break the contour at different heights.
        for i in range(11):
            t = i / 10
            root, _ = cap.sample(0.688 - 0.07 * t, 0.023 + 0.269 * t, 6 + 14 * t)
            path = [
                root,
                [24 - 22 * t, 139 + 64 * t, 101 - 53 * t],
                [-8 - 40 * t, 129 + 61 * t, 113 - 61 * t],
                [-38 - 39 * t, 113 + 50 * t, 105 - 70 * t],
                [-48 - 39 * t, 95 + 31 * t, 91 - 79 * t],
                [-40 - 57 * t, 83 + 40 * t + 4 * np.sin(12 * t), 85 - 103 * t],
            ]
            add(
                "bangs",
                path,
                25 + 11 * t,
                [
                    [0.68, 0.04 + 0.33 * t],
                    [0.43, 0.028 + 0.34 * t],
                    [0.11 + 0.143 * smooth(0.26, 0, t), 0.02 + 0.35 * t],
                ],
                0,
                layers=3 if i % 2 == 0 else 2,
                tuck_route="brow",
            )
        for i in range(6):
            t = i / 5
            flow(
                "bangs",
                [0.69, 0.78, 0.89, 0.982],
                np.array([0.016, 0.022, 0.037, 0.055]) + 0.28 * t,
                29,
                1,
                [6, 14, 12, 7],
                tail=[[79 + 4 * t, 81 + 15 * t, 42 - 53 * t]],
            )
    elif crop:
        # Alternate the leading and trailing teeth to avoid a straight fringe.
        for row in range(2):
            for i in range(13):
                s = (i - 6) / 6
                u = 0.5 + s * 0.377 - 0.013 * row
                tip = np.array(
                    [
                        65 * s - 6 + 5 * np.sin(3 * s) + rng.uniform(-3, 3),
                        105 + 21 * row - 6 * abs(s) + rng.uniform(-8, 7),
                        109 - 46 * s * s + rng.uniform(-2, 3),
                    ]
                )
                flow(
                    "bangs",
                    [u + 0.06, u + 0.04, u],
                    [0.251 + row * 0.10, 0.126 + row * 0.082, 0.027 + row * 0.064],
                    24 + 5 * row,
                    int(i >= 6),
                    [0, 6 + 4 * row, 10 + 7 * row],
                    tail=[tip],
                    layers=2 if i % 2 == 0 else 1,
                )
    elif long:
        # Comb the part through the leading row of the crown. Both wings
        # start on the same ridge and follow its changing height to the
        # temple before the free ends peel away toward the cheek.
        for side in (-1, 1):
            for t in np.linspace(0, 1, 9):
                v = np.array([0.009, 0.025, 0.023, 0.012]) + t * np.array([0.212, 0.205, 0.222, 0.265])
                u = np.r_[_part(style, v[0]), 0.5 + side * np.array([0.093, 0.217, 0.27 + 0.06 * t])]
                p, _ = cap.sample(u, v, _loft(style, u, v) + [2.5, 7, 10, 11])
                p[0, 0] -= side * 1.6
                tail = [
                    [side * (66 + 23 * t), 86 + 21 * t + 4 * side, 78 - 63 * t],
                    [side * (75 + 19 * t), 61 + 19 * t, 66 - 68 * t],
                    [side * (78 + 21 * t), 44 + 15 * t + 5 * side, 60 - 85 * t],
                    [side * (74 + 30 * t), 19 + 30 * t + 6 * np.sin(9 * t + side), 51 - 95 * t],
                ]
                add(
                    "bangs",
                    np.vstack((p, tail)),
                    33 - 3 * t,
                    [
                        [0.50, 0.03 + 0.27 * t],
                        [0.75 if side > 0 else 0.25, 0.03 + 0.29 * t],
                        [0.5 + 0.47 * side, 0.055 + 0.33 * t],
                    ],
                    int(side > 0),
                    layers=2,
                    tuck_route="brow",
                )
    else:
        for i in range(15):
            s = (i - 7) / 7
            flow(
                "bangs",
                0.5 + s * np.array([0.465, 0.45, 0.386, 0.239, 0.074]),
                [0.001, 0.094, 0.238, 0.372, 0.455],
                26,
                int(s > 0),
                [0, 3, 6, 5, 4],
                tail=[[s * 19, 171, -68]],
                layers=2 if i % 2 == 0 else 1,
            )

    for side in (-1, 1):
        j = int(side > 0)
        for i in range(12):
            t = i / 11
            if knot:
                u = 0.5 + side * np.array([0.49, 0.423, 0.32, 0.198, 0.084])
                v = np.linspace(0.164 + t * 0.691, 0.495, 5)
                flow("crown", u, v, 23, 2 + j, [1, 5, 6, 8, 4], tail=[[side * 14, 171, -70]])
            elif crop:
                u = 0.5 + side * np.array([0.03, 0.21, 0.355, 0.475]) - 0.021 * t
                v = np.array([0.412, 0.355, 0.304, 0.236]) + t * 0.353
                flow("crown", u, v, 20, 2 + j, [2, 10, 8, 5], layers=2)
            else:
                v = (
                    np.array([0.185, 0.20, 0.247, 0.34, 0.43])
                    + np.array([0.355, 0.353, 0.35, 0.317, 0.28]) * t
                )
                part = _part(style, v[0])
                start = part + (-0.005 if long else 0.013) * side
                u = np.linspace(start, 0.5 + side * 0.484, 5)
                flow("crown", u, v, 32, 2 + j, [1, 10, 11, 9, 7], layers=2 if i % 3 else 3)
        if long:
            # The extra guide at 0.52 overlaps both curtains where they
            # diverge in front of and behind the ear during the tuck.
            curtains = ((0, 0), (0.2, 0), (0.4, 0), (0.52, 0.35), (0.6, 1.29), (0.8, 0.44), (1, 0))
            for t, ear in curtains:
                arc = np.sin(t * np.pi)
                root, _ = cap.sample(0.5 + side * 0.173, 0.125 + 0.235 * t, 12)
                path = [
                    root,
                    [side * 75, 130, 74 - 109 * t],
                    [side * 94, 87, 55 - 108 * t - ear * 7],
                    [side * (91 + 10 * arc), 57, 47 - 92 * t - ear * 16],
                    [side * (81 + 15 * arc), 29, 40 - 88 * t - ear * 14],
                    [side * (76 + 13 * arc), 5, 36 - 84 * t - ear * 11],
                    [side * (71 + 9 * arc), -20, 39 - 79 * t - ear * 6],
                    [
                        side * (64 + 10 * arc + 3 * np.sin(12 * t)),
                        -34 + 4 * np.sin(15 * t),
                        43 - 78 * t,
                    ],
                ]
                # The morph is linear in XYZ. Separate the two curtains
                # at the ear, so even a half-tucked lock passes in front
                # of the helix or behind it instead of cutting through it.
                if t < 0.6:
                    route = "front_ear"
                    compact = [
                        [0.5 + side * 0.23, 0.14 + 0.16 * t],
                        [0.5 + side * 0.374, 0.066 + 0.033 * t],
                        [0.5 + side * 0.479, 0.008 + 0.027 * t],
                    ]
                else:
                    route = "rear_ear"
                    compact = [
                        [0.5 + side * 0.29, 0.20 + 0.185 * t],
                        [0.5 + side * 0.455, 0.695],
                        [0.5 + side * 0.486, 0.953],
                    ]
                if t == 0:
                    cheek = path[:2] + [
                        [side * 82, 87, 70],
                        [side * 81, 57, 65],
                        [side * 80, 29, 61],
                        [side * 76, 5, 56],
                        [side * 69, -20, 53],
                        [side * 63, -31, 55],
                    ]
                    add("sides", cheek, 29, compact, 2 + j, layers=2, tuck_route=route)
                add("sides", path, 29 + 4 * arc, compact, 2 + j, layers=3, tuck_route=route)
        else:
            for i in range(3 if knot else 6):
                t = i / 5
                # Sideburns leave the concha and the eye aperture unobstructed.
                length = (46 if knot else 22 if crop else 36) * (1 - 0.52 * t)
                tail = [
                    [side * (76 + 3 * t), 82, 40 - t * 16],
                    [side * (78 + 8 * t), 76 - 0.48 * length, 37 - t * 10],
                    [side * (74 + 8 * t), 74 - length, 32 - t * 8],
                ]
                if knot:
                    tail[-1] = [side * 79, 21 + 14 * t, 48 - 8 * t]
                flow(
                    "sides",
                    0.5 + side * np.array([0.312, 0.412, 0.475]),
                    [0.088 + 0.1 * t, 0.071 + 0.12 * t, 0.032 + 0.14 * t],
                    11 if knot else 17,
                    j,
                    [2, 6, 5],
                    tail=tail,
                    layers=2,
                    lane=2 if knot else 1,
                )
    for i in range(21):
        s = (i - 10) / 10
        start = 0.5 + s * 0.396
        chain = (4 if long else 2) + int(s > 0)
        if knot:
            flow(
                "back",
                0.5 + s * np.array([0.447, 0.407, 0.295, 0.196, 0.092]),
                [0.88, 0.76, 0.66, 0.59, 0.525],
                22,
                chain,
                [1, 6, 6, 8, 4],
                tail=[[17 * s, 166, -71]],
                layers=1,
            )
            continue
        u = np.linspace(start, 0.5 + s * 0.459, 5)
        v = np.linspace(0.362 + 0.11 * abs(s), 0.861 - 0.042 * s * s, 5)
        if crop:
            flow("back", u, v, 21, chain, [1, 6, 6, 4, 3], layers=2)
        elif long:
            az = 1.16 * s
            # Start the outer locks under the crown. Otherwise the dark
            # roots of the short back layer break through behind the ear.
            shoulder = smooth(0.36, 1, abs(s))
            roots = u[:3] - s * shoulder * np.array([0.25, 0.1, 0])
            p, _ = cap.sample(roots, v[:3], _loft(style, roots, v[:3]) + [0, 7, 10])
            tail = [
                [(95 + 5 * shoulder) * np.sin(az), 66, -101 * np.cos(az)],
            ]
            # The long layer curls inside the jacket. A separate short
            # layer peels away above it, with a jagged shoulder line.
            az += 0.08 * np.sin(8 * s) * (1 - shoulder)
            tail.extend(
                [
                    [(90 + 6 * shoulder) * np.sin(az), 37, -91 * np.cos(az)],
                    [77 * np.sin(az - 0.04), 7, -77 * np.cos(az - 0.04)],
                    [77 * np.sin(az), -13, -78 * np.cos(az)],
                    [77 * np.sin(az + 0.075), -24 + 5 * np.sin(12 * s), -79 * np.cos(az + 0.075)],
                ]
            )
            compact = np.column_stack((u, v))
            route = "rear_ear" if abs(s) > 0.80 else "cap"
            if route == "rear_ear":
                compact = [[0.5 + s * 0.41, 0.56], [0.5 + s * 0.478, 0.82], [0.5 + s * 0.481, 0.958]]
            add("back", np.vstack((p, tail)), 36, compact, chain, layers=2, tuck_route=route)
            if i % 2 == 0:
                flick = [
                    [96 * np.sin(az + 0.05), 52, -103 * np.cos(az + 0.05)],
                    [98 * np.sin(az + 0.12), 37, -104 * np.cos(az + 0.12)],
                    [107 * np.sin(az + 0.19), 29 + 4 * np.sin(17 * s), -111 * np.cos(az + 0.19)],
                ]
                add("back", np.vstack((p, tail[0], flick)), 31, compact, chain, layers=1, tuck_route=route)
        else:
            end, n = cap.sample(u[-1], v[-1], 11)
            flow(
                "back",
                u,
                v,
                26,
                chain,
                [0, 9, 8, 7, 5],
                tail=[end + 3 * n + [-6, -13 + 5 * np.cos(i * 4), 0]],
            )
    if knot:
        # Oblique loops around a gathered core. The tie and the solid center
        # below are part of the same draw as these overlapping ribbons.
        for i in range(22):
            a = 2 * np.pi * i / 22
            b = np.linspace(-1.62, 1.59, 8)
            phi = a + 1.09 * np.sin(b) + 0.45 * b
            q = np.column_stack((51 * np.sin(phi) * np.cos(b), 46 * np.sin(b), -49 * np.cos(phi) * np.cos(b)))
            q[:, 1:] = q[:, 1:] @ np.array([[0.81, 0.586], [-0.586, 0.81]])
            add(
                "ponytail",
                q + [0, 193, -76],
                28,
                [
                    [0.38 + 0.24 * i / 22, 0.612],
                    [0.50 + 0.192 * np.sin(a), 0.51 + 0.038 * np.cos(a)],
                    [0.42 + 0.16 * i / 22, 0.353],
                ],
                2 + int(i > 10),
                layers=2,
            )
    return groups


def _proxy(p):
    x, y, z = np.moveaxis(p, -1, 0)
    return unit(np.stack((x, np.maximum(y - 83, -30) * 0.62, (z - 5) * 0.703), axis=-1))


def _frames(p, bun=False):
    n = unit(p - [0, 193, -76]) if bun else _proxy(p)
    # The two sweeps use the bisector of normalized chords.
    d = unit(np.diff(p, axis=0))
    tangent = unit(np.vstack((d[0], d[:-1] + d[1:], d[-1])))
    return bishop_frames(tangent, n)


def _comb_path(cap, lock, rows, tuck):
    t = np.linspace(0, 1, rows)
    if tuck:
        uv = lock.tuck_uv
        u, v = [np.interp(t, np.linspace(0, 1, len(uv)), a) for a in uv.T]
        # Keep free ends away from the ears and neck opening. Finer locks
        # sit higher on the liner so a close crop still has texture.
        lift = 4.4 + 0.51 * lock.lane + 0.7 * t
        if lock.tuck_route == "brow":
            lift += 8.42 * smooth(0.133, 0.054, v)
        elif lock.tuck_route == "front_ear":
            lift += 7.3 * smooth(0.06, 0.72, t)
        elif lock.tuck_route == "rear_ear":
            lift += 8.15 * smooth(0.39, 0.76, v)
        p, _ = cap.sample(0.044 + 0.912 * u, 0.016 + 0.923 * v, lift)
    else:
        p = (lock.guide.anchors - cap.head) * 1000
    p = resample_guide(p, rows - 1)
    side, n = _frames(p, lock.guide.region == "ponytail" and not tuck)
    angle = (lock.roll * np.sin(3.8 * t) * (0.2 if tuck else 1.0))[:, None]
    side = side * np.cos(angle) + n * np.sin(angle)
    shoulder = 0.78 if lock.guide.region in ("sides", "back") else 0.68
    edge = (0.49 + 0.51 * smooth(0, 0.19, t)) * (1 - 0.928 * smooth(shoulder, 1.0, t))
    # Limit the section width to the local bend radius before sweeping a V.
    seg = np.diff(p, axis=0)
    turn = np.maximum(np.linalg.norm(np.diff(unit(seg), axis=0), axis=1), 1e-6)
    limit = 0.61 * np.linalg.norm(seg, axis=1) / np.maximum(np.r_[0, turn], np.r_[turn, 0])
    limit = np.minimum(np.r_[limit[0], limit], np.r_[limit, limit[-1]])
    half = np.minimum(limit, edge * lock.guide.width * (240 if tuck else 500))
    for _ in range(2):
        half[1:-1] = np.minimum(limit[1:-1], (half[:-2] + half[1:-1] * 2 + half[2:]) * 0.25)
    return p, side, half


def _sweep_numpy(paths):
    """Matching polyline sweep for preview and tests without bpy."""
    verts, faces = [], []
    start = 0
    for p, side, r in paths:
        d = unit(np.diff(p, axis=0))
        axis = unit(np.vstack((d[0], d[:-1] + d[1:], d[-1])))
        side = unit(side - (side * axis).sum(1)[:, None] * axis)
        profile = np.asarray(_V_PROFILE)
        vertices = (
            side[:, None] * profile[None, :, 0, None]
            + np.cross(axis, side)[:, None] * profile[None, :, 1, None]
        )
        bend = np.vstack(([0, 0, 0], d[1:] - d[:-1], [0, 0, 0]))
        length = np.linalg.norm(bend, axis=1)
        # Blender limits the turning angle. Its miter multiplier is the
        # secant of half that angle, including on tightly folded bun loops.
        cosine_sq = np.maximum(1 - length**2 / 4, np.cos(0.5 * _MITER_LIMIT_RAD) ** 2)
        correction = 1 / np.sqrt(cosine_sq) - 1
        b = bend / np.maximum(length[:, None], 1.0e-9)
        vertices += (
            b[:, None, :] * (vertices * b[:, None, :]).sum(2, keepdims=True) * correction[:, None, None]
        )
        verts.append((p[:, None] + vertices * r[:, None, None]).reshape(-1, 3))
        faces.append(grid(len(p), 3) + start)
        start += len(p) * 3
    return np.vstack(verts), np.vstack(faces)


def _sweep_blender(paths):
    """Construct Curves from lists of positions/offsets, then sweep an open V.

    GN owns the evaluated positions, miter correction and strip topology.
    Sample Index transfers authored parallel transport and section radius
    across the new curve domain, before Curve to Mesh duplicates the points.
    """
    import bpy

    if bpy.app.version[:2] != (5, 3):
        raise RuntimeError("The scalp bake requires Blender 5.3")
    xyz, sides, widths = map(np.concatenate, zip(*paths, strict=True))
    obj = curves_groom.new_hair_curves(
        bpy.context.scene, [p for p, _, _ in paths], widths, name="Scalp guides"
    )
    carrier = obj.data
    tree = bpy.data.node_groups.new("Scalp_Cap / cambered locks", "GeometryNodeTree")
    try:
        for name, dtype, prop, data in (
            ("across", "FLOAT_VECTOR", "vector", sides),
            ("radius_mm", "FLOAT", "value", widths),
        ):
            attr = carrier.attributes.new(name, dtype, "POINT")
            attr.data.foreach_set(prop, np.ascontiguousarray(data, dtype=np.float32).ravel())
        for mode in ("INPUT", "OUTPUT"):
            tree.interface.new_socket(name="Geometry", in_out=mode, socket_type="NodeSocketGeometry")
        node, link = tree.nodes.new, tree.links.new
        src, dst = node("NodeGroupInput"), node("NodeGroupOutput")
        index = node("GeometryNodeInputIndex").outputs[0]

        def sample(name=None, dtype="FLOAT_VECTOR"):
            s = node("GeometryNodeSampleIndex")
            s.data_type = dtype
            link(src.outputs[0], s.inputs["Geometry"])
            if name:
                a = node("GeometryNodeInputNamedAttribute")
                a.data_type = dtype
                a.inputs["Name"].default_value = name
                field = a.outputs["Attribute"]
            else:
                field = node("GeometryNodeInputPosition").outputs[0]
            link(field, s.inputs["Value"])
            link(index, s.inputs["Index"])
            return s.outputs[0]

        def combine(dtype, values):
            c = node("GeometryNodeCombineList")
            c.data_type = dtype
            for i, v in enumerate(values):
                if i:
                    c.combine_list_items.new()
                c.inputs[i].default_value = v
            return c.outputs[0]

        def construct(positions, offsets):
            c = node("GeometryNodeConstructCurves")
            link(positions, c.inputs["Positions"])
            link(combine("INT", offsets), c.inputs["Curve Offsets"])
            return c.outputs[0]

        positions = node("GeometryNodeFieldToList")
        positions.list_items.new("VECTOR", "Position")
        positions.inputs["Count"].default_value = len(xyz)
        link(sample(), positions.inputs["Position"])
        offsets = np.cumsum([0] + [len(p) for p, _, _ in paths]).tolist()
        guide = construct(positions.outputs[0], offsets)
        frame = node("GeometryNodeSetCurveNormal")
        frame.inputs["Mode"].default_value = "Free"
        link(guide, frame.inputs["Curve"])
        link(sample("across"), frame.inputs["Normal"])
        sweep = node("GeometryNodeCurveToMesh")
        sweep.inputs["Miter Scale"].default_value = True
        sweep.inputs["Miter Scale Limit"].default_value = _MITER_LIMIT_RAD
        link(frame.outputs[0], sweep.inputs["Curve"])
        link(construct(combine("VECTOR", _V_PROFILE), [0, 3]), sweep.inputs["Profile Curve"])
        link(sample("radius_mm", "FLOAT"), sweep.inputs["Scale"])
        link(sweep.outputs[0], dst.inputs[0])
        obj.modifiers.new("Sweep", "NODES").node_group = tree
        result = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        geometry = result.evaluated_geometry()
        evaluated = geometry.mesh
        vertices = np.empty((len(evaluated.vertices), 3), np.float32)
        quads = np.empty((len(evaluated.polygons), 4), np.int32)
        evaluated.vertices.foreach_get("co", vertices.ravel())
        evaluated.loops.foreach_get("vertex_index", quads.ravel())
        if (
            len(vertices) != 3 * len(xyz)
            or len(quads) != 2 * (len(xyz) - len(paths))
            or not np.allclose(vertices[1::3], xyz, atol=2e-5)
        ):
            raise RuntimeError("Unexpected Geometry Nodes strand topology")
        return vertices.astype(float), quads[:, [0, 1, 3, 1, 2, 3]].reshape(-1, 3).astype(np.uint32)
    finally:
        bpy.data.batch_remove((obj, carrier, tree))


def _lift(p, style):
    # The base cap follows the neutral skull. Mobile chords, the raised
    # brow and extreme eye tilt need extra room below the frontal hairline.
    origin = np.array([0, 82, 6])
    x, y, z = p.T
    brow = smooth(48, 79, z) * smooth(131, 95, y)
    radii = np.column_stack((83 + 4 * brow, 107 + 0 * y, 103 + 10 * brow))
    r = np.linalg.norm((p - origin) / radii, axis=1)
    weight = smooth(68, 92, y) + smooth(49, 76, z) * (1 - smooth(68, 92, y))
    if style == STYLES[2]:
        # The radial brow guard would pull the part away from its roots.
        weight *= 1 - 0.84 * smooth(50, 18, abs(x)) * smooth(96, 115, y) * smooth(65, 91, z)
    return p + (p - origin) * (weight * np.maximum(1 / r - 1, 0))[:, None]


def _under_band(p, style, cap, mobile):
    """Ease the comb into the shared elliptical strap and its two lens seats."""
    p = p.copy()
    x, y, z = p.T
    _, dy, dz = np.asarray(clearance(cap, style)["foreheadOffsetM"]) * 1000
    r = np.hypot(x / 91, (z - 5 - dz) / 112)
    band_y = 101 + 0.234 * (z - dz) + dy
    half = 23 + 14 * smooth(49, 95, z)
    if mobile and style == STYLES[2]:
        # Keep long, coarse mobile segments inside the strap between rows.
        half += 5 * smooth(75, 42, abs(z))
    weight = smooth(half + 23, half, abs(y - band_y))
    # Following the band is a constraint only in the contact region, so
    # loose crown peaks and shoulder ends retain their individual shapes.
    k = 1 - weight * np.maximum(r - 1, 0) / np.maximum(r, 0.001)
    x *= k
    z[:] = (z - 5 - dz) * k + 5 + dz
    return p


def _feathered_core(cap, u, v, mobile):
    """Extend the lateral edges of one scalp patch without a seam or a new draw."""
    # Roll the same opaque grid down under both side curtains. The
    # original lateral cap boundary stops just above the helix.
    curtain = 0.175
    root = np.clip(u, curtain, 1 - curtain)
    t = np.abs(u - root) / curtain
    side = np.sign(u - 0.5)
    # Stop at the turn of the nape before the scalp doubles back.
    scalp_v = v * (1 - 0.22 * smooth(0.09, 0.325, abs(root - 0.5)))
    p, n = cap.sample(root, scalp_v, 2 + 0.81 * (_loft(STYLES[2], root, scalp_v) - 2))

    # Blend down to the hem under the locks, turning inward at the jaw.
    y = p[..., 1] * (1 - t) + t * (-12 + 12 * (2 * v - 1) ** 2)
    if mobile:
        # Seat a row at the top of the ear so the coarser chords follow
        # the hollow in front of it even at grazing incidence.
        y -= 8 * smooth(50, 82, y) * smooth(118, 90, y) * smooth(0, 0.24, t)
    z = p[..., 2] * (1 - t) + t * (46 - 123 * v)
    # The mobile side cards take a shorter chord across the temple.
    # Seat the lining an extra millimeter inside them above the ear.
    inset = 8 if mobile else 7
    x = 92 - 0.005 * (z + 2) ** 2 - inset * smooth(65, 103, y) * smooth(69, 45, z)
    x -= 0.0037 * np.maximum(50 - y, 0) ** 2
    x -= 19 * smooth(-44, -66, z) * smooth(68, 9, y)
    cheek = smooth(0.21, 0, v) * smooth(105, 83, y) * smooth(5, 36, y)
    x += (60 - 0.1 * (y - 50) - x) * cheek
    z += 11 * cheek
    # Follow the hollow in front of the ear. Compensate for the longer
    # mobile chords at the turn where the lining rolls over the helix.
    slope, rim, turn = (0.19, 71.5, 17.5) if mobile else (0.22, 72, 17)
    temple = smooth(41, 23, z) * smooth(5, turn, z) * smooth(105, 85, y)
    x += (np.clip(65 + slope * (y - 32), 65, rim) - x) * temple
    r = smooth(0, 0.27, t)
    p[..., 0] = p[..., 0] * (1 - r) + side * x * r
    p[..., 1], p[..., 2] = y, z
    n = unit(n * (1 - r[..., None]) + _proxy(p) * r[..., None])

    # Retract the hem with the locks, inside the inset rim of the ear pads.
    tucked, _ = cap.sample(u, v * 0.933, 2.7)
    tx, ty, tz = np.moveaxis(tucked, -1, 0)
    ty -= 42 * t
    tz -= 15 * t * smooth(0.25, 0.76, v)
    pad = (10 + 8 * smooth(99, 78, ty)) * smooth(42, 10, abs(tz + 7))
    tx += side * smooth(0, 0.48, t) * pad
    return p, n, tucked


def _core(cap, style, mobile):
    """Keep a continuous, opaque cap even where several masked tips overlap."""
    long = style == STYLES[2]
    columns = (29 if mobile else 41) if long else (23 if mobile else 33)
    u, v = np.meshgrid(np.linspace(0, 1, columns), np.linspace(0, 0.923, 21 if mobile else 33))
    f = grid(*u.shape)
    if long:
        p, n, tucked = _feathered_core(cap, u, v, mobile)
        # Mirrored diagonals follow the same fold at both ears. Reverse
        # the reflected triangles to keep the winding outward in both poses.
        left = f[(f % columns).max(1) <= columns // 2]
        mirror = np.arange(u.size, dtype=f.dtype).reshape(u.shape)[:, ::-1].ravel()
        f = np.vstack((left, mirror[left[:, ::-1]]))
    else:
        p, n = cap.sample(u, v, _loft(style, u, v))
        tucked, _ = cap.sample(u, v * 0.933, 2.7)
    uv = np.stack(((0.19 + 0.72 * u) / LANES, 0.11 + 0.73 * v), axis=-1)
    return p.reshape(-1, 3), tucked.reshape(-1, 3), uv.reshape(-1, 2), f, n.reshape(-1, 3)


def _bun(cap, mobile):
    """The knot has a wrapped center behind the loops, with welded poles."""
    n, m = (20, 10) if mobile else (32, 16)
    a, b = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.arange(1, m) * np.pi / m)
    ball = np.stack((np.sin(b) * np.sin(a), np.cos(b), np.sin(b) * np.cos(a)), axis=-1)
    ball = np.vstack(([0, 1, 0], ball.reshape(-1, 3), [0, -1, 0]))
    v = ball * [45, 39, 42] + [0, 193, -76]
    tuck, _ = cap.sample(0.5 + 0.122 * ball[:, 0], 0.461 - 0.071 * ball[:, 1], 4.6 - 0.9 * ball[:, 2])
    uv = np.stack(((0.55 + 0.36 * ball[:, 0]) / LANES, 0.5 - 0.38 * ball[:, 1]), axis=-1)
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([0, i + 1, j + 1])
        for k in range(m - 2):
            a, b = 1 + n * k + i, 1 + n * k + j
            faces.extend([[a, a + n, b], [b, a + n, b + n]])
        faces.append([len(ball) - 1, 1 + n * (m - 2) + j, 1 + n * (m - 2) + i])
    return v, tuck, uv, np.array(faces, dtype=np.uint32), ball


def _tie(cap, mobile):
    """A tight wrap of darker hair under the top knot, sharing its atlas."""
    a = np.linspace(0, 2 * np.pi, 17 if mobile else 29)
    h = np.array([-8, -6, 0, 6, 8])
    r = np.array([35, 39, 40, 39, 35])
    axis = unit([0, 0.73, -0.68])
    side = np.array([1, 0, 0])
    radial = np.cos(a)[:, None] * side + np.sin(a)[:, None] * np.cross(axis, side)
    p = [0, 169, -55] + h[:, None, None] * axis + radial[None] * r[:, None, None]
    t, _ = cap.sample(0.5 + 0.118 * np.cos(a), 0.5 + 0.06 * np.sin(a), 3.54 + h[:, None] * 0.054)
    u, v = np.meshgrid((0.035 + 0.09 * a / (2 * np.pi)) / LANES, 0.5 - 0.051 * h)
    uv = np.stack((u, v), axis=-1)
    n = np.broadcast_to(radial, p.shape)
    return p.reshape(-1, 3), t.reshape(-1, 3), uv.reshape(-1, 2), grid(*u.shape), n.reshape(-1, 3)


def _rows(locks, budget):
    """Spend the same number of triangles at either backend. Favor long locks."""
    lengths = np.array([np.linalg.norm(np.diff(s.guide.anchors, axis=0), axis=1).sum() for s in locks])
    cost = np.sqrt(lengths) * np.array(
        [1.14 if s.guide.region in ("bangs", "ponytail") else 1 for s in locks]
    )
    count = min(budget // 4, 24 * len(locks))
    if count < len(cost) * 4:
        raise ValueError("Too many guides for this triangle budget")
    fine = (count - len(cost) * 4) * cost / cost.sum()
    seg = 4 + np.floor(fine).astype(int)
    seg[np.argsort(seg - fine, kind="stable")[: count - seg.sum()]] += 1
    return seg + 1


def _tangent_frame(p, faces, uv):
    """Follow the atlas +U axis so tangent.w reconstructs the strand flow along +V."""
    a, b, c = p[faces].transpose(1, 0, 2)
    u, v, w = uv[faces].transpose(1, 0, 2)
    du, dv = (v - u).T
    eu, ev = (w - u).T
    det = du * ev - dv * eu
    if np.any(abs(det) < 1e-12):
        raise ValueError("Degenerate hair UV triangle")
    # Smooth the geometric normal across the gathered bun, but keep separate
    # tangent frames where the two hemispheres mirror the same atlas lane.
    keys = 2 * faces + (det < 0)[:, None]
    unique, indices = np.unique(keys, return_inverse=True)
    indices = indices.reshape(faces.shape).astype(np.uint32)
    source = unique // 2
    n = unit(normals(p, faces))[source]
    across = unit((b - a) * ev[:, None] - (c - a) * dv[:, None]) * np.sign(det)[:, None]
    tangent = np.zeros_like(n)
    for column in indices.T:
        np.add.at(tangent, column, across)
    tangent = unit(tangent - n * (n * tangent).sum(1, keepdims=True))
    return source, indices, n, np.column_stack((tangent, 1.0 - 2.0 * (unique % 2)))


def build_groom(
    cap: ScalpCap, style: str, *, mobile: bool = False, chunks=None, blender: bool = False
) -> Groom:
    """Join the opaque mass and selected card chunks in a single indexed primitive."""
    if style not in STYLES:
        raise ValueError(f"Unknown hairstyle {style!r}")
    groups = guide_chunks(cap, style) if chunks is None else chunks
    if not groups or set(groups) - set(CHUNKS):
        raise ValueError("Expected named scalp guide chunks")
    locks = [lock for name in CHUNKS for lock in groups.get(name, ())]
    if not locks:
        raise ValueError("Expected at least one lock")
    core = [_core(cap, style, mobile)]
    if groups.get("ponytail"):
        core.extend((_bun(cap, mobile), _tie(cap, mobile)))
    positions, tucked, uv, faces, proxy = (list(x) for x in zip(*core, strict=True))
    for i in range(1, len(core)):
        faces[i] = faces[i] + sum(map(len, positions[:i]))
    ncore = sum(map(len, positions))
    chain_indices = {key: i for i, key in enumerate(sorted({lock.chain for lock in locks}))}
    count = len(chain_indices)
    budget = 5560 if mobile else 10960
    if style == STYLES[2]:
        budget = 6000 if mobile else 12000
    budget -= sum(map(len, faces))
    rows = _rows(locks, budget)
    sweep = _sweep_blender if blender else _sweep_numpy
    paths = [_comb_path(cap, lock, num, False) for lock, num in zip(locks, rows, strict=True)]
    alt = [_comb_path(cap, lock, num, True) for lock, num in zip(locks, rows, strict=True)]
    verts, f = sweep(paths)
    verts = _lift(verts, style)
    folded, ft = sweep(alt)
    if not np.array_equal(f, ft):
        raise RuntimeError("hatTuck must preserve every card index")
    positions.append(verts)
    tucked.append(folded)
    faces.append(f + ncore)
    cards_proxy = _proxy(verts)
    proxy.append(cards_proxy)
    js = np.zeros((ncore + len(verts), 4), dtype=np.uint16)
    ws = np.zeros_like(js, dtype=float)
    ws[:, 0] = 1
    paths_by_chain = [[] for _ in range(count)]
    k = ncore
    for lock, num, (p, _, _) in zip(locks, rows, paths, strict=True):
        t = np.linspace(0, 1, num)
        if lock.guide.region == "ponytail":
            section = slice(k - ncore, k - ncore + 3 * num)
            cards_proxy[section] = unit(verts[section] - [0, 193, -76])
        # The dense lanes stop just before the broken, transparent tip.
        uv.append(
            np.column_stack(
                (
                    np.tile((lock.lane + np.array([0.036, 0.5, 0.964])) / LANES, num),
                    np.repeat(0.012 + 0.95 * t, 3),
                )
            )
        )
        paths_by_chain[chain_indices[lock.chain]].append(resample_guide(p, 5)[2:5])
        # Anchor the seated part of the band. Apply continuous weights to
        # the last third of the lock, with no stiff, single-row hinge.
        idx = slice(k, k + 3 * num)
        s = 1 + 3 * chain_indices[lock.chain]
        js[idx, 1:] = [s, s + 1, s + 2]
        motion = 0.48 if lock.guide.region == "ponytail" else 0.88
        free = smooth(0.44, 1, t) * motion
        b = smooth(0.45, 0.78, t)
        c = smooth(0.78, 1, t)
        ws[idx] = np.repeat(np.column_stack((1 - free, free * (1 - b), free * (b - c), free * c)), 3, axis=0)
        k += 3 * num
    chains = []
    for paths in paths_by_chain:
        # Use an actual center guide, not the mean of opposite sides
        # of a loop, which can place a physical joint in the cranium.
        mid = np.median(paths, axis=0)
        representative = min(paths, key=lambda q: np.linalg.norm(q - mid))
        chains.append(cap.head + representative * 0.001)
    p = _under_band(np.vstack(positions), style, cap, mobile)
    # Budget secondary motion against the two seats. Summing arc lengths
    # bounds displacement even if every joint rotates in the same direction.
    # The long free ends keep more travel than the brow and the strap.
    folded = np.vstack(tucked)
    for i, chain in enumerate(chains):
        mask = js[:, 1] == 1 + 3 * i
        q = (chain - cap.head) * 1000
        a = _swing(style, i)
        angles = np.array([a, a * 1.45 * 1.27, a * 1.9])
        cumulative = np.cumsum(ws[mask, 1:][:, ::-1], axis=1)[:, ::-1]

        def reach(points, q=q, angles=angles, cumulative=cumulative):
            return (cumulative * angles * np.linalg.norm(points[:, None] - q, axis=2)).sum(1)

        _, y, z = p[mask].T
        band = smooth(15, 42, abs(y - 101 - 0.234 * z))
        limit = 0.65 + band * (1.1 + 3.2 * smooth(75, 8, y) + 1.9 * smooth(130, 195, y))
        limit *= 1 - 0.44 * smooth(55, 100, z) * smooth(151, 92, y)
        factor = np.minimum(
            limit / np.maximum(reach(p[mask]), 0.001), 2.55 / np.maximum(reach(folded[mask]), 0.001)
        )
        ws[mask, 1:] *= np.minimum(factor, 1)[:, None]
        ws[mask, 0] = 1 - ws[mask, 1:].sum(1)
    texcoords = np.vstack(uv)
    ids, f, n, tangent = _tangent_frame(p, np.vstack(faces), texcoords)
    mesh = HairMesh(cap.head + p[ids] * 0.001, n, tangent, texcoords[ids], f, np.vstack(proxy)[ids])
    return Groom(mesh, (folded - p)[ids] * 0.001, js[ids], ws[ids], tuple(chains), clearance(cap, style))


def _strand_textures(source, size):
    """Resample matched Cycles passes, reserving an opaque, shaded scalp lane."""
    edges = np.rint(np.linspace(0, size, LANES + 1)).astype(int)
    lanes = (0, 0, 1, 2, 2, 3)
    height = size // 2
    for name, master, _ in atlas_baker.strand_maps(source):
        parts = []
        cells = np.rint(np.linspace(0, master.shape[1], atlas_baker.ATLAS_LANES + 1)).astype(int)
        for i, src in enumerate(lanes):
            region = master[:, cells[src] : cells[src + 1]]
            width = edges[i + 1] - edges[i]
            if name == "albedo":
                luma = srgb_to_linear(region[:, :, :3]).mean(axis=2)
                gray = area_resize(luma, height, width)
                a = area_resize(region[:, :, 3], height, width) / 255
                if i == 0:
                    a.fill(1)
                    gray = (0.175 + 0.66 * gray) * 0.92
                    gray[:, : round(width * 0.15)] *= 0.27
                else:
                    # Compress only the broad central tufts. The two outer
                    # lanes retain irregular Cycles edges and split ends.
                    x = np.linspace(-1, 1, width)
                    body = smooth(0.89 - 0.035 * i, 0.63 - 0.04 * i, abs(x))
                    tip = smooth(1, 0.89, np.linspace(0, 1, height))[:, None]
                    a = np.maximum(np.minimum(a * 1.4, 1), body * tip)
                    gray = np.clip(0.155 + gray * 0.81, 0, 1)
                parts.append(np.stack((gray, gray, gray, a), axis=2))
            else:
                parts.append(area_resize(region, height, width))
        data = np.concatenate(parts, axis=1)
        if name == "albedo":
            yield name, data
        else:
            yield name, rgb8(data)


def encode_atlas(source: Path, directory: Path, *, mobile: bool = False):
    """Write one tier. Pass every corrected mip to toktx instead of filtering again."""
    from PIL import Image

    size = 512 if mobile else 1024
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in _strand_textures(source, size):
        dest = directory / f"{name}.ktx2"
        if name == "albedo":
            images = []
            levels = atlas_baker.coverage_preserving_mipmaps(
                data, lanes=LANES, cutoff=CUTOFF, levels=None, etc1s=True
            )
            for index, level in enumerate(levels):
                rgba = rgb8(level * 255)
                rgba[:, :, :3] = rgb8(linear_to_srgb(level[:, :, :3]))
                path = directory / f"mip-{index}.png"
                Image.fromarray(rgba).save(path)
                images.append(path)
            tools.run_toktx(
                dest, images, codec="etc1s", oetf="srgb", genmipmap=False, mipmap=True, qlevel=235, clevel=3
            )
        else:
            path = directory / f"{name}.png"
            Image.fromarray(data).save(path)
            tools.run_toktx(dest, path, codec="uastc", oetf="linear", primaries="none")
        tools.ktx_validate(dest)


def _material(doc, directory):
    d = doc.data
    d["extensionsRequired"] = ["KHR_texture_basisu"]
    d["extensionsUsed"] = ["KHR_texture_basisu", "VRMC_springBone", "VRMC_springBone_limit"]
    d["images"], d["textures"] = [], []
    d["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    for i, name in enumerate(("albedo", "flow", "depth")):
        payload = (directory / f"{name}.ktx2").read_bytes()
        d["images"].append(
            {"name": "hair_" + name, "bufferView": doc.view(payload), "mimeType": "image/ktx2"}
        )
        d["textures"].append(
            {"name": "hair_" + name, "sampler": 0, "extensions": {"KHR_texture_basisu": {"source": i}}}
        )
    d["materials"] = [
        {
            "name": "Hair_Cards",
            "alphaMode": "MASK",
            "alphaCutoff": CUTOFF,
            "doubleSided": True,
            "normalTexture": {"index": 1, "scale": 0.085},
            "occlusionTexture": {"index": 2, "strength": 0.38},
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0,
                "roughnessFactor": 0.68,
                "metallicRoughnessTexture": {"index": 2},
            },
            "extras": {
                "flowMap": "hair_flow",
                "depthMap": "hair_depth",
                "depthMapChannels": "rgb",
                "depthPacking": ["depth", "ambientOcclusion", "strandId"],
                "flowPacking": ["flowU", "flowV", "normalZ"],
                "celAlphaMode": "opaque",
            },
        }
    ]


def _swing(style, index):
    return 0.049 if style == STYLES[2] and index >= 2 else 0.032


def _spring_rig(doc, groom, head, style):
    """Use the rest head as the sole root. Child offsets are relative, binds are global."""
    nodes = doc.data["nodes"]
    nodes.append({"name": "head", "translation": head.tolist(), "children": []})
    pivots = [head]
    springs = []
    for i, chain in enumerate(groom.chains):
        parent = 0
        joints = []
        loose = style == STYLES[2] and i >= 2
        for j, point in enumerate(chain):
            idx = len(nodes)
            nodes[parent].setdefault("children", []).append(idx)
            nodes.append({"name": f"hair_{i:02d}_{j}", "translation": (point - pivots[parent]).tolist()})
            parent = idx
            pivots.append(point)
            a = _swing(style, i) * (1 + j * 0.45)
            if j == 0:
                limit = {"cone": {"angle": a}}
            elif j == 1:
                limit = {"spherical": {"pitch": [-a * 0.56, a * 0.77], "yaw": [-a, a]}}
            else:
                limit = {"hinge": {"angle": a}}
            joints.append(
                {
                    "node": idx,
                    "hitRadius": 0.003,
                    "stiffness": (1.7 if loose else 2.75) - 0.2 * j,
                    "gravityPower": 0.016 if loose else 0.007,
                    "gravityDir": [0, -1, 0],
                    "dragForce": 0.49 if loose else 0.62,
                    "extensions": {"VRMC_springBone_limit": {"specVersion": "1.0", "limit": limit}},
                }
            )
        springs.append({"name": f"{style}_{i:02d}", "joints": joints, "colliderGroups": [0]})
    colliders = []
    for offset, tail, radius in [
        ([0, 0.044, 0.003], [0, 0.12, 0.003], 0.068),
        ([0, 0.046, 0.042], [0, 0.084, 0.042], 0.054),
        ([0, 0.016, -0.012], [0, -0.098, -0.031], 0.049),
    ]:
        colliders.append(
            {"node": 0, "shape": {"capsule": {"offset": offset, "tail": tail, "radius": radius}}}
        )
    doc.data["extensions"] = {
        "VRMC_springBone": {
            "specVersion": "1.0",
            "springs": springs,
            "colliders": colliders,
            "colliderGroups": [{"name": "Head and neck", "colliders": [0, 1, 2]}],
        }
    }
    ibm = np.tile(np.eye(4), (len(nodes), 1, 1))
    ibm[:, :3, 3] = -np.asarray(pivots)
    doc.data["skins"] = [
        {
            "name": "Hair",
            "skeleton": 0,
            "joints": list(range(len(nodes))),
            "inverseBindMatrices": doc.add(ibm, "MAT4"),
        }
    ]
    # VRM solves segments, so the last weighted joint needs a tip to
    # activate its hinge. Tips are neither skinned nor duplicate pivots.
    for i, (spring, chain) in enumerate(zip(springs, groom.chains, strict=True)):
        last = spring["joints"][-1]["node"]
        nodes[last]["children"] = [len(nodes)]
        spring["joints"].append({"node": len(nodes), "hitRadius": 0.002})
        # The last segment points inward at the nape. Limit the unweighted
        # handle to 30 mm so the neck capsule does not preload the hinge.
        arm = chain[-1] - chain[-2]
        tip = arm * min(0.9, 0.030 / np.linalg.norm(arm))
        nodes.append({"name": f"hair_{i:02d}_tip", "translation": tip.tolist()})


def write_groom(groom: Groom, cap: ScalpCap, style: str, directory: Path, path: Path):
    """Write the lossless input to the workspace game packer."""
    doc = Document()
    _material(doc, directory)
    _spring_rig(doc, groom, cap.head, style)
    attrs = {
        k: doc.add(v, f"VEC{v.shape[1]}", target=ARRAY_BUFFER, bounds=k == "POSITION")
        for k, v in groom.mesh.attributes.items()
    }
    attrs["JOINTS_0"] = doc.add(groom.joints, "VEC4", 5123, target=ARRAY_BUFFER)
    attrs["WEIGHTS_0"] = doc.add(groom.weights, "VEC4", target=ARRAY_BUFFER)
    ids = doc.add(groom.mesh.triangles, "SCALAR", 5123, target=ELEMENT_ARRAY_BUFFER)
    tuck = doc.add(groom.hat_tuck, "VEC3", target=ARRAY_BUFFER, bounds=True)
    primitive = {"attributes": attrs, "indices": ids, "material": 0, "targets": [{"POSITION": tuck}]}
    doc.data["meshes"] = [
        {
            "name": "Body_Hair",
            "primitives": [primitive],
            "weights": [0],
            "extras": {"targetNames": ["hatTuck"], "clearance": groom.clearance},
        }
    ]
    doc.data["scenes"] = [{"nodes": [0, len(doc.data["nodes"])], "extras": {"foundryHair": groom.clearance}}]
    doc.data["nodes"].append({"name": "Body_Hair", "mesh": 0, "skin": 0})
    doc.write(path)


def _bake_native(stage, base):
    """Blender worker. The intermediate geometry carries no paths or pickled data."""
    cap = load_scalp(base)
    atlas_baker.bake_strand_atlas(
        stage / "atlas", [[90] * 3, [174] * 3, [224] * 3], size=2048, samples=8, seed=31603
    )
    for style in STYLES:
        for tier in ("desktop", "mobile"):
            g = build_groom(cap, style, mobile=tier == "mobile", blender=True)
            np.savez(
                stage / f"{style}_{tier}.npz",
                **g.mesh.attributes,
                triangles=g.mesh.triangles,
                hatTuck=g.hat_tuck,
                joints=g.joints,
                weights=g.weights,
                chains=g.chains,
            )


def bake_library(output: Path, *, base: Path = BASE):
    """Regenerate both GLB tiers. Leave catalog promotion to the asset owner."""
    import tempfile
    from shutil import copyfile

    output = Path(output)
    cap = load_scalp(base)
    with tempfile.TemporaryDirectory(prefix="scalp-groom-") as temp:
        stage = Path(temp)
        tools.run_blender_script(__file__, ["--native", stage, Path(base).resolve()], offline=True)
        for tier in ("desktop", "mobile"):
            encode_atlas(stage / "atlas", stage / tier, mobile=tier == "mobile")
            for style in STYLES:
                name = f"{style}_{tier}"
                with np.load(stage / f"{name}.npz") as a:
                    mesh = HairMesh(
                        a["POSITION"],
                        a["NORMAL"],
                        a["TANGENT"],
                        a["TEXCOORD_0"],
                        a["triangles"],
                        a["_PROXY_NORMAL"],
                    )
                    groom = Groom(
                        mesh,
                        a["hatTuck"],
                        a["joints"],
                        a["weights"],
                        tuple(a["chains"]),
                        clearance(cap, style),
                    )
                pack_style(groom, cap, style, stage / tier, stage / f"{name}.glb", mobile=tier == "mobile")
        output.mkdir(exist_ok=True, parents=True)
        for path in stage.glob("hair_*.glb"):
            copyfile(path, output / path.name)


def pack_style(groom, cap, style, directory, path, *, mobile):
    """Preserve the corrected alpha mips and verify Meshopt and morph limits."""
    source = directory / "source.glb"
    write_groom(groom, cap, style, directory, source)
    size = str(512 if mobile else 1024)
    tools.run_gltf_asset_pack(
        "pack", "--input", source, "--output", path, "--max-size", size, "--preset", "game-etc1s-uastc"
    )
    tools.run_gltf_asset_pack(
        "--verify-only",
        path,
        "--require-meshopt",
        "--require-hat-tuck-morph",
        "--max-triangles",
        str(6000 if mobile else 12000),
        "--max-size",
        size,
    )


if __name__ == "__main__":
    if "--native" in sys.argv:
        _bake_native(*map(Path, sys.argv[-2:]))
    else:
        import argparse

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--base", type=Path, default=BASE)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        bake_library(args.output, base=args.base)
