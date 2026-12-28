"""Face regions shared by cleanup, fitting and semantic tagging.

Landmarks are in mesh-local millimetres. Box landmarks identify independent
inserts. UV chart landmarks identify welded lashes and collapsed mouth lining.
Named group selectors also support sculpted parts in a continuous head.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ._face3d import (
    SIDES,
    adjacency,
    coordinates,
    face_weights,
    flood,
    group_weights,
    indices,
    islands,
    nearest,
    normalize_config,
    rings,
)


def classify(obj, settings):
    cfg = normalize_config(settings)
    if "lining" in cfg:
        return LinedFace(obj, cfg)
    return LandmarkFace(obj, cfg)


class FaceMesh:
    def __init__(self, obj, cfg):
        self.obj, self.cfg, self.me = obj, cfg, obj.data
        head = cfg["head"]
        self.mid = head["midline"]
        self.center = np.array([self.mid, 0.0, 0.0])
        self.src = coordinates(self.me.vertices).astype(np.float64) * 1000
        self.p = self.src - self.center
        self.x, self.y, self.z = self.p.T
        self.adj = adjacency(self.me)
        self.islands = list(islands(range(len(self.src)), self.adj))
        self.weights = face_weights(obj, head["bone"])
        self.allowed = (self.z >= head.get("floor", -np.inf)) & (self.weights >= 0.001)
        self.parts = {}
        self.eye_wall = set()
        self.glasses = set()

    @property
    def shell_set(self):
        return set(self.shell)

    def region(self, *names):
        return set().union(
            *(self.parts.get(name + suffix, ()) for name in names for suffix in ("", "Left", "Right"))
        )

    def _glasses(self):
        """Include bridge, both rims and temples, independently of tessellation."""
        self.glasses = self.region("glasses", "glasses_rim", "temple", "bridge")
        head = self.cfg["head"]
        if "lens" not in head:
            return
        x, z, r = head["lens"]
        plane = head["clearance_y"]
        occupied = set().union(*self.parts.values())
        for comp in self.islands:
            if comp & occupied:
                continue
            ii = indices(comp)
            if not self.allowed[ii].any():
                continue
            pts = self.p[ii]
            cx, _, cz = pts.mean(0)
            dx, dy, dz = np.ptp(pts, axis=0)
            if abs(cz - z) > r or abs(pts[:, 1].min() - plane) > 0.5 * r:
                continue
            rim = abs(abs(cx) - x) < 0.45 * r and dy < 0.5 * r and 1.25 * r < dz < 3 * r
            bridge = abs(cx) < 0.45 * r and dy < 0.6 * r and dz < r and dx < 2 * x
            temple = abs(abs(cx) - x - r) < 0.55 * r and dy > 1.8 * r and dz < 1.5 * r
            if rim or bridge or temple:
                self.glasses.update(comp)


class LandmarkFace(FaceMesh):
    def __init__(self, obj, cfg):
        super().__init__(obj, cfg)
        self._match_parts()
        self.shell = self.parts["shell"]
        self._glasses()
        self.eye_wall = self.region("sclera") - self.region("iris", "pupil", "cornea")
        eye = self.cfg["eye"]
        if not self.eye_wall and "pole" in eye and "wall_rings" in eye:
            x, y, z = eye["pole"]
            for sign, _ in SIDES:
                pole = nearest(self.src, self.shell, [self.mid + sign * x, y, z])
                if len(self.adj[pole]) >= 10:
                    self.eye_wall.update(set.union(*rings([pole], self.adj, eye["wall_rings"])))
        if ("upper_lip" in self.parts) != ("lower_lip" in self.parts):
            raise ValueError("Supply both upper_lip and lower_lip for a sculpted mouth")
        if "upper_lip" in self.parts:
            self.lip = self.region("upper_lip", "lower_lip")
            self.cavity = self.region("cavity")
            self.tongue = indices(self.region("tongue"))
            self.skin = self.shell_set - self.cavity - set(self.tongue)
        else:
            self.locate_mouth()

    def _match_parts(self):
        boxes = []
        for comp in self.islands:
            ii = indices(comp)
            if not self.allowed[ii].any():
                continue
            lo, hi = self.src[ii].min(0), self.src[ii].max(0)
            boxes.append(((lo + hi) * 0.5, hi - lo, ii))

        def match(spec, sign, side, name):
            if "group" in spec:
                group_name = spec["group"].format(side=side)
                group = self.obj.vertex_groups.get(group_name)
                members = group_weights(self.obj, group) > 0
                if spec.get("pair") and "{side}" not in spec["group"]:
                    members &= sign * self.x > 0
                if not members.any():
                    raise ValueError(f"Missing or empty part group {group_name} for {name}{side}")
                return np.flatnonzero(members)
            center, span = np.array(spec["center"], float), np.array(spec["span"])
            center[0] = self.mid + sign * center[0]

            def cost(box):
                c, w, _ = box
                return np.linalg.norm((c - center) / (span * 0.23 + 7)) + np.linalg.norm(
                    (w - span) / (span * 0.26 + 5)
                )

            best = min(boxes, key=cost, default=None)
            if best is None or cost(best) > 2.4:
                raise ValueError(f"Cannot locate {name}{side}. Check part bounds.")
            boxes[:] = [box for box in boxes if box is not best]
            return best[2]

        for name, spec in self.cfg["parts"].items():
            for sign, side in SIDES if spec.get("pair") else [(1, "")]:
                self.parts[name + side] = match(spec, sign, side, name)
        if "shell" not in self.parts:
            raise ValueError("Expected [parts.shell] landmark or vertex group")

    def locate_mouth(self):
        """Flood the chart containing the nose, then find the inner lip seam."""
        cfg, me = self.cfg["mouth"], self.obj.data
        loops = np.array([lp.vertex_index for lp in me.loops])
        chart = defaultdict(set)
        uv = me.uv_layers.active.data
        used = defaultdict(set)
        shell = self.shell_set
        for f in me.polygons:
            if f.vertices[0] not in shell:
                continue
            face = [(int(loops[i]), *uv[i].uv[:]) for i in f.loop_indices]
            for a, b in zip(face, face[1:] + face[:1]):
                used[a[0]].add(a)
                chart[a].add(b)
                chart[b].add(a)
        nose = nearest(self.src, self.shell, self.cfg["head"]["nose"])
        face = flood(min(used[nose]), chart, chart)
        self.skin = {i for i, _, _ in face}
        seam = {i for i in self.skin if used[i] - face}
        corner = nearest(self.src, seam, cfg["corner"])
        self.lip = flood(corner, self.adj, seam)
        inside = self.shell_set - self.skin
        mouth = flood(nearest(self.src, inside, cfg["tongue_tip"]), self.adj, inside)
        tip = nearest(self.src, mouth, cfg["tongue_tip"])
        # P2.0 tongue and oral bag share a single throat pole. A cut there
        # isolates the mobile tongue without including the floor of the mouth.
        for i in indices(mouth):
            if np.linalg.norm(self.src[i] - cfg["throat"]) < cfg["throat_radius"]:
                tip_side = flood(tip, self.adj, mouth - {i})
                if 5 < len(tip_side) < len(mouth) - 5 and not any(
                    j in self.lip for v in tip_side for j in self.adj[v]
                ):
                    self.tongue = indices(tip_side)
                    self.cavity = mouth - tip_side
                    return
        raise ValueError("Check the tongue tip and throat landmarks")


def uv_charts(mesh, polys):
    # Flood through equal UV corners of a vertex. The mouth seam intentionally
    # has multiple UVs per geometric point in the scan.
    parents = {}
    used = {}

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i in polys:
        parents[i] = i
        for l in mesh.faces[i]:
            tag = (mesh.vert[l], *mesh.uvq[l])
            j = used.setdefault(tag, i)
            parents[root(i)] = root(j)
    charts = {}
    for i in polys:
        charts.setdefault(root(i), []).append(i)
    return sorted(charts.values(), key=len, reverse=True)


class LinedFace(FaceMesh):
    """Legacy centroid and UV layout with integrated upper lashes."""

    def __init__(self, obj, cfg):
        super().__init__(obj, cfg)
        m = self.me
        settings = cfg["parts"]
        self.vert = np.array([l.vertex_index for l in m.loops])
        self.uv = np.array([l.uv[:] for l in m.uv_layers.active.data])
        self.uvq = np.rint(self.uv * 1e6).astype(int)
        self.faces = [list(f.loop_indices) for f in m.polygons]
        self.components = {}
        self.part = np.full(len(self.p), "rigid", object)
        self.chart = np.full(len(m.polygons), "rigid", object)
        self.indices = {}
        nose = np.argmin(np.linalg.norm(self.p - settings["head"], axis=1))
        roles = ("iris", "brow", "crease", "teeth", "tongue", "back_eye", "back_glint", "glint")
        for comp in self.islands:
            ids = indices(comp)
            c = self.p[ids].mean(0)
            c[0] = abs(c[0])
            if nose in ids:
                name = "head"
            else:
                name = next(
                    (a for a in roles if np.linalg.norm(c - settings[a][:3]) < settings[a][3]), "rigid"
                )
            self.part[ids] = name
            if name != "rigid":
                self.components.setdefault(name, []).append(ids)
        for name in ("head", *roles):
            self.indices[name] = np.flatnonzero(self.part == name)
        self.head = self.indices["head"]
        for i, loops in enumerate(self.faces):
            self.chart[i] = self.part[self.vert[loops[0]]]
        self.skin_faces = []
        self.inner_faces = []
        self.lash_faces = []
        self.neck_faces = []
        bounds = settings["cavity_bounds"]
        for faces in uv_charts(self, np.flatnonzero(self.chart == "head")):
            ll = np.concatenate([self.faces[i] for i in faces])
            u, v = self.uv[ll].mean(0)
            pts = self.p[self.vert[ll]]
            span = np.ptp(pts, axis=0)
            if (bounds[0] < u < bounds[2] and bounds[1] < v < bounds[3]) or (
                len(faces) <= 2 and np.linalg.norm(pts.mean(0) - cfg["mouth"]["center"]) < 10
            ):
                label, group = "cavity", self.inner_faces
            elif (
                span[0] > settings["lash_min_span"]
                and span[2] < settings["lash_max_height"]
                and pts[:, 2].min() > settings["lash_min_height"]
            ):
                label, group = "lash", self.lash_faces
            elif pts[:, 2].max() < cfg["eye"]["center"][1]:
                label, group = "neck", self.neck_faces
            else:
                label, group = "skin", self.skin_faces
            group.extend(faces)
            self.chart[faces] = label
        self.skin = self.vertices(self.skin_faces)
        self.lash = self.vertices(self.lash_faces)
        self.cavity = self.vertices(self.inner_faces)
        self.neck = self.vertices(self.neck_faces)
        self.eye_ring = np.full(len(self.p), 99)
        for sign in (1, -1):
            seed = cfg["eye"]["pole"] * np.array([sign, 1, 1])
            pole = self.head[np.argmin(np.linalg.norm(self.p[self.head] - seed, axis=1))]
            layer = {pole}
            for d in range(12):
                self.eye_ring[list(layer)] = d
                layer = {j for a in layer for j in self.adj[a] if self.eye_ring[j] == 99}
        if len(self.components.get("iris", [])) != 2 or not len(self.skin) or not len(self.lash):
            raise ValueError("Missing iris pair, skin or lash UV chart")
        self.shell = self.head
        self.parts.update(self.indices)
        self.parts["lash"] = self.lash
        self.tongue = self.indices["tongue"]
        self.lip = set(np.intersect1d(self.skin, self.cavity))
        self.eye_wall = set(np.flatnonzero(self.eye_ring <= cfg["eye"]["sclera_rings"]))
        self.allowed &= self.part != "rigid"
        self._glasses()

    def vertices(self, faces):
        if not len(faces):
            return np.empty(0, dtype=int)
        return np.unique(self.vert[np.concatenate([self.faces[i] for i in faces])])
