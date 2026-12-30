"""Joint-aware, endpoint-only quadric simplification for the mobile primitive.

Keep the exact sculpt, weights and UV samples of every survivor. Never
bridge a chart, a region cut, the cervical seam or a sole contact. Evaluate
collapses in multiple deformed poses to retain the folds around the axilla.
"""

import numpy as np
from anatomy import axes, skeleton
from avatar_motion_rig.clip_npz import load_clip_npz
from avatar_rig_kit.armpit_qa import (
    build_standard_pose_transforms,
    load_npz_clip_transforms,
    skin_vertices,
)
from geometry import prune, split_corners, triangle_quality
from landmarks import pinned
from motion import resample, soles


def constraints(body, rig, clips):
    locked = body["g_NeckSeam"].astype(bool)
    v, w = body["v"], body["w"]
    sk = skeleton(rig)
    poses = list(build_standard_pose_transforms(sk).values())
    for path in sorted(clips.glob("*.npz")):
        detailed = resample(load_clip_npz(path), 8)
        soles(detailed, rig, v, w, locked)
        if path.stem in ("run", "land"):
            motions = list(load_npz_clip_transforms(path, sk, max_frames=12))
            poses.append(motions[len(motions) // 3][1])
    return locked, [v, *(skin_vertices(v, w, m) for m in poses)]


def face_vectors(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def plane_quadrics(v, f):
    cross = face_vectors(v, f)
    size = np.linalg.norm(cross, axis=1)
    n = cross / np.maximum(1e-12, size)[:, None]
    planes = np.c_[n, -np.sum(n * v[f[:, 0]], axis=1)]
    # A small triangle still contributes to the silhouette of a finger.
    outer = planes[:, :, None] * planes[:, None, :] * np.sqrt(size)[:, None, None]
    q = np.zeros((len(v), 4, 4))
    for col in f.T:
        np.add.at(q, col, outer)
    return q


def signed_area(uv):
    a, b = (uv[:, 1:] - uv[:, :1]).transpose(1, 0, 2)
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def valid_collapses(old, new, u, w, positions):
    """No triangle flips or long thin facets in bind or reach."""
    a = signed_area(u)
    b = signed_area(w)
    good = (a * b > 0) & (abs(b) > 0.04 * abs(a))
    for v in positions:
        p = face_vectors(v, old)
        q = face_vectors(v, new)
        limit = np.sqrt((p * p).sum(1) * (q * q).sum(1))
        good &= (p * q).sum(1) > 0.52 * limit
        good &= triangle_quality(v, new) > 0.062
    return good


def simplify(mesh, locked, positions, target, emphasis):
    vi, uv, zone, c = split_corners(mesh)
    n, m = len(positions[0]), len(vi)
    h = [np.c_[p, np.ones(n)] for p in positions]
    q = [plane_quadrics(p, vi[c]) for p in positions]
    rejected = np.array([], dtype=np.int64)
    ix, ci = np.arange(n), np.arange(m)
    for _ in range(220):
        remaining = (len(c) - target + 1) // 2
        if remaining <= 0:
            break
        a = c.ravel()
        b = c[:, (1, 2, 0)].ravel()
        start, end = vi[a], vi[b]
        # Link opposite half-edges. Protect junctions where three or more
        # independent cuts coincide, including the webs between fingers.
        key = start * n + end
        order = np.argsort(key)
        other = order[np.minimum(np.searchsorted(key[order], end * n + start), len(key) - 1)]
        both = (start[other] == end) & (end[other] == start)
        active = np.bincount(a, minlength=m) > 0
        degree = np.bincount(vi[active], minlength=n)
        across = a != b[other]
        weld = ((degree[start] == 1) & ~across & (b == a[other])) | ((degree[start] == 2) & across)
        edges = np.flatnonzero(both & weld & ~locked[start] & ~np.isin(key, rejected))
        if not len(edges):
            raise ValueError(f"Ran out of safe edges at {len(c)} triangles")
        x, y = start[edges], end[edges]
        # The destination is fixed. Its own quadric contributes a common
        # cost. Measure the moved fan's fit to each of its old tangent planes.
        dist = ((positions[0][x] - positions[0][y]) ** 2).sum(1)
        score = 0.0
        for j, planes in enumerate(q):
            p = h[j][y]
            penalty = np.einsum("ij,ijk,ik->i", p, planes[x], p)
            score = score + np.maximum(0, penalty) * (3 if j == 0 else 1)
        score = (score + 0.0012 * dist) * emphasis[x]
        score *= 1 + 0.35 * across[edges]
        score *= 1 + 1e-9 * x / n  # repeatable choice on flat soles
        # Collapse a nonadjacent set of vertices. Only one corner of
        # any surviving triangle may change in a single iteration.
        minima = np.full(n, np.inf)
        np.minimum.at(minima, x, score)
        choice = np.zeros(n, dtype=int)
        first = minima[x] == score
        choice[x[first]] = edges[first]
        near = np.full(n, np.inf)
        np.minimum.at(near, start, minima[end])
        selected = np.flatnonzero((minima < near) & np.isfinite(minima))
        if not len(selected):
            selected = np.array([x[np.argmin(score)]])
        take = selected[np.argsort(minima[selected])[:remaining]]
        picked = choice[take]
        remove, dest = start[picked], end[picked]
        # Link condition. The intersection of two edge stars must consist
        # precisely of the third vertices of their incident triangles.
        neighbors = np.bincount(start, minlength=n)
        adj = np.full((n, neighbors.max()), -1, dtype=int)
        offs = np.arange(len(start)) - (np.cumsum(neighbors) - neighbors)[start[order]]
        adj[start[order], offs] = end[order]
        shared = ((adj[remove, :, None] == adj[dest, None, :]) & (adj[remove, :, None] >= 0)).sum(axis=(1, 2))
        move = ix.copy()
        move[remove] = dest
        change = ci.copy()
        change[a[picked]] = b[picked]
        change[b[other[picked]]] = a[other[picked]]
        changed = (change[c] != c).any(1)
        old, nxt = c[changed], change[c[changed]]
        survived = (vi[nxt] != vi[nxt[:, (1, 2, 0)]]).all(1)
        old, nxt = old[survived], nxt[survived]
        valid = valid_collapses(vi[old], vi[nxt], uv[old], uv[nxt], positions)
        bad = np.zeros(n, bool)
        bad[vi[old[~valid]]] = True
        bad[remove[shared != 2]] = True
        # Two independent stars can share a pair of neighbors. Reject
        # both edits if they would introduce a duplicate directed edge.
        f = move[vi[c]]
        collapsed = (f == f[:, (1, 2, 0)]).any(1)
        act = np.flatnonzero(~collapsed)
        after = (f[act] * n + f[act][:, (1, 2, 0)]).ravel()
        sort = np.argsort(after)
        dupe = np.flatnonzero(np.diff(after[sort]) == 0)
        if len(dupe):
            bad[vi[c[act[sort[np.r_[dupe, dupe + 1]] // 3]]]] = True
        fails = bad[remove]
        rejected = np.r_[rejected, key[picked[fails]]]
        picked = picked[~fails]
        remove, dest = start[picked], end[picked]
        change = ci.copy()
        change[a[picked]] = b[picked]
        change[b[other[picked]]] = a[other[picked]]
        c = change[c]
        valid = (vi[c] != vi[c[:, (1, 2, 0)]]).all(1)
        if (~valid).sum() != 2 * len(remove):
            raise ValueError("Invalid link or UV split")
        c = c[valid]
        for planes in q:
            np.add.at(planes, dest, planes[remove])
    if len(c) > target:
        raise ValueError(f"Over triangle budget: {len(c)} > {target}")
    if not (zone[c] == zone[c[:, :1]]).all():
        raise ValueError("Region boundary crossed")
    result = dict(mesh)
    result.pop("normals", None)
    result.update(
        loops=vi[c].ravel(),
        sizes=np.full(len(c), 3),
        uv=uv[c].reshape(-1, 2),
        triangles=np.arange(c.size).reshape(-1, 3),
        _REGION_ID=zone[c[:, 0]],
    )
    prune(result, np.unique(result["loops"]))
    return result


def body_lod(body, head, rig, clips, limit=15000):
    locked, positions = constraints(body, rig, clips)
    locked |= pinned(body, "Body")
    priority = np.ones(len(body["v"]))
    from anatomy import SIDES

    for _, _, arm, leg in SIDES:
        # The sleeve/axilla loop carries the change from the thorax to
        # the clavicle. Preserve it through the deforming shoulder fan.
        faces = axes(body)
        root = ((faces >= arm) & (faces < arm + 32)).any(1) & (faces < 2526).any(1)
        locked[faces[root]] = True
        sleeve = np.zeros(len(locked), bool)
        sleeve[faces[root]] = True
        locked[faces[sleeve[faces].any(1)]] = True
        priority[arm : arm + 9 * 32] = 3.2
        priority[arm + 39 * 32 : arm + 1676] = 2.8
    return simplify(body, locked, positions, limit - len(axes(head)), priority)


def head_lod(head, cap, limit=7456):
    """Leave the tear line, lip seal and entire fitted scalp untouched."""
    v = head["v"]
    locked = head["g_NeckSeam"].astype(bool) | pinned(head, "Head")
    f = axes(head)
    locked[cap.source_vertex_indices] = True
    locked[f[locked[f].any(1)]] = True
    for key in ("Orbit", "Iris", "Lash", "UpperLid", "LowerLid", "Crease", "Brow"):
        for side in ("Left", "Right"):
            locked |= head["g_" + key + side].astype(bool)
    locked |= head["g_Vermilion"].astype(bool)
    locked |= head["g_NostrilInterior"].astype(bool)
    cavity = np.flatnonzero(head["g_MouthCavity"])
    locked[cavity[:132]] = True
    if "g_ScalpAnchor" in head:
        # Preserve the incisal edge and first two enamel rings. Collapsing
        # their narrow scallops turns the visible arch into a straight bar.
        for arch in ("MaxillaryArch", "MandibularArch"):
            teeth = np.flatnonzero(head["g_" + arch])
            locked[teeth[: 3 * 23]] = True
    priority = np.ones(len(v))
    priority[head["g_SkinShell"] > 0] = 1.7
    priority[head["g__face_teeth"] > 0] = 0.25
    priority[head["g_MouthCavity"] > 0] = 0.27
    priority[head["g_Tongue"] > 0] = 0.25
    for side in ("Left", "Right"):
        priority[head["g_Pinnea" + side] > 0] = 1.2
    poses = [
        v,
        head["k_jawOpen"],
        head["k_eyeBlinkLeft"] + head["k_eyeBlinkRight"] - v,
        head["k_mouthPucker"],
        head["k_mouthSmileLeft"] + head["k_mouthSmileRight"] - v,
    ]
    return simplify(head, locked, poses, limit, priority)
