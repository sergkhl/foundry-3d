"""Frozen bind landmarks anchored to the topology, not the bounding box."""

from dataclasses import asdict

import numpy as np
from anatomy import axes, trunk
from avatar_rig_kit.normalize_humanoid_rig import SOCKET_PARENTS
from avatar_rig_kit.scalp_cap_baker import extract_scalp_cap, verify_scalp_cap, write_scalp_cap_glb
from avatar_rig_kit.trait_basis import ALL_SOCKETS
from geometry import REGIONS


def anchor_ids():
    # Use the central vertex on existing meridian loops. The cap contains
    # 32 rather than 64 sectors past the brow, hence the index of its pole.
    rows = {row: dict(zip(cols, ids, strict=True)) for row, ids, cols in trunk()}
    return {
        "Socket_HeadTop": ("Head", (2479,)),
        "Socket_Forehead": ("Head", (2095,)),
        "Socket_EyeBridge": ("Head", (1701,)),
        "Socket_Chest": ("Body", (rows[28][32],)),
        "Socket_Back": ("Body", (rows[28][0],)),
        "Socket_Waist": ("Body", (rows[11][0], rows[11][32])),
    }


def pinned(mesh, name):
    return np.isin(mesh["source"], [i for m, ids in anchor_ids().values() if m == name for i in ids])


def anchors(body, head):
    refs = {}
    for socket, (mesh, ids) in anchor_ids().items():
        b = body if mesh == "Body" else head
        selected = np.flatnonzero(np.isin(b["source"], ids))
        if len(selected) != len(ids):
            raise ValueError(f"Missing bind anchor {socket}")
        refs[socket] = b["v"][selected].mean(0)
    return refs


def socket_points(rig, body, head):
    joints = dict(zip(rig["names"], rig["positions"], strict=True))
    points = anchors(body, head)
    points["Socket_Head"] = joints["head"]
    if not np.isclose(points["Socket_HeadTop"][1], head["v"][:, 1].max(), atol=1e-6):
        raise ValueError("Crown topology changed")
    # These two additional rigid nodes are required by humanoid-rig-v1.
    # Neither belongs to the seven customizable landmarks.
    for side, sign in (("left", 1), ("right", -1)):
        palm = joints[side + "Hand"]
        knuckle = joints[side + "MiddleProximal"]
        points["Socket_" + side.title() + "Hand"] = palm + 0.68 * (knuckle - palm)
    return {
        key: {
            "parent": bone,
            "worldPos": points[key].tolist(),
            "localPos": (points[key] - joints[bone]).tolist(),
            "forward": [0, 0, 1],
            "up": [0, 1, 0],
            "worldPosition": points[key].tolist(),
        }
        for key, bone in SOCKET_PARENTS.items()
    }


def fit_cap(head, folder, path):
    v = head["v"].astype(np.float32)
    z = np.ptp(v[:, 2])
    center = (
        v[np.argmax(v[:, 1]), 0],
        v[:, 1].max() - (0.49 if folder.name == "human" else 0.43) * z,
        v[:, 2].min() + 0.45 * z,
    )
    cap = extract_scalp_cap(v, axes(head), head_center=center)
    check_cap(cap, head)
    np.savez(folder / "Cap.npz", **asdict(cap))
    write_scalp_cap_glb(path, cap)
    return cap


def check_cap(cap, head):
    check = verify_scalp_cap(
        cap.vertices,
        cap.triangles,
        head["v"],
        axes(head),
        uv=cap.uv,
        hair_growth=cap.hair_growth,
        radial_offset_m=cap.radial_offset_m,
    )
    if not check["ok"]:
        raise ValueError(check["failures"])
    return check


def document(figure, rig, body, head, cap, counts):
    joints = dict(zip(rig["names"], rig["positions"], strict=True))
    v = head["v"]
    top = v[:, 1].max()
    mid = joints["head"][0]
    mouth = (head["g_UpperContact"] + head["g_LowerContact"]) > 0
    center = v[mouth & (abs(v[:, 0] - mid) < 0.0001)].mean(0)
    nose = v[v[:, 2].argmax()]
    chin = v[(v[:, 2] > nose[2] * 0.62) & (abs(v[:, 0] - mid) < 0.001)]
    chin = chin[chin[:, 1].argmin()]
    front = v[(v[:, 2] > nose[2] * 0.7) & (abs(v[:, 0] - mid) < 0.001)]
    sockets = socket_points(rig, body, head)
    scalp = cap.vertices
    sagittal = scalp[abs(scalp[:, 0] - mid) < 0.003]
    c = np.array([mid, (top + chin[1]) * 0.5, 0.5 * (nose[2] + v[:, 2].min())])
    boundary = (head["g_SkinShell"] > 0) & (head["g_PinneaLeft"] + head["g_PinneaRight"] == 0)
    radii = np.max(abs(v[boundary & (v[:, 1] >= chin[1])] - c), axis=0)
    eye_y = joints["leftEye"][1]
    face = {
        "center": c.tolist(),
        "radii": radii.tolist(),
        "chin": chin.tolist(),
        "noseTip": nose.tolist(),
        "noseBridge": sockets["Socket_EyeBridge"]["worldPos"],
        "mouthCenter": center.tolist(),
        "browCenter": front[np.argmin(abs(front[:, 1] - eye_y - 0.14 * (top - eye_y)))].tolist(),
    }
    for side in ("left", "right"):
        face[side + "Ear"] = v[head["g_Pinnea" + side.title()] > 0].mean(0).tolist()
    return {
        "schemaVersion": "1.0.0",
        "assetId": "protagonist-" + figure.kind,
        "coordinateSystem": "gltf_yup_plusz_forward",
        "headVertexCount": counts["desktop"]["Head"],
        "bodyVertexCount": counts["desktop"]["Body"],
        "scalpVertexCount": len(scalp),
        "sockets": {k: sockets[k] for k in (sockets if figure.legacy else ALL_SOCKETS)},
        "joints": {k: joints[k].tolist() for k in ("head", "leftEye", "rightEye", "jaw")},
        "face": face,
        "scalpCap": {
            "boundsMin": scalp.min(0).tolist(),
            "boundsMax": scalp.max(0).tolist(),
            "crown": scalp[np.argmax(scalp[:, 1])].tolist(),
            "foreheadHairline": sagittal[np.argmax(sagittal[:, 2])].tolist(),
            "nape": sagittal[np.argmin(sagittal[:, 1])].tolist(),
            "uvBounds": [cap.uv.min(0).tolist(), cap.uv.max(0).tolist()],
        },
        "vertexCountsByTier": counts,
        "regionNames": REGIONS,
    }


def preserve_groom_grid(folder, doc, reference):
    """Retain the registered 57 x 57 coordinate system of the released hairstyles.

    The freshly baked cap still constrains LOD selection. Legacy references
    use these exact guide UVs, normals and the surveyed brow.
    Both surfaces must pass clearance on each refreshed tier.
    """
    import json
    import shutil

    from avatar_rig_kit._tooling import read_glb, read_primitive

    previous = json.loads((reference / "landmarks.json").read_text())
    path = reference / "protagonist_scalp_cap.glb"
    a, f, _ = read_primitive(read_glb(path), "Scalp_Cap")
    uv = a["TEXCOORD_0"]
    grid = np.rint(uv * 56).astype(int)
    if (len(uv) != previous["scalpVertexCount"] or f.shape != (6272, 3)
            or not np.array_equal(np.sort(grid @ [1, 57]), np.arange(57**2))
            or not np.allclose(grid / 56, uv, atol=1e-5)):
        raise ValueError("Invalid legacy Scalp_Cap UV registration")
    np.testing.assert_allclose(a["POSITION"][(grid @ [1, 57]).argsort()[28]],
                               previous["scalpCap"]["foreheadHairline"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(doc["joints"]["head"], previous["joints"]["head"], atol=1.0e-7)
    np.savez(
        folder / "GroomGrid.npz", vertices=a["POSITION"], triangles=f, normals=a["NORMAL"], uv=a["TEXCOORD_0"]
    )
    shutil.copyfile(path, folder / "Scalp.glb")
    doc["scalpCap"] = previous["scalpCap"]
    doc["scalpVertexCount"] = len(a["POSITION"])
    doc["face"]["browCenter"] = previous["face"]["browCenter"]
