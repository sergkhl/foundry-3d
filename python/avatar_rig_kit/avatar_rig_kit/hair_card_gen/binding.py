"""Reference bind for one shared groom on either modular head.

Positions, sockets, spring pivots, motion deltas, and normals transform
differently under the head fit. Keep that distinction at the bind boundary.
All returned coordinates are in glTF metres, with Y up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._gltf import hierarchy
from .._tooling import read_primitive, require
from ..pis_weights import Skeleton
from ._geometry import unit


@dataclass(frozen=True, slots=True)
class BoundHair:
    skeleton: Skeleton
    attributes: dict
    faces: np.ndarray
    morphs: dict
    scale: np.ndarray
    origin: np.ndarray
    bitangent: np.ndarray
    spring_tips: np.ndarray
    capsules: tuple

    def socket(self, points, offset=0):
        """Apply an equipment adjustment before the shared head fit."""
        return self.origin + (np.asarray(points) + offset) * self.scale


def bind_hair(document, body: Skeleton, base: str) -> BoundHair:
    """Resolve the head by name, append only weighted spring joints, and bind.

    The source has a single translated head root, no axis conversion, and
    preserves the same chain ordering at both LODs. Do not mutate the
    document or append spring end handles to the skin palette.
    """
    (mesh,) = document.data["meshes"]
    clearance = mesh["extras"]["clearance"]
    fit = clearance["headFits"][base]
    scale = np.asarray(fit["scale"], float)
    require(scale.shape == (3,) and np.all(scale > 0), "Invalid head scale")
    target = body.names.index("head")
    pivot = body.rest[target, :3, 3]
    origin = pivot + fit["offsetM"]
    source = Skeleton.from_gltf(document)
    require(source.names[0] == "head" and 1 < len(source.names) <= 30, "Incorrect hair root")
    require(
        np.allclose(source.rest[0, :3, 3], clearance["sourceHeadM"], rtol=0, atol=1e-7), "Stale head origin"
    )
    require(
        np.allclose(body.rest[target, :3, :3], np.eye(3)) and np.allclose(source.rest[:, :3, :3], np.eye(3)),
        "Unexpected hair bind axes",
    )

    def position(p):
        return origin + (p - clearance["sourceHeadM"]) * scale

    count = len(body.names)
    remap = np.r_[target, np.arange(count, count + len(source.names) - 1)]
    require((source.parents[1:] >= 0).all(), "Detached hair joint")
    rest = source.rest[1:].copy()
    rest[:, :3, 3] = position(rest[:, :3, 3])
    skeleton = Skeleton(
        body.names + source.names[1:],
        np.r_[body.parents, remap[source.parents[1:]]],
        np.concatenate((body.rest, rest)),
    )
    attrs, faces, morphs = read_primitive(document, "Body_Hair")
    attrs = dict(attrs)
    attrs["JOINTS_0"] = remap[attrs["JOINTS_0"]].astype(np.uint16)
    attrs["POSITION"] = position(attrs["POSITION"])
    tangent = attrs["TANGENT"]
    # Preserve the strand direction for the flow map. Under anisotropic
    # scale, the transformed U and V directions need not stay orthogonal.
    bitangent = np.cross(attrs["NORMAL"], tangent[:, :3]) * tangent[:, 3:]
    for name in ("NORMAL", "_PROXY_NORMAL"):
        attrs[name] = unit(attrs[name] / scale)
    attrs["TANGENT"] = np.column_stack((unit(tangent[:, :3] * scale), tangent[:, 3]))
    morphs = {name: value * scale for name, value in morphs.items()}

    spring = document.data["extensions"]["VRMC_springBone"]
    _, worlds = hierarchy(document.data["nodes"])
    tips = [s["joints"][-1]["node"] for s in spring["springs"]]
    # Capsule radii are scalar in VRM. The smallest stretch keeps the
    # registered interior colliders within the nonuniformly scaled skull.
    capsules = []
    for item in spring["colliders"]:
        require(item["node"] == document.data["skins"][0]["joints"][0], "Expected head collider")
        shape = item["shape"]["capsule"]
        ends = origin + np.array([shape["offset"], shape["tail"]]) * scale
        capsules.append((ends[0], ends[1], shape["radius"] * scale.min()))
    return BoundHair(
        skeleton,
        attrs,
        faces,
        morphs,
        scale,
        origin,
        unit(bitangent * scale),
        position(worlds[tips, :3, 3]),
        tuple(capsules),
    )
