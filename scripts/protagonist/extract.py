"""Read the original quad bind in Blender 5.3, in canonical glTF axes."""

import sys
from pathlib import Path

import bpy
import numpy as np


def yup(v):
    return (v[0], v[2], -v[1])


def extract(path):
    path.mkdir(exist_ok=True, parents=True)
    rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    joints = [
        b
        for b in rig.data.bones
        if not b.name.startswith(("leftBangs_", "leftFringe_", "rightBangs_", "rightFringe_", "forelock_"))
    ]
    if len(joints) != 64:
        raise ValueError("Unexpected source joint set")
    np.savez(
        path / "rig.npz",
        names=[b.name for b in joints],
        parents=[b.parent.name if b.parent else "" for b in joints],
        positions=[yup(b.head_local) for b in joints],
    )
    for name in ("Head", "Body"):
        ob = bpy.data.objects[name]
        m = ob.data
        arrays = {}
        for g in ob.vertex_groups:
            weights = np.zeros(len(m.vertices))
            for v in m.vertices:
                for item in v.groups:
                    if item.group == g.index:
                        weights[v.index] = item.weight
            if weights.any():
                arrays["g_" + g.name] = weights
        if m.shape_keys:
            for k in m.shape_keys.key_blocks:
                if k.name != "Basis":
                    arrays["k_" + k.name] = [yup(p.co) for p in k.data]
        for n in ("_INK", "_REGION_ID"):
            if n in m.attributes:
                arrays[n] = [p.value for p in m.attributes[n].data]
        np.savez(
            path / (name + ".npz"),
            v=[yup(p.co) for p in m.vertices],
            sizes=[len(f.vertices) for f in m.polygons],
            loops=[loop.vertex_index for loop in m.loops],
            triangles=[tuple(t.loops) for t in m.loop_triangles],
            uv=[(v.uv.x, 1 - v.uv.y) for v in m.uv_layers.active.data],
            normals=[yup(v.vector) for v in m.corner_normals],
            **arrays,
        )
        for role in ("Albedo", "Normal", "ORM", "Tint"):
            im = bpy.data.images[name + " " + role]
            (path / f"{name}_{role}.png").write_bytes(im.packed_file.data)


if __name__ == "__main__":
    extract(Path(sys.argv[-1]))
