# Avatar Rig Kit

## Bind and check a wearable

Pass `(N, 3)` positions in the same coordinate system and metres, and
`(M, 3)` zero-based integer triangles. Use the final garment POSITION order,
including UV and normal splits. Keep the full body and its triangle order
available for every projection. In a source checkout, set
`PYTHONPATH=python/avatar_rig_kit` from the workspace root.

```python
from avatar_rig_kit import (
    CageProjector, bake_cage, check_wearable_fit, compute_delete_group,
    read_cage_bin, reproject_garment, write_cage_bin,
)

cage = bake_cage(garment, body, body_tris)
write_cage_bin("jacket.cage.bin", cage)
cage = read_cage_bin("jacket.cage.bin")
projected = reproject_garment(cage, sculpt, body_tris)

fit = CageProjector(cage, body, body_tris, garment)
fitted = fit.project(sculpt)
report = check_wearable_fit(
    garment, garment_tris, body, body_tris, cage=cage,
    poses={"elbow": (posed_garment, posed_body)},
)
if not report["ok"]:
    raise ValueError(report["intersections"])
group = compute_delete_group(garment, garment_tris, body, body_tris)
```

Each headerless P0-C record is 20 bytes, little-endian `<Iffff`. The fields
are the original body triangle ID, three barycentric weights and a signed
face-normal offset. `reproject_garment` returns float32 positions directly
from those records. A closest edge or vertex may leave a tangential offset.
`CageProjector` caches it from the bind garment for repeated local sculpts.
For a known diagonal scale, use `fit.project(body * scale, scale=scale)`.
Project in bind space before applying skinning.

Keep each fitted sculpt correction with the cage used to author it. At a
shared edge, two equally close faces may have different normals. Blender
5.3.1 reproduces the P0-C bindings. Standalone NumPy can select a different
incident face when rebaking. Both environments read the same saved records.
Use `bake_cage(..., backend="blender")` to require the native path, or
`backend="numpy"` for a portable bake.

`check_wearable_fit` tests rest and each named pose at bind and all eight
combinations of 0.90 and 1.10 XYZ scale. With a cage, the garment follows
the scale. Omit it to stress a fixed garment. Each pose may instead be a
function that takes the current garment and body and returns both posed
arrays in that order. `check_bvh_intersections` returns the count for a
single mesh pair, or the maximum across poses and optional
`check_corners=True`. The default backend uses Blender's BVHTree when
available. Pass `backend="numpy"` to force the standalone triangle test.
These checks detect surface crossings. They cannot establish containment
or certify poses outside the supplied samples.

At commit, remove `group["triangle_indices"]` from the render copy, then
compact `group["vertex_indices"]` and remap surviving indices. A face qualifies
only when its entire outward projection hits the garment within `margin_m`
(8 mm by default). Body winding must point outwards. Keep vertices shared
with surviving faces. Check visibility at openings over the intended motion
range before committing a static group, especially for loose garments.

Use `encode_linear_uastc_tint_mask(rgba, path)` with local `toktx` on PATH.
Supply four independent linear weights as bytes or floats in [0, 1].
`verify_linear_uastc_tint_mask(path)` checks the KTX2 header, linear BT.709
LDR UASTC RGBA descriptor, Zstd frames and complete mip index. A mask with
constant A=1 retains an explicit fourth channel even if the encoder omits
the channel declaration. The tests use KTX-Software for native readback.

## Normalize or audit a rig

```sh
tool=python/avatar_rig_kit/avatar_rig_kit/normalize_humanoid_rig.py
uv run python "$tool" source.glb normalized.glb
uv run python "$tool" normalized.glb
```

The first command normalizes a local GLB or glTF. The second only audits
and exits with status 1 on failure. `--rig-type` accepts `auto`,
`game_engine`, `default`, `mixamo` and `vrm`. The Python entry points are
`normalize_glb(source, destination)` and `verify_vrm_core_glb(path)`.
Validate the returned `rig` object against
`contracts/humanoid-rig-v1.schema.json`.
The mobile body budget sums every skinned primitive outside `Head`, including
`Body`, `Body_Wearables` and `Body_Hair`.

Supply an uncompressed static T-pose in glTF metres. The normalizer aligns
the facing direction, centers the character, grounds the feet, and adjusts
inverse binds to preserve the evaluated surface. It rejects joint animation
and incompatible arm poses. Pose the source armature into T-pose before
normalization. Animation retargeting is a separate operation.

Optional `spring_chains` refer to existing extra joint names. Pass
`colliders` with named attachment nodes and VRMC sphere or capsule shapes.
The joint cap includes those extra joints. Rigid sockets are outside the
skin palette. See the spring fixture in `tests/test_normalize_and_p0d.py`.

