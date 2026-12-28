# ARKit-52 face kit

Run the tools from the foundry-3d workspace root. The scripts use Blender 5.3.1
and the two contracts under `contracts/`. A packaged installation includes
copies of those contracts. There is no runtime dependency on external asset
repositories.

## Rebuild a face

This example processes an author-supplied character directory configured via
`CHARACTER_SRC_DIR` and writes outputs to a local scratch folder. The same
commands accept any base mesh and `face3d.toml` landmarks.

```sh
set -e
who="${CHARACTER_ID:-example-character}"
kit="$PWD/python/avatar_rig_kit/avatar_rig_kit"
src="${CHARACTER_SRC_DIR:-/path/to/character-sources}"
raw="$src/art/raw/$who/base-raw"
cfg="$src/cast/$who/face3d.toml"
out="$PWD/scratch/face3d_kit/$who"
export TMPDIR="$out/tmp"
export BLENDER_USER_RESOURCES="$out/blender"
mkdir -p "$TMPDIR" "$BLENDER_USER_RESOURCES"

run_face_tool() {
    script="$1"
    shift
    /Applications/Blender.app/Contents/MacOS/Blender \
        --background --factory-startup --python-exit-code 1 \
        --python "$kit/$script" -- "$@"
}

run_face_tool face3d_clean.py --input "$raw/rig-raw.blend" --config "$cfg" \
    --out-blend "$out/rig-body.blend" --in-model "$raw/model-raw.glb" \
    --out-model "$out/model.glb" --diag-dir "$out/diag"
run_face_tool face3d_qa.py --precheck --blend "$out/rig-body.blend" \
    --config "$cfg" --out "$out/precheck-qa"
run_face_tool face_rig3d.py --input "$out/rig-body.blend" --config "$cfg" \
    --out-blend "$out/rig.blend" --out-glb "$out/rig.glb" --split-head
run_face_tool face3d_qa.py --blend "$out/rig.blend" --base "$out/rig-body.blend" \
    --glb "$out/rig.glb" --config "$cfg" --out "$out/rig-qa" --check-split-head
```

Omit both `--split-head` and `--check-split-head` for a single mesh.
The static GLB input and output are an optional pair. Use a single skinned
rest mesh, a UV atlas, one Principled material and equal-sized byte maps.
The cleaner supports separate roughness and metallic images or a packed ORM
image. It replaces only image payloads in the static GLB.
With repair enabled, `--diag-dir` saves the albedo before and after the
repair plus an overlay of edited (red) and protected (green) texels.

The precheck writes `precheck.json` and a six-panel plate. Full QA writes
`checks.json` and three 4x4 expression sheets. Use `--no-render` for numeric
checks only. `--quick` and `--tile 384` control render cost. The full run
looks for sibling `rig-body.blend` and the matching `.glb` if the paths are
omitted. A failed check produces a nonzero exit after writing the report.
The split budget is an additional check on top of the standard 12.

## Face configuration

Use the character's existing landmark tables. The following excerpt gives
the v2 switches for a sculpted face. It is an overlay on a calibrated file.
Lengths in the TOML are millimetres in the unposed mesh frame. Positive X
is character left, negative Y faces forward and positive Z points up.

```toml
version = 2

[rig]
eye_mode = "spherical_eyeball"
lash_mode = "sculpted_rim"
lip_seam = "sealed_recess"
brow_mode = "surface_skin"
shader_mode = "stylized-pbr"

[clean]
defect_inpaint = true
stylized_porcelain_flatten = false
clean_sclera = true
clean_glasses_projection = true
```

| Setting | v1 default | Sculpted option |
| --- | --- | --- |
| `eye_mode` | `disc_slide` translates a curved iris and its highlights | `spherical_eyeball` rotates the globe, cornea, iris and highlights around one pivot |
| `lash_mode` | `ribbon` seats detached lashes over blink and squint poses | `sculpted_rim` follows the lid with the authored relief |
| `lip_seam` | `parted_roll` fits the lip profile | `sealed_recess` brings the contact points together behind the roll |
| `brow_mode` | `floating_ribbon` moves the strip and softens nearby skin | `surface_skin` moves the brow ridge directly |
| `shader_mode` | `cel` applies contour normals | `stylized-pbr` keeps authored shading normals |

Unversioned legacy landmarks select the original shell or UV-lining solver
by layout. The welded-mouth solver reuses the original vertex slots and
skin weights. The normal and roughness finish is independent of the rig's
shader setting. v1 retains the authored palette and finish. In v2, defect
repair defaults on and porcelain defaults off. Explicit
`stylized_porcelain_flatten` takes priority over legacy `flatten_normal`.
Per-part tints apply during repair. A flatten-only run leaves the albedo
unchanged. For PBR, supply the same
config to QA so it checks tangent normals and roughness range without
requiring a uniform matte face.

### Part selection

The box layout uses `[parts]` entries with `center`, `span` and optional
`pair = true`. A named vertex group can replace the box. For instance, a
sculptor can add the following entries to the existing parts table.

```toml
[parts]
eyeball = { group = "Globe{side}", pair = true }
cornea = { group = "Cornea{side}", pair = true }
nostril = { group = "NostrilInterior" }
glasses = { group = "Frames" }
```

The side placeholder expands to `Left` and `Right`. A paired group without
a placeholder is divided at the configured midline. `head` and
`mixamorig:Head` resolve interchangeably. Eye and jaw child bones can also
carry inserts. `[eye].pivot_mm` gives the positive-side rotation center
relative to the midline. Otherwise the globe bounds determine the center.
`gaze_degrees` defaults to `[18, 22, 16, 18]` for in, out, up and down.
A sculpted socket without a fan can use paired `upper_lid` and `lower_lid`
groups and `[eye].radius_mm`. Use distinct `upper_lip` and `lower_lip` groups
for an existing sculpted contact line. Keep the mouth, brow and cheek
motion tables calibrated to that mesh.

## Ink and head split

The build writes semantic vertex groups and a float point attribute named
`_INK`. `write_ink_attribute(arm, mesh)` and `apply_ink_group(arm, mesh)`
share the same mask. Existing `ink_limit`, part labels, materials and
shape-key masks can reduce ink. Only callers explicitly passing
`legacy_fallback=True` on untagged meshes get the small-island rule.
The rig creates all ten semantic groups. A group stays empty when the
source lacks that feature or a matching region, for example nostrils on a
painted nose.

`split_head_and_body_mesh(mesh)` replaces the source object with Head and
returns `(head, body)`. It uses mean head weights per polygon or a
mesh-local `neck_z` cut in metres. Every polygon touching a moving vertex
belongs to Head. Rigid hair and clothing can follow the skeleton on Body.
The shared seam keeps exact float normals, positions and weights, with
zero morph displacement. Keep the private source vertex attribute in the
Blender file for split QA.

The exporter checks the post-UV, post-normal vertex count. Sparse accessors
reduce the GLB size. The runtime budget uses 16 bytes per vertex per target
for RGBA32F position layers. The limits are 7,000 vertices and 7.5 MiB.
A mesh over budget fails before publishing the output pair. Adjust the
cut with `--neck-z` or reduce topology and hard normal splits.

Run `uv run pytest python/avatar_rig_kit/tests/test_face3d_kit.py` for the
face suite. Asset-dependent cases read optional local fixtures configured via
`FOUNDRY_FACE3D_FIXTURES_DIR` read-only and skip if the source files or the
local Blender installation are unavailable.
