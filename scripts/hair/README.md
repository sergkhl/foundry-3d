# Protagonist hair and skin detail

Run the commands from the repository root with the Wave 1 base meshes,
scalp caps and head gear in the local asset library. The build uses
Blender 5.3 offline, KTX-Software, the Python workspace and the repository's
Meshopt packer. Set `WORK` and `QA` to writable directories outside the
asset library.

## Rebuild and verify

```sh
uv run python scripts/protagonist/realism.py --work "$WORK/face" --install \
    --resident "$WORK/head_cosmetic_decal_resident.ktx2"
uv run python scripts/hair/build.py --work "$WORK" --install --sweep
uv run python scripts/hair/build.py --work "$WORK" --check
pnpm contracts:check
uv run ruff check python scripts
uv run pytest python/avatar_rig_kit -q
```

Omit `--install` for a staged build. The hair verifier also checks the face
maps already in the library. `--check` reads the installed GLBs, decodes the
Meshopt streams, samples the packed alpha masks and measures clearance on both
heads and body meshes. It also verifies the whole installed catalog by size
and SHA-256, including optional records. `--sweep` adds five intermediate
collision tests for each independent morph. Measurements go to
`$WORK/wave2_metrics.json`.

The Hair Curves objects and their fitted scalp are in
`$WORK/guides/guides.blend`. Unhide one style at a time. Both tiers use
the same evaluated guides. For geometry-only work, seed a fresh working
directory with the installed atlas. This leaves all face maps and Cycles
strand textures unchanged.

```sh
mkdir -p "$WORK/hair"
cp assets-library/wearables/protagonist-hair/hair_*.ktx2 "$WORK/hair/"
uv run python scripts/hair/build.py --work "$WORK" --stages guides pack verify --sweep
```

Add `--install` to promote the verified results. Run the installed
`--check` again before rendering.

Once the checks pass, render the inspection sheets from the installed files.
Use `CPU` on machines without Metal.

```sh
for group in hair gear face
do
    uv run python scripts/hair/sheets.py --out "$QA" --groups "$group" \
        --device METAL --samples 48 --scale 1.25
done
```

The mobile column swaps only the hair LOD to keep the head and lighting
comparable. The expression column uses the textured crop so the temple
remains visible. The other face panels use the bound knot.

## Hairline and perimeter checks

The `protected_boundary` attribute on each native curve is inherited by
its children. Mobile selection keeps all protected children before reducing
interior fill. If their minimum row counts exceed the triangle budget, the
build fails. Each packed mesh lists their first vertices by region in
`mesh.extras.layout.protectedStarts`. The verifier compares both tiers
and checks the decoded geometry against the actual albedo alpha and
`COLOR_0.a` at the 0.25 cutoff.

- At 1 mm spacing, protected cards alone must cover 5,370 samples above and
  behind the ears and 2,730 at the nape. Left and right use separate depth
  buffers. Each sample must be in front of both fitted heads at both LODs.
- Swept, feathered and coily styles also require 3,204 overhead samples with
  more than 2.5 mm of crown relief. The central forehead check uses 1,887
  samples across the full card set. All these checks exclude the cap.
- Each root and the next complete row of the front framing cards must lie
  within 2.5 mm of the corresponding physical head. Both visible rings
  after the six front loc roots are checked, with at least 12 mm of seated
  length. The seated rows stay fixed through both independent tucks.
- The front cap rim must be curved, light and fully transparent. The
  perimeter uses both fine atlas lanes, indexed 4 and 5 from zero.

## Mounting a shared groom

The reference implementation is
`avatar_rig_kit.hair_card_gen.binding.bind_hair`. Each GLB has one skinned
`Body_Hair` primitive. Read `mesh.extras.clearance` or the corresponding
`metadata.stylesClearance[style]` entry in the manifest. Coordinates are
glTF metres, Y up. Apply the fit for the selected base exactly once.

```text
fit = clearance.headFits[base]
origin = targetHead + fit.offsetM
position = origin + (sourcePosition - clearance.sourceHeadM) * fit.scale
delta = sourceDelta * fit.scale
normal = normalize(sourceNormal / fit.scale)
goggles = origin + (socketPosition + clearance.foreheadOffsetM) * fit.scale
helmet = origin + socketPosition * fit.scale
```

Use the same position transform for spring pivots and tips. Reuse the
existing head joint, append the active spring chains before remapping the
skin, and keep the unweighted tip handles outside the skin palette. The
largest combined palette has 88 entries. Recompute inverse binds in the
target frame. Apply the normal transform to `_PROXY_NORMAL` and the direction
transform to tangents. The neutral morph weights are both zero. The equipment
tests use `hatTuck=1` for the helmet or `goggleTuck=1` for the goggles.
The strap contact surface leaves 0.08 mm of clearance to avoid coincident
triangles.

During packing, the spring weights are limited by the swept volume of each
triangle against the two bind surfaces and the equipped gear. The rig-kit
tests recompute the travel bounds from the delivered joint limits, rest
pivots and weights. The proof covers the neutral and fully tucked shapes
with fixed head and shoulder meshes. Animated body poses, head sculpts and
simultaneous helmet and goggle weights are outside that proof.

Resolve the three KTX2 URIs relative to the GLB and share them across all
styles and tiers. The six lanes run from dense roots through two lock lanes,
broken tips, wisps and flyaways. Multiply the albedo alpha by `COLOR_0.a`
before the card cutoff of 0.25. Read linear flow RG as `2 * rg - 1` along
the strand. The linear depth RGB channels hold relief, ambient visibility
and strand ID. Keep the extra channels available to the hair shader.

## Skin channels and residency

All three base manifests reference the same linear textures under
`bases/protagonist-human`. Sample them in the existing Head material.
The metadata lives in `metadata.skinDetails`.

| Role | Channels in RGBA order | UV |
| --- | --- | --- |
| `cosmetic_decal_ktx2` | lip, liner, blush and freckles, selected mark | Head for RGB, shifted Head for A |
| `micro_pore_ktx2` | tangent X, tangent Y, cavity visibility, roughness | repeating, 16 tiles in the Cycles portraits |
| `wrinkle_ktx2` | forehead, glabella, crow's feet, nasolabial | Head |

For the mark, first add `markUVOffset = [0, 44/512]` to the glTF UV. Use
this coordinate for both the alpha lookup and the selected box test. The
offset places the locked atlas boxes over the sculpt's brow, cheek and nose.
The other three channels use the unchanged UV. Preserve the independent
channels during filtering and disable alpha premultiplication.

| Selection | U range | glTF V range |
| --- | --- | --- |
| 1 brow scar | 0.55 to 0.72 | 0.22 to 0.36 |
| 2 cheek scar | 0.24 to 0.42 | 0.43 to 0.56 |
| 3 nose bridge band | 0.42 to 0.58 | 0.36 to 0.44 |

The 512px authoring decal uses 349,552 bytes with all mips in a 16-byte
4x4 block format. For the 150 KiB budget, remove mip 0 before allocating
the GPU texture. The `--resident` option copies the original compressed
levels 1 through 9 into a 256px KTX2 without re-encoding. That tail and the
two full 128px textures use 87,408 + 21,872 + 21,872 = 131,152 bytes
in this format, before device-specific allocation padding. A sampler bias
alone retains the full allocation. The Cycles sheets use the rebased decal.
