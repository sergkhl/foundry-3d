# Protagonist base assets

Run from the repository root with Blender 5.3, KTX-Software, the workspace
Node dependencies and the Python 3.14 uv environment. All modeling, painting,
animation and packing run locally.

## Inputs and rebuild

Keep the original `protagonist_canonical_quad.blend` in
`assets-sources/bases/protagonist-human/`. The existing human library entry
also supplies its face configuration, registered groom guide, surveyed head
pivot and three GLB-only gestures. The rebake recognizes already refitted
gestures so subsequent rebuilds do not apply the clavicle change twice.

```sh
pnpm --filter @foundry-3d/gltf-asset-pack build
uv run python scripts/protagonist/build.py --work .local/protagonist
```

This builds and verifies all three bases in the work directory. To install
the results, run the following command. It repeats verification on the files
in that directory before copying the source blends and public payloads.

```sh
uv run python scripts/protagonist/build.py --work .local/protagonist --stages install
```

Use `--bases masculine feminine human` to select one or more bases and
`--stages` to repeat a portion of the build in the order below. Regenerate
all downstream stages when changing an input.

1. `extract` reads the quad loops, UVs, facial keys and hierarchy in Blender.
2. `clips` builds a 64-joint bind, bakes seven actions and checks interpolated
   sole contacts. The modular run has 120 Hz keys to preserve the original
   running speed. The legacy player's 30 Hz run uses a longer cycle.
3. `cages` fits the body and face, weights the joint bends, sets region
   boundaries and extracts the scalp. `portrait.py` transports the neutral
   sculpt through every expression and refines the blink, smile and jaw.
   The human asset keeps its published 57 x 57 guide for existing grooms.
4. `lod` reduces the surfaces under pose constraints, retaining the seam,
   scalp, facial landmarks, front enamel, oral cavity and plantar contacts.
   It solves clavicle weights against both build and age endpoints.
5. `maps` paints the albedo, height-derived normal, ORM and independent
   tint channels. The tank binding follows the relaxed shoulder surface on
   the desktop mesh. Rebuild it after a weight, contour or LOD change. The
   editable blends contain the full 2K maps.
6. `pack` writes the glTF skin, sparse facial targets, motion and humanoid
   extensions. It calls the workspace packer for meshopt and LDR UASTC.
   Body maps use uniform Commit Bake tier sizes (1024 px desktop, 512 px
   mobile) across albedo, normal, ORM and tint masks so Body + wearables pack
   natively into CompressedArrayTexture without resampling. The resident
   buffer check enforces 22,000,000 bytes including the studio reserve.
7. `traits` encodes F3DT using the final packed vertex order. It derives
   joint and socket offsets from the decoded deltas, then writes the
   per-tier counts and landmark coordinates.
8. `source` saves the editable Blender objects, 52 keys, point-domain
   F3DT fields, rigid sockets, guide and packed textures.
9. `verify` reopens the blends and checks the runtime payloads. Read
   `verified_desktop.json` and `verified_mobile.json` under each base in
   the work directory. The texture memory estimate includes the masks,
   mip chains, geometry, dense morphs, skin and a studio reserve. Live
   renderer telemetry is a separate integration check.

## Portrait and motion checks

The modular head sweep covers 4,608 selections at each of 228 expression
poses per tier. It includes the sheet's bilateral smile with 0.42 cheek
squint at open, half-closed and closed lids, all 52 individual keys and
all half-step combinations of blink, smile, jaw and pucker. It also
checks horizontal, vertical and diagonal gaze through a blink in
quarter steps with and without the smile. Vertical gaze fades with
the blink as it does in the runtime. The scalp anchors remain
stationary. A componentwise bound on the combined head
displacements enforces the 32 mm limit. Each pair of opposing lip or lid
edges must close in order to within 0.001 mm, including mouthClose and
a smiling blink.
The verifier also checks the shortest altitude divided by the longest
edge of every deformed head triangle. Ratios under 0.01 fail the build.
The sweep reuses a result only for geometrically identical edge pairs.

`portrait_qa.py` samples the decoded KTX2 maps at the oral triangles and
casts front rays on a 0.25 mm grid through the packed mesh. The reports
include projected areas in square millimetres for both dental arches, the
tongue and the cavity at rest, in the smile and at full jaw opening.
After rendering, the same projection identifies pixels on each oral
surface in the unedited Cycles panels. Each base's `oral_lighting.json`
records the pixel counts and mean RGB for the upper teeth in Smile and
for both arches, tongue and cavity in Jaw open. These checks catch a
correctly painted insert that is still occluded or lost in shadow.

## Previews

Run these checks after installation and before generating contact sheets.
The fast checks sample clip frames. The build verification covers every
frame and checks the entire Body for triangle intersections in Blender.

```sh
set -e
for base in masculine feminine human; do
  folder=assets-library/bases/protagonist-$base
  name=$base
  if [ "$base" = human ]; then name=hero; fi
  uv run python -m avatar_rig_kit.armpit_qa \
    --glb "$folder/protagonist_${name}_desktop.glb" \
    --clips "$folder/clips/idle.npz" "$folder/clips/walk.npz" "$folder/clips/run.npz" \
    --check-head-normal --min-head-normal-std 10 --max-crater-mm 5
done
pnpm contracts:check
uv run pytest python/avatar_rig_kit python/avatar_motion_rig -q
uv run ruff check python scripts/protagonist
uv run python scripts/protagonist/diagnostics.py \
  --work .local/protagonist/panels --out .local/protagonist/sheets
```

For Blender playback tests, set `FOUNDRY_TEST_RIG_GLB` to the absolute path
of a generated `desktop_bind.glb` when running `uv run pytest python/avatar_motion_rig -q`.
It has the same skin and geometry as the runtime export before attaching
the embedded performances, as required by the rig authoring tests.
The contact sheets use the installed desktop packages, including their
decoded KTX2 maps, idle frame zero, ARKit displacements and F3DT selections.
