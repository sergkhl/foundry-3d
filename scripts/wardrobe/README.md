# Explorer wardrobe

Run from the repository root with a synced binary library. The build uses Blender 5.3 in
offline background mode, the workspace Python environment, KTX-Software (`ktx` and
`toktx`), and the local Meshopt packer. Motion tests read the locally built avatar
runtime. Keep the helmet, goggles, boots, trousers, base traits and motion
clips available when checking a partial build.

## Rebuild

```sh
work="$(mktemp -d)/fix1"
uv run python scripts/wardrobe/wardrobe.py --work "$work/build" \
  --items tshirt tech-jacket ceramic-suit survey-cloak --install
```

Omit `--install` to keep everything in staging. The four repair targets
above leave the existing trousers and boots in place. The full set includes
`field-pants`, `boots`, `tech-jacket`, `ceramic-suit`, `forehead-goggles` and
`explorer-helmet`. The installer updates only the selected entries and their
payloads. Use a fresh staging directory when checking reproducibility.

* `upper.py`, `field.py` and `cloak.py` draft the clothes on each bind in
  millimetres. The GLBs use metres, Y up and +Z forward. The two tiers have
  separately authored ring counts and share the same texture charts.
* `surface.py` maps the jacket trim and ceramic shells to surface triangles.
  `jacket.py` builds the raised zip and panel seams. `armour.py` forms the
  split collar, sternum fork, shoulder, dorsal and limb plates over the
  articulated liner. The unqualified jacket files remain the human fit.
* `tailor.py` transfers weights and boundary normals from the decoded Body by
  nearest-face interpolation, then adjusts articulation, clamps and normalizes
  four weights. `atelier.py` saves editable quad meshes with a rig, packed
  textures and a hidden fit reference. `source_check.py` reopens the files.
* `delivery.py` splits UV seams, computes tangents and packs the primitives.
  Cages are baked **after** packing. Each 20-byte record addresses a triangle
  of the original Body. Apply the trait projection before removing triangles.
  Union the packed triangle indices in all equipped delete groups once.
  Whole-region masks alone omit the partial regions at hems and cuffs.
* Resolve a skinned piece via `metadata.fitFiles[baseAssetId][tier]`. It gives
  `glb`, `cage`, `deleteGroup`, `tintMask` and `triangles`. Paths are relative
  to the library root.
  The two rigid accessories share geometry across bases and use
  `metadata.headFits[baseAssetId]` at `Socket_Head`.

For Commit Bake, the uniform opaque texture arrays use 1024 px square
layers on desktop and 512 px on mobile. The shipped garment layers already
match. The original Body GLBs carry mixed resolutions for their close-ups.
Prepare tier-sized copies of the Body albedo, normal, ORM and tint layers
before combining them with wearables. Provide these as the `body` slot's
`textures` overrides. Preserve the four independent tint channels and
normalize the resampled normals before encoding. Keep the original Body
buffers and triangle order for cage projection and deletion.

## Shading and cloth

Each tint texture stores independent weights in linear LDR UASTC. Read alpha
as the fourth dye weight. Albedo is sRGB. The helmet retains its ETC1S color
texture format, separate emissive HUD and adjustable visor opacity.

| Channel | Recipe value | Broadcast White | Use |
| --- | --- | --- | --- |
| R | `suitPrimaryHex` | `#24313f` | Main fabric and undersuit |
| G | `suitSecondaryHex` | `#f5f4f0` | Ceramic plates, contrasting cloth or leather |
| B | `suitAccentHex` | `#e5c37a` | Narrow trim and insignia |
| A | `metalTrimHex` | `#6c7176` | Buckles, canisters and fasteners |

The cloak cage targets only `Cloak_Yoke`. Both tiers deliver one identical
16 by 16 grid per base in `Cloak_Panel`. Its node declares `extras.clothPanel`
so Commit Bake keeps it separate from the yoke. The first two rows have UV V at least
0.93 and zero red vertex weight. Red reaches one at the free hem. Use
`material.vertexColors = false` for this panel while retaining the geometry's
`color` attribute. Check that this remains disabled after Commit Bake,
including when consuming a previously built runtime. The solver reads
the attribute as freedom data. Use
`metadata.clothSim` for Desktop-Ultra. The skinned fallback has four drape
chains of three nodes each, including an unweighted tip. The shared palette
contains the original 64 joints and eight weighted drape joints. Spherical
joint limits and 25 body colliders carry the sweep of each knee and heel
across the lower pleats. The panel has no wind force at rest.

Place the skeleton at the initial pose before resetting the springs. The
probe settles eight spring timesteps at that pose on a new mount or a seek.
On Desktop-Ultra reset the cloth to the resulting posed surface. For each
frame apply animation, step the springs, then step XPBD with those skinned
targets. The 34 mm tether constrains fine motion around the moving targets.
The solver uses one substep, two iterations and bending compliance 1.18.
Standard and mobile use the skinned springs alone.

## Standalone field belt

```sh
blender -b --factory-startup --offline-mode --python-exit-code 1 \
  -P scripts/wardrobe/build_field_belt.py
```

The generator writes `assets-sources/wearables/explorer_field_belt.blend`.
Switch the enabled top-level collection to select one of the two fits. Each
assembly has a hips pivot and labelled attachment groups. The Blender scene
uses metres, Z up, front along -Y and the wearer's left along +X. The existing
waist silhouettes are read for fitting and inspection only. The blend contains
the two harnesses and packed four-channel mask. There is no runtime belt entry.

The belt has its own dye convention. R covers glass and enamel, G leather
and stitching, B brass and accent rings, and A steel and gunmetal. Sample
the UV map as non-color data with independent RGBA channels. When fitting
a new trouser mesh, register the hips first, check the waist, then transfer
the sling to the left upper leg and hips. Repeat the fit and motion checks
after the merge.

## Check and photograph the installed assets

```sh
pnpm contracts:check
uv run ruff check python scripts
uv run pytest python/avatar_rig_kit/tests/test_wave3_wardrobe.py -q
uv run python scripts/hair/build.py --check --sweep
uv run python scripts/wardrobe/verify.py --output "$work" --jobs 6
uv run python scripts/wardrobe/verify.py --output "$work" --quick
uv run python scripts/wardrobe/fix1_sheets.py --output "$work" --device CPU --samples 56
```

The four `wave3_fix1_*.png` sheets go in the parent of the supplied output
directory. Use a named subdirectory under the desired destination. The full
check writes `wave3_metrics.json`
and a `checks` directory containing motion traces and results. It checks bind,
lowered arms, eight directional scale corners, both build extremes, all frames
of idle, walk, run, jump, happy idle, fall, land and a half turn. Both
protagonist fits have 516 motion samples including the turn. The original
human fit has 472. The scale corners use bind and the first idle, walk and
run poses. Each build extreme uses the entire sequence.
The visible Body, inseams, armholes, headgear, hood, belts, boots and both
moving cloak variants have distinct BVH checks. The shared row of sewn
vertices is the attachment seam. The two tops must clear the belt equipment
and the full fabric return inside it. `hair_clearance.py`
tests the actual spring motion with each piece of headgear on all six
hairstyles and both fits and tiers. It also checks loose hair and both
tucks against the hood every frame. The ceramic collar check follows
each white face across UV seams through the chamfer, metal walls and
inner return. All six styles must clear both plates in fixed poses and
with spring motion. The additional checks project the collar, shoulder
fasteners, pauldrons, shoulder blades and spine through the packed cage
on Slim, default and Broad. The Feathered Layers changes live in
`scripts/hair/feathered.py` and apply to both targets at guide generation.

The piping follows a variable-width curve in the mantle chart. The compass
shares the moving shoulder faces. When adjusting the shoulder cut, update
the tangential coordinates in `finish.py` and keep the chart diagonals
aligned. The wardrobe tests project the decoded gold pixels onto the
shoulder in Idle 00 and measure the diameter in 48 directions on both
fits and tiers. This catches a stretched circle even if the flat pattern
looks round.

Each frame is also tested as a direct seek on both playback paths. The BVH
sweep checks the independently reset poses as well as continuous playback.
It measures both the centre four hem vertices and the farthest point
of the entire hem against the heel counters in idle. The centre average
and the deepest pleat must both stay within 60 to 140 mm. Within a
clip it checks the largest movement of any hem vertex in upper chest space.
The 180 mm limit catches a stay switching sides across a flexed knee.

The cloth probe clips the 450 faces against the ten collision hulls in
both playback and direct starts. It verifies five complete timed traversals
against the captured float32 positions, including clip starts, and reports
wall, thread and process CPU timing summaries including outliers. The 1.2 ms gate
uses mean process CPU, median elapsed time and the worst per-pose median CPU.
The reported step includes springs and XPBD. XPBD alone and discontinuous
seeks (which include reinitialization) also have separate timing summaries.
The fast recheck hashes the actual inputs and evidence, revalidates sample
counts and thresholds and rejects stale or incomplete results. A first run
or any changed input requires a full sweep. The Cycles script enforces this
check before using the packed meshes and simulated positions for its sheets.

`wave3_render_rgb.json` measures actual display pixels on visible ceramic
surfaces. Camera rays identify the first object and its atlas coordinates.
The sample grid excludes mixed edge pixels using only spatial coverage of
the decoded pure G mask. It keeps shadows and highlights and reports every
sample over the red-to-blue limit.
