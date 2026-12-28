# Hair Curves, cards and GPU micro-strands

The portrait baker uses Blender 5.3.1 native Hair Curves for authoring. The
same evaluated guides drive layered cards and small, skin-attached fibers.
Cycles renders a separate strand atlas. Geometry uses meters, +Y up and +Z
forward. UVs start at the top left, with +V running from root to tip.

## Groom and card geometry

A `HairGuide` contains root-to-tip positions, full width, one to six layers
and a region. The following example works with NumPy alone.

```python
from avatar_rig_kit.hair_card_gen import HairGuide, Scalp
from avatar_rig_kit.hair_card_gen.curves_groom import build_groom_cards

scalp = Scalp(center=(0, 1.645, 0), radii=(0.09, 0.105, 0.1))
points, _ = scalp.trace([0, 15, 40, 85, 130], [25, 50, 65, 35, 5])
guides = [HairGuide(points, width=0.018, layers=3, region="locks")]
cards = build_groom_cards(guides, scalp, cluster_size=4, seed=12051)
mesh = cards["locks"]
```

In Blender, pass the same guides through the native object and dependency
graph first. The optional modifiers come from Blender's bundled CC0 library
`datafiles/assets/nodes/procedural_hair_node_assets.blend`. A mesh supplied
as `surface=` enables surface-based grooming.

```python
from avatar_rig_kit.hair_card_gen.curves_groom import create_hair_curves, read_hair_curves

obj = create_hair_curves("Portrait", guides, node_groups=("Set Hair Curve Profile",))
evaluated = read_hair_curves(obj)
cards = build_groom_cards(evaluated, scalp, mobile=True)
```

- `build_groom_cards` groups trajectories within a region. Increase
  `cluster_size` above one to combine nearby guides with similar tips.
  The portrait regions are `base`, `locks`, `temple` and `fly`. Each tier
  selects its density from six atlas lanes. The shared portrait mesh uses
  the lower sample count with `mobile=True`.
- `_geometry.py` transports Bishop frames along each guide, narrows strips at
  tight bends and creates three vertices per V-cambered row. Each interval
  has four triangles. Keep the U tangent sign and independent strip seams.
  U has 2.4 percent side gutters per lane. V spans 0.007 to 0.993.
- Contacting rows lift just enough to clear the fitted surface by 0.2 mm
  by default. `_PROXY_NORMAL` transfers scalp shading most strongly near
  dense roots. Free lengths retain the wave normals. Export it alongside
  `POSITION`, `NORMAL`, `TANGENT` and `TEXCOORD_0` from `HairMesh.attributes`.
  The portrait base uses the `HairScalp` material and a `COLOR_0.a` root fade.

For measured geometry, `Scalp(center=..., sampler=...)` accepts a function
mapping N by 3 unit directions to surface points and outward normals.

## Orthographic Cycles atlas

In Blender, call `atlas_baker.bake_strand_atlas(directory, palette)` with
three dark-to-light sRGB swatches in the 0 to 255 range. Cycles renders
three matching 2048 x 2048 passes from seeded native curves. Outside
Blender, `atlas_baker.strand_maps(directory)` yields each name, master and
runtime array. All six lanes retain their measured alpha and gutters.

| Map | Runtime size | Channels | Encoding |
| --- | --- | --- | --- |
| `hair_blonde_albedo` | 2048 x 512 | RGB dye, A coverage | sRGB color and linear alpha |
| `hair_blonde_flow` | 1024 x 256 | RG signed UV direction mapped to [0, 1], B strand normal Z | Linear |
| `hair_blonde_depth` | 1024 x 256 | R relief, G ambient visibility, B strand ID | Linear |

`coverage_preserving_mipmaps(rgba, lanes=6)` takes straight linear RGBA
and returns the base plus levels 1 through 6, stopping at 1 x 1. Pass
`levels=None` for the full KTX2 chain. Decode sRGB before filtering and
encode RGB again afterward. The filter averages all four channels
independently. Each lane keeps the closest representable fraction of
texels at or above the 0.25 alpha cutoff, with at least one hit for a live
lane. Once the image is narrower than six texels it uses total coverage.
The exporter passes the authored levels to `toktx --mipmap`.

## GPU micro-strands

`curves_groom.encode_micro_strands(strands, vertices, triangles)` takes
`MicroStrand` paths and the final split Head skin primitive in a common
frame. It binds each root to the closest triangle. Keep vertex order
stable. `EncodedStrands.decode(posed_vertices)` reconstructs the curves on
a deformed Head for CPU checks.

| Little-endian record | Fields in byte order |
| --- | --- |
| Attachment, 16 bytes | A, B, C vertex indices (3 x u16), kind (u8), point count (u8), B and C weights (2 x UNORM16), first point index (u32) |
| Point, 8 bytes | Local XYZ (3 x i16 at 65536 units per meter), radius (u16 micrometers) |

The weighted anchor uses A = 1 - B - C. X follows AB, Z follows the wound
triangle normal and Y = Z cross X. Offsets include the root residual.
Kinds 0 through 4 denote upper lashes, lower lashes, brows, hairline and
flyaways. The single published GLB embeds the 16,384 attachment bytes
and 73,728 point bytes. Resolve the two buffer views through
`scenes[0].extras.foundryTutorBust.microStrands` using
`attachmentsBufferView` and `pointsBufferView`. Three.js can pass both
`parser.getDependency("bufferView", index)` results directly to
`parseMicroStrandBuffers`. No sidecar or extra morph vertices are needed.

| Prefix | Upper lashes | Lower lashes | Brows | Hairline and part | Flyaways |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard (256 strands) | 64 | 32 | 80 | 64 | 16 |
| Ultra (1,024 strands) | 256 | 128 | 320 | 256 | 64 |

Both tiers use nine points per strand. The ordinary textured eyelash and
brow primitives stay available when the runtime disables the ribbon pass.

See [NOTICE](NOTICE) for the MIT attribution covering the adapted card math.
