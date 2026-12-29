# @foundry-3d/avatar-face-runtime

TypeScript ESM for Three.js r187 WebGPU. The package exports its public API from
`src/index.ts`. Imports and server frame injection perform no network requests.

## Face and speech

`ARKIT_NAMES` is the wire order for each 52-weight frame. Use the mesh's
`morphTargetDictionary` when applying named weights, since glTF targets can be
ordered differently. The projector preserves every ARKit weight through a
canonical OpenXR lift and projection. Retain the original `UnifiedFaceFrame` for
separate left and right region values, tongue direction, head pose and gaze.

```ts
import {
  ARKIT_COUNT, NeuralFaceClient, composeAvatarFaceFrame,
} from '@foundry-3d/avatar-face-runtime'

const client = new NeuralFaceClient({ speechProfile: 'realistic-female-v1/lam-int8' })
const projectionScratch = new Float32Array(ARKIT_COUNT)
const weights = composeAvatarFaceFrame({})

client.beginTurn(turnId)
client.pushPcm24k(turnId, pcm16Bytes)
client.injectFrames(turnId, startFrame, rawFrameBytes, { fps: 30, calibration: 'raw-lam-int8' })
client.injectWords(turnId, [{ text: 'now', startSec: 0.15, endSec: 0.55 }])

const speech = client.sampleAt(playedSamples24k)
composeAvatarFaceFrame({ frame, projectionScratch, speech, expression }, weights)
```

- Start a turn before feeding PCM. Use a unique turn ID to discard delayed
  packets. Call `finishTurn(turnId)` after the last PCM chunk and `clearTurn()`
  after playback. Sampling uses the actual 24 kHz playback position.
- `injectFrames` accepts consecutive 52-byte unsigned frames, 1,560 bytes/s at
  30 Hz. `injectFramedPacket(turnId, bytes, fps)` accepts the default ComputeFabric
  WebSocket packet with a little-endian uint32 frame index and 52 payload bytes.
  `injectFloatFrames` accepts flat, frame-major `Float32Array` data.
- All three injection methods accept a numeric frame rate or an options object.
  Untagged neural frames keep the legacy raw LAM scale. Mark server DSP packets
  with `{ source: 'dsp' }` and pre-scaled neural packets with
  `{ calibration: 'full-scale' }`. Tags belong to each packet, including corrections.
- The client calibrates raw LAM before combining sources. It owns the single
  250 ms handoff from live DSP to neural speech. Mixed frames are full-scale.
  The default mixing profile is `realistic-female-v1/lam-int8`. Select
  `stylized-neko/lam-int8` or `stylized-explorer/lam-int8` on the client when
  mixing for those rigs. With no explicit profile, DSP or timed word to mix,
  the client returns the original tagged track for caller-side calibration.
- For the full WebAudio path, call `dsp.configureAnalyser(analyser)` once on an
  `AudioFaceDsp` instance. Pass `dsp.sampleAnalyser(analyser, sampleRate, dt)`
  as the second argument to `sampleAt` or supply a `sampleDsp` callback at
  construction. The PCM fallback uses the same six spectral bands, sampled
  at the playback cursor. A prediction gap falls back to live audio immediately.
  With no speech data available, sampling returns `null`. Use `copyAudioFaceFrame`
  when retaining frames across calls since sampling reuses buffers.

### Word alignment and motion

Word times are in seconds relative to the start of the turn. `injectWords`
accepts incremental updates and replaces words with matching start times.
The English spelling rules estimate pronunciation and vowel stress. For
known phoneme boundaries, supply sorted non-overlapping `VisemeCue` values
to `sampleVisemeCues`. The standalone solver is available from both the
package root and the driver entry point.

```ts
import { TutorFaceDriver, VisemeTimeline, fuseVisemeWithSpeech } from '@foundry-3d/avatar-face-runtime/driver'

const timeline = new VisemeTimeline()
const driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' })
timeline.beginTurn(turnId)
timeline.pushWords(turnId, timedWords)
const shape = timeline.sampleAt(playedSamples24k / 24000)
const speech = fuseVisemeWithSpeech(shape, audioFrame)
const pose = driver.update({ dt, speech })
driver.applyToRig(targets)
```

Use the shape directly for text-only playback. Measured silence attenuates
fused speech. The timeline, neural client and PCM analyzer mark eased samples
as `timed` so the driver can follow brief consonants. A static target from
`createVisemeFrame` uses the full spring response. Pass `dt: 0` for an immediate
snapshot or `speech: null` for an eased release. Both `reducedMotion` and
`paused` remove procedural offsets and return `pupilScale` to 1. Portrait
controllers apply the signed eye pitch and pupil scale to both eye materials.

### PCM16 on the server

```ts
import { DeterministicPcmA2F } from '@foundry-3d/avatar-face-runtime'

const analyzer = new DeterministicPcmA2F({ sampleRate: 24000 })
const bytes = analyzer.analyze(pcm16)
client.injectFrames(turnId, 0, bytes, { source: 'dsp', fps: analyzer.fps })
```

Input is mono PCM16 in an `Int16Array` or little-endian bytes. Batch analysis
starts a new stream. For arbitrary chunks, concatenate the results of `push`
and a final `flush()`. Both accept an optional callback for the reused float
frame and its index. For one 30 Hz block (800 samples at 24 kHz), use
`inferFrame(pcm16)` or `inferQuantizedFrame(pcm16, outputBytes, byteOffset)`.
Use one analyzer per stream and `reset()` before reusing it. Acoustic inference
estimates vowel effort and friction. Word or phoneme timing supplies finer
distinctions such as tongue placement.

### Frame composition

Frame composition fills untracked gaze axes from the binocular angles. Explicit
gaze controls take precedence. Each eye's vertical gaze is multiplied by
`1 - eyeBlink` after speech, expression and manual overrides.

## VRM core

Construct `new VrmCoreSolver(gltf, { fixedHz: 90 })` in the rest pose. The solver
uses GLTFLoader associations and extension data. For a standalone scene,
provide `{ scene, nodes }` in original glTF index order or store
`userData.gltfNodeIndex` on each node and `userData.gltfExtensions` on the
appropriate objects.

Call `step(dtSeconds)` after applying animation. Live simulation clamps a stall
to 100 ms and uses a fixed 60 to 90 Hz clock. For timeline scrubs, pass an
absolute pose sampler, for example `evaluateAtTime(seconds, t => mixer.setTime(t))`.
The solver restores rest transforms and replays from zero through the exact
endpoint. Keep procedural rolls and spring joints out of the animation tracks.

## Editor and commit

```ts
import {
  AvatarLiveRig, CageProjector, readCageBin, updateCompressedArrayLayer,
} from '@foundry-3d/avatar-face-runtime'

const rig = new AvatarLiveRig(body.skeleton, gltf.scene)
rig.mount('body', body)
rig.mount('head', head)
rig.mount('outerwear', jacket, {
  hideRegionMask: 1 << 12,
  deleteGroup,
  cage: new CageProjector(readCageBin(cageBytes), bindBody, bodyIndices, bindJacket),
  textures: { tintMaskMap },
})
rig.reproject(sculptedBody)
const baked = rig.commit({
  tier: 'desktop',
  material: {
    mode: 'cel', faceCenter, faceRadii, faceNormalBlend: 0.55,
    tints: [0x384e64, 0x878fa5, 0xf6c257, 0xced0d1],
  },
})
baked.bodyWearables.material.uCelStrength.value = 0.5
if (baked.textures.map) updateCompressedArrayLayer(baked.textures.map, 1, replacementMap)
rig.resumeEditing()
```

- Bind all parts to one VRM-Core skeleton. Use `sourceToRest` for legacy
  garments with a different rest pose. Values are per-joint glTF-space
  transforms in meters. Rigid props use `rig.mountSocket('Socket_Forehead', prop)`
  and stay outside the skin palette.
- Cage records are little-endian 20-byte tuples with a uint32 triangle ID,
  three float32 barycentric weights and a signed float32 normal offset.
  Supply the unpruned bind topology, decoded garment vertex order and a body
  sculpt in the same space. The caller updates its visible body geometry.
- Author a scalar unnormalized `_region_id` from 0 to 31 and split vertices
  along region boundaries. Preview changes write one uint uniform. A precise
  per-garment delete group supersedes that garment's preview mask. Explicit
  manual hides still apply. For reordered topology, provide `sourceTriangleIds`
  mapping each current triangle to its bind triangle. Re-bake delete groups
  for LODs where no exact correspondence exists.
- Supply KTX2Loader compressed textures of a common square size. Use 1024 px
  for desktop and 512 px for mobile. Pack sRGB base color and linear UASTC
  normal, ORM and four-channel tint masks. Validate the source codec at
  asset packing time. The runtime checks transcoded blocks and transfer state.
  Layer 0 is the body, followed by wearables in mounting order. Replace a
  populated layer with the same format and mip chain. Re-bake for layout changes.
- The committed base pass draws the merged zero-morph body and garments once
  and the split head once. The head needs at most 7,000 vertices and 52 named
  position-only morphs. Author sparse glTF accessors before loading. Mobile
  enforces 15,000 dressed body triangles. Socket props, optional ink hulls,
  shadow passes and renderer output conversion have separate draw costs.
- Explicit cel settings style a standard PBR head and share the body's cel
  control. A custom head node graph is preserved. `createPolarIrisNode` takes
  iris-local UVs. Set `_ink` to zero on eyes, lashes, brows, teeth, tongue,
  nostrils and front lips for `createInkOutlineMaterial`.
- `commit` switches visibility only after a successful bake. `resumeEditing`
  releases the committed resources. `rig.dispose()` also detaches mounted
  meshes and restores source bindings. For standalone baking, mount the
  returned group under the same rig root and call `baked.dispose()` when done.

## Hair

`createAvatarHairMaterial` returns an `AvatarHairMaterial` with shifted R and
TRT highlights, warm backlight transmission, root occlusion and fiber detail.
Share the body's cel uniform to move from silky PBR at 0 to an anime highlight
band at 1 without rebuilding the shader.

```ts
import { Vector3 } from 'three/webgpu'
import { createAvatarHairMaterial } from '@foundry-3d/avatar-face-runtime'

hairMesh.material = createAvatarHairMaterial({
  map: hairAlbedo,
  celStrength: bodyMaterial.uCelStrength,
  hairCenter: new Vector3(0, 1.63, 0),
  hairRadii: new Vector3(0.107, 0.128, 0.115),
  tangentMode: 'cranial', rootMode: 'height',
  tintMaskMap, tints: [0x1e2a42, 0x475b74, 0xabcde2, 0x00b3ab],
})
bodyMaterial.uCelStrength.value = 0.5
```

- Fit the ellipsoid in mesh bind space, in meters. A `proxyNormal` vec3
  attribute takes priority. Adjust `uNormalTransfer` before or during animation.
  For a combined mesh, pass a scalar vertex weight as `hairMask`.
- For cards, the defaults use UV V from root (0) to tip (1). Linear `flowMap`
  RG encodes signed UV direction in [0, 1]. Without flow the shader uses the
  mesh tangent, then a crown-to-tip fallback. The example forces this fallback
  for atlas UVs. Linear `depthMap` R runs from cavity (0) to exposed fiber (1).
- Pack roots, base, highlights and tips as independent RGBA weights in a
  linear UASTC `tintMaskMap`. Change `uTintR` through `uTintA` and `uTintStrength`
  live. Card coverage comes from the albedo alpha.
- Alternatively, `rig.mount('hair', hairMesh, { hair: { hairCenter, hairRadii } })`
  reuses the source PBR maps and a mounted `AvatarMaterial` body's cel uniform.
  One default `opaque` hair slot keeps its own palette in the two-draw bake
  with no discard. Double-sided `alphaMode: 'mask'` (default `alphaCutoff` 0.38)
  and `alphaMode: 'alphaHash'` cards need a separate draw.

Hair optics are adapted from `vibegameengine/mesh-2-hair` under the
[MIT license](./LICENSE.mesh-2-hair).
