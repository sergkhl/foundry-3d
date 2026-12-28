# Foundry 3D

Shared TypeScript and Python SDK for VRM 1.0 humanoid rigging, motion retargeting, facial mocap, Three.js WebGPU avatar and portrait rendering, glTF/KTX2 asset packing, visual QA, and privacy-guarded compute offload.

Built to power WebGPU 3D applications including [GLASSDOME ZERO](https://github.com/sergkhl/glassdome-zero).

## Packages

### TypeScript (`pnpm` workspace, Node 26 LTS, TypeScript 7, Three.js `0.187.0`)

- [`packages/avatar-face-runtime`](packages/avatar-face-runtime) (`@foundry-3d/avatar-face-runtime`): Subpath exports (`"."`, `"./recipe"`, `"./portrait"`, `"./driver"`). Canonical `ARKIT_NAMES`, `AudioFaceDsp`, `NeuralFaceClient`, `TutorFaceDriver`, pure-TS `VRMC_node_constraint` + `VRMC_springBone` solver (PBR-first, no MToon), `AvatarProportionSolver`, `.cage.bin` garment reprojection, dual-mode `stylized-pbr` / `cel` TSL `AvatarMaterial`, MIT `mesh-2-hair` TSL `AvatarHairMaterial`, photorealistic `RealisticSkinMaterial` / `RealisticEyeMaterial` / `RealisticOralMaterial`, shared `./portrait` studio rig, bust binder, pose-correct normal/tangent updater, and 1-draw-call GPU `MicroStrandRibbons`.
- [`packages/avatar-mocap-sdk`](packages/avatar-mocap-sdk) (`@foundry-3d/avatar-mocap-sdk`): Canonical `UnifiedFaceFrame` (`OpenXR-63 Core -> ARKit-52`), MediaPipe web adapter, and iPhone TrueDepth UDP (`21412`) bridge client.
- [`packages/gltf-asset-pack`](packages/gltf-asset-pack) (`@foundry-3d/gltf-asset-pack`): `@gltf-transform` KTX2 packer (`ETC1S` sRGB + `UASTC` linear, hard-rejecting `UASTC_HDR`), `EXT_meshopt_compression`, static animation channel pruner, VRM extension index remapper, `assetLibrary.ts` SHA-256 catalog resolver, and `--verify-only` profiles (`game-etc1s-uastc`, `studio-uastc-lossless`, `demo-webp-exp`).
- [`packages/webgpu-kit`](packages/webgpu-kit) (`@foundry-3d/webgpu-kit`): Safari WebGPU compile stabilization (`quickYields`, `compileFor`, `GpuDone`), `GPU_TROUBLE_PATTERN` tracker, decoupled `createForwardScenePass`, dual-mode hair quality (`resolveHairAlphaMode`, `createDesktopUltraTraaNode`), and Desktop Ultra `createRimDepthTransmissionPass` (`512x512` `depth32float`).
- [`packages/visual-qa-harness`](packages/visual-qa-harness) (`@foundry-3d/visual-qa-harness`): Worktree-hashed Playwright ports (`5300..5899`), macOS sandbox and Metal WebGPU preflight probes, cached Chromium discovery, frame-synced `.mp4` `videoCapture.ts`, and `sharp` contact-sheet / before-after comparison plate composition.

### Python (`uv` workspace, Python 3.12+, Blender 5.3+ headless)

- [`python/avatar_rig_kit`](python/avatar_rig_kit): `normalize_humanoid_rig.py` (VRM 1.0 Wire-Standard Core), `face3d_clean.py`, `face_rig3d.py`, semantic vertex-group `face3d_ink.py`, `face3d_qa.py`, `.cage.bin` garment fitter (`cage_baker.py`), `asset_library.py` / `sync_shared_assets.py`, `bust_baker.py`, modular offline GNM photorealistic portrait baker (`gnm_head_bust_baker.py`, `portrait_skin.py`, `portrait_face.py`), and `hair_card_gen/` (`curves_groom.py`, `atlas_baker.py`).
- [`python/avatar_motion_rig`](python/avatar_motion_rig): `ControlRig` on canonical VRM-Core (per-digit finger controls, zero legacy `mixamorig:` aliases), `locomotion.py`, `protagonist_clips.py`, `soma_to_control_rig.py`, `anim_rig_qa.py`, and `AvatarClipNPZ v1` I/O.
- [`python/avatar_mocap_py`](python/avatar_mocap_py): `UnifiedFaceFrame` Python codec, MediaPipe adapter, iPhone UDP bridge, and strictly local `google/gnm` reference-video extractor (`privacyZone: "local_only"`).
- [`python/compute_fabric`](python/compute_fabric): FastAPI offload service (`COMPUTE_ENDPOINT`) with a 2-lane 16 GB RAM governor, built-in pure-NumPy `DeterministicAudioA2F` (plus optional user-supplied ONNX audio-to-face streaming), CPU avatar finalize bake, and HTTP 403 biometric privacy guard.

## Quick Verification

```sh
pnpm install && uv sync --all-packages
pnpm contracts:check
pnpm -r run typecheck && pnpm -r run test && pnpm -r run build
uv run ruff check python && uv run pytest python -q
```

Tests that require optional local binaries (`toktx`, `ffmpeg` with `libx264`, Blender, or git-ignored asset caches) skip cleanly on a fresh checkout.

## Documentation & Contracts

- [Architecture & Invariants](docs/ARCHITECTURE.md)
- [Contracts](contracts/) (`arkit52.json`, `unified-face-frame.schema.json`, `humanoid-rig-v1.schema.json`, `avatar-recipe.schema.json`, `shared-asset-library.schema.json`, `tutor-bust.schema.json`, `avatar-clip-npz-v1.md`)
- [Shared Asset Library Metadata](assets-library/README.md) ([catalog.json](assets-library/catalog.json))
- [ADRs](docs/adr/) (`0001` VRM-Core, `0002` UnifiedFaceFrame & GNM, `0003` ComputeFabric & Privacy)

## License

MIT License. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md) for third-party component attributions.
