# Third-Party Notices

Foundry 3D source code and project-authored documentation are licensed under the
MIT License in `LICENSE`. Installed npm and Python dependencies retain their own
licenses as listed in `pnpm-lock.yaml` and `uv.lock`.

## Adapted and Referenced Components

- **mesh-2-hair** (`packages/avatar-face-runtime/src/hairMaterialTsl.ts`,
  `python/avatar_rig_kit/avatar_rig_kit/hair_card_gen/`):
  MIT License, Copyright (c) 2026 VibeGameEngine. See
  `packages/avatar-face-runtime/LICENSE.mesh-2-hair` and
  `python/avatar_rig_kit/avatar_rig_kit/hair_card_gen/NOTICE`.
- **openClothSim** (`packages/avatar-face-runtime/src/cloth/openClothSim.ts`):
  Apache-2.0 License architectural inspiration and attribution (`ig-shadow-walker/openClothSim`).
  See `packages/avatar-face-runtime/LICENSE.openClothSim`.
- **Google GNM** (`python/avatar_mocap_py/avatar_mocap_py/gnm_provider.py`,
  `python/avatar_portrait_gnm/avatar_portrait_gnm/gnm_head_bust_baker.py`):
  Apache-2.0 License. Checkpoints and weights are not bundled in this repository;
  users download upstream model files separately under their upstream terms.
- **Blender Python API (`bpy`) & Procedural Hair Nodes:**
  Blender scripts in `python/avatar_rig_kit` and `python/avatar_motion_rig` execute
  inside Blender (GPL-3.0-or-later) and load Blender's bundled CC0
  `procedural_hair_node_assets.blend` at bake time. MIT-licensed scripts are
  compatible with GPL-3.0-or-later execution inside Blender.
- **VRM 1.0 Specification (`VRMC_vrm`, `VRMC_node_constraint`, `VRMC_springBone`):**
  Runtime solvers and exporters implement the open VRM 1.0 specification
  (`https://vrm.dev/licenses/1.0/`).
- **Optional Audio-to-Face ONNX Weights (`lam-int8.onnx`):**
  `python/compute_fabric` ships with a built-in pure-NumPy `DeterministicAudioA2F`
  fallback and bundles zero neural weights. Users who mount optional third-party
  ONNX audio-to-face weights are responsible for complying with the model's
  upstream license.
- **Shared Asset Library Metadata (`assets-library/`):**
  This repository tracks catalog metadata and manifests only; binary 3D payloads
  are git-ignored. Project-authored asset deliverables listed in `catalog.json`
  are licensed under CC-BY-4.0 (with Apache-2.0 GNM provenance noted where
  applicable).
