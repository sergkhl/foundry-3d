# ADR 0001: VRM 1.0 Wire-Standard Core Humanoid Skeleton (`humanoid-rig-v1`)

- **Status:** Accepted (2026-12-25)
- **Scope:** `foundry-3d` and downstream humanoid WebGPU/Blender applications

## Context

Legacy 52-bone `mixamorig:*` skeletons created incompatible bone rolls across rigs, missing `root` and roll-twist bones, custom secondary-motion chains, and fragile per-character clearance workarounds.

## Decision

1. **Drop Mixamo FBX animations completely** and standardize every humanoid on **VRM 1.0 Wire-Standard Core (`humanoid-rig-v1`)**:
   - **Base Core (55 bones):** Ground `root` at `(0, 0, 0)` + 54 `VRMC_vrm` humanoid bones (`hips`, `spine`, `chest`, `upperChest`, `neck`, `head`, `leftEye`, `rightEye`, bilateral shoulder/arm/hand + 15 finger bones per hand including `thumbMetacarpal`, bilateral legs/feet/toes; optional `jaw`).
   - **Zero-Roll World-Aligned T-Pose:** Every deform bone is normalized in glTF Y-up `+Z`-forward space with `rotation = [0, 0, 0, 1]` and recomputed inverse bind matrices so `M'_i === M_i` losslessly. Any shared clip plays on any normalized humanoid with only `hips.position` height scaling.
   - **Procedural Twist Tier (+4 default, +8 optional):** `left/rightUpperArmTwist` and `left/rightLowerArmTwist` driven declaratively by `VRMC_node_constraint` (`roll`). Never keyframed in animation clips; weights synthesized deterministically in NumPy with `<= 4` bone weights per vertex.
   - **Secondary Physics (`VRMC_springBone`):** Hair, coats, capelets, ears, and tails use `VRMC_springBone` with sphere/capsule colliders (hard cap `<= 96` total skin joints).
   - **Rigid Attachment Sockets:** `Socket_*` nodes live outside `skin.joints` (zero skinning cost).
2. **PBR-First Runtime (No MToon):** `packages/avatar-face-runtime` provides a pure-TS `VRMC_node_constraint` + `VRMC_springBone` solver that runs both live (60 to 90 Hz WebGPU) and deterministically for timeline scrubbing.
3. **Strict Wire Contract:** Legacy `mixamorig:*` aliases are rejected in `avatar_motion_rig`.
