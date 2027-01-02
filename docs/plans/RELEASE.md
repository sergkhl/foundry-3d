<!-- Plan lifecycle RELEASE: cap at ~90 lines; group by shipping surface with prerequisites and live drain criteria; set to _None._ when settled. -->

# Pending Delivery & Live Verification

## `foundry-3d` GitHub `main` & Release Tags

- **SDK `v0.2.0` release (Shipped 2027-01-02):** Cut and verified on `origin` (`v0.2.0` -> `7b6a49855182`, parent `main` `a81a413f3962`), green on GitHub Actions CI (`run 53252107703`), and verified installable under `npm config get ignore-scripts` = `true`.

## Post-`v0.2.0` Feature Milestone (`procedural-scenes-and-webgpu-switching.md`)

- **Prerequisite:** `v0.2.0` tag published and verified (complete).
- **Next action:** Execute Waves 0 to 4 of [procedural-scenes-and-webgpu-switching.md](procedural-scenes-and-webgpu-switching.md) (`contracts/stage-shell*`, new public `python/scene_stage_kit`, `@foundry-3d/webgpu-kit/stage`, seamless PBR materials, and dual-tier archetypes) ahead of a subsequent `v0.3.0` tag.
