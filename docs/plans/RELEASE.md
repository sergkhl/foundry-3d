<!-- Plan lifecycle RELEASE: cap at ~90 lines; group by shipping surface with prerequisites and live drain criteria; set to _None._ when settled. -->

# Pending Delivery & Live Verification

## `foundry-3d` GitHub `main` & `v0.2.0` Release Tag

- **SDK `v0.2.0` release (Three.js `0.188.0`, single-version `1.0.0` contracts, modular avatars Waves 0 to 4, gait Phase A, `vramGate` planar-reflection accounting, browser-safe `./vram-gate` & `./safari-compile` subpath exports, and clean-checkout CI/test fixes):**
  - **Prerequisites:** Clean public `main` verified with `pnpm install --frozen-lockfile`, `pnpm contracts:check`, `pnpm -r run build`, `pnpm -r run typecheck`, `pnpm -r run test`, `pnpm test:perf`, `uv sync --all-packages`, `uv run ruff check python`, and `uv run pytest python -q` (zero failures on a fresh checkout without ignored binary caches).
  - **Next action:** Verify remote `main` matches local `main` and CI is green, then cut the immutable release tag with built `packages/*/dist/` via `node scripts/release-tag.mjs v0.2.0` and push `v0.2.0`.
  - **Drain criterion:** `v0.2.0` tag present on `origin` and verified importable with `npm config get ignore-scripts` = `true`.

## Post-`v0.2.0` Feature Milestone (`procedural-scenes-and-webgpu-switching.md`)

- **Prerequisite:** `v0.2.0` tag published and verified.
- **Next action:** Execute Waves 0 to 4 of [procedural-scenes-and-webgpu-switching.md](procedural-scenes-and-webgpu-switching.md) (`contracts/stage-shell*`, new public `python/scene_stage_kit`, `@foundry-3d/webgpu-kit/stage`, seamless PBR materials, and dual-tier archetypes) ahead of a subsequent `v0.3.0` tag.
