# Foundry Shared Assets

`catalog.json` is the lookup table for base rigs, wearables, and tutor busts. Each `<category>/<asset-id>/manifest.json` mirrors its catalog entry. Paths in both files are relative to the library root. Git tracks only catalog metadata, manifests, notices, and authoring JSON/TOML configuration; binary payloads (`.glb`, `.bin`, `.ktx2`, `.npz`, `.png`, `.jpg`, `.blend`) stay in your local cache.

## Find and Verify a Cache

Set `FOUNDRY_ASSETS_DIR` to a local cache containing `catalog.json` and the matching relative payloads, or use the default `foundry-3d/assets-library/`. An explicit `assets_dir` argument takes priority.

```sh
uv run python -m avatar_rig_kit.sync_shared_assets --verify-only
```

```python
from avatar_rig_kit import resolve_asset_file, verify_catalog

hero = resolve_asset_file("protagonist-human-v1", "runtime_glb", tier="desktop")
report = verify_catalog(include_optional=True)
assert report["ok"], report["issues"]
```

Pass `tier` whenever a role has multiple variants (`desktop`, `mobile`, `shared`, `source`). Resolution verifies byte length and SHA-256 digests before returning a path.

## Catalog Layout

| Directory | Contents |
| --- | --- |
| `bases/protagonist-human-v1/` | Protagonist split-head VRM-Core rig, linear-luma tint masks, rest pose, face config, and locomotion clips. |
| `bases/neko-scholar-v1/` | Companion split-head VRM-Core rig and locomotion clips. |
| `wearables/explorer-tech-jacket-v1/` | Fitted jacket GLBs, `.cage.bin` barycentric transfer cages, delete groups, and linear-UASTC tint masks. |
| `wearables/forehead-goggles-v1/` | Rigid `Socket_Head` goggles with universal and per-hairstyle fits. |
| `wearables/protagonist-hair-v1/` | Four sculpted single-mesh hairstyles with KTX2 maps and `VRMC_springBone` physics. |
| `tutors/` | Talking-head tutor bust manifests (`neko-scholar-bust-v1`, `stylized-human-bust-v1`, `realistic-female-v1`). See [tutors/README.md](tutors/README.md). |

## Privacy Boundary

Everything under `tutors/*/reference/` is strictly local-only input (photos, videos, crops, landmarks, fitting caches, and diagnostic sheets). Never commit reference directories or upload them to remote services.
