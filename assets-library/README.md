# Foundry Shared Assets

`catalog.json` is the lookup table for base rigs, wearables, and tutor busts. Each `<category>/<asset-id>/manifest.json` mirrors its catalog entry. Paths in both files are relative to the library root. Git tracks only catalog metadata, manifests, notices, and authoring JSON/TOML configuration; binary payloads (`.glb`, `.bin`, `.ktx2`, `.npz`, `.png`, `.jpg`, `.blend`) stay in your local cache.

## Find and Verify a Cache

Set `FOUNDRY_ASSETS_DIR` to a local cache containing `catalog.json` and the matching relative payloads, or use the default `foundry-3d/assets-library/`. An explicit `assets_dir` argument takes priority.

```sh
uv run python -m avatar_rig_kit.sync_shared_assets --verify-only
```

```python
from avatar_rig_kit import resolve_asset_file, verify_catalog

hero = resolve_asset_file("protagonist-masculine", "runtime_glb", tier="desktop")
report = verify_catalog(include_optional=True)
assert report["ok"], report["issues"]
```

Pass `tier` whenever a role has multiple variants (`desktop`, `mobile`, `shared`, `source`). Resolution verifies byte length and SHA-256 digests before returning a path.

## Catalog Layout

| Directory | Contents |
| --- | --- |
| `bases/protagonist-masculine/` | Canonical masculine split-head VRM-Core rig, 19-trait F3DT basis, rest pose, face config, and locomotion clips. |
| `bases/protagonist-feminine/` | Canonical feminine split-head VRM-Core rig, 19-trait F3DT basis, rest pose, face config, and locomotion clips. |
| `bases/neko-scholar/` | Companion split-head VRM-Core rig and locomotion clips. |
| `bases/shared/` | Shared realistic head maps (`head_micro_pore.ktx2`, `head_wrinkle.ktx2`, `head_cosmetic_decal.ktx2`). |
| `wearables/` | Unisex modular wardrobe (`explorer-boots`, `explorer-ceramic-suit`, `explorer-field-pants`, `explorer-helmet`, `explorer-survey-cloak`, `explorer-tech-jacket`, `explorer-tshirt`, `forehead-goggles`, `protagonist-hair`) with per-base `.cage.bin` transfer cages, `.delete.json` masks, and linear-UASTC tint masks. |
| `tutors/` | Talking-head tutor bust manifests (`neko-scholar-bust`, `stylized-human-bust`, `realistic-female`). See [tutors/README.md](tutors/README.md). |

## Privacy Boundary

Everything under `tutors/*/reference/` is strictly local-only input (photos, videos, crops, landmarks, fitting caches, and diagnostic sheets). Never commit reference directories or upload them to remote services.
