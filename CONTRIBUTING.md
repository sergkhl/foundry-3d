# Contributing to Foundry 3D

Contributions are welcome via issues and pull requests.

## Development Setup

- **TypeScript:** Node 26 LTS and `pnpm` 12.15+
- **Python:** Python 3.12+ and `uv`
- **Optional local tools** (skipped automatically in tests when absent): Blender
  5.3+ for rig/motion/bust baking, `toktx` (KTX-Software) for KTX2 compression,
  and `ffmpeg` (`libx264`) for MP4 visual QA capture.

```sh
pnpm install
uv sync --all-packages
pnpm contracts:check
pnpm -r run build && pnpm -r run typecheck && pnpm -r run test
uv run ruff check python && uv run pytest python -q
```

## Guidelines

- Keep contracts in `contracts/` aligned with both TypeScript and Python
  implementations and verify with `pnpm contracts:check`.
- Never commit binary media payloads, reference portraits, or private credentials.
- Add or update unit tests for behavioral changes and ensure tests pass cleanly on
  a fresh checkout without local binary caches.
