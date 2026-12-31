"""Offline Blender worker. All output paths come from the build command."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"))

from avatar_rig_kit.hair_card_gen import atlas_baker, build
from avatar_rig_kit.hair_card_gen.styles import STYLES

if __name__ == "__main__":
    stage, library, work, *styles = sys.argv[sys.argv.index("--") + 1 :]
    if stage == "atlas":
        atlas_baker.bake_strand_atlas(
            Path(work) / "atlas", atlas_baker.GROOM_PALETTE, size=2304, samples=16, seed=31603
        )
    elif stage in ("verify", "sweep"):
        from avatar_rig_kit._tooling import write_json
        from avatar_rig_kit.hair_card_gen.quality import verify_all

        report = verify_all(Path(library), Path(styles[0]), sweep=stage == "sweep")
        write_json(Path(work) / "grooms.json", report)
        print(f"Validated {len(report)} packed grooms")
    elif stage == "guides":
        build.native(Path(library), Path(work) / "guides", styles or STYLES, save_curves=True)
        if not styles or "hair_feathered_layers" in styles:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from feathered import finish

            finish(Path(library), Path(work) / "guides")
    else:
        raise ValueError(f"Unknown Blender worker stage {stage!r}")
