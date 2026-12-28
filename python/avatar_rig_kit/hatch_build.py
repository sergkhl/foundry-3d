"""Ship the workspace contracts in both source and wheel distributions."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class ContractHook(BuildHookInterface):
    def initialize(self, version, build_data):
        root = Path(self.root)
        for name in ("arkit52.json", "humanoid-rig-v1.schema.json"):
            dest = Path("avatar_rig_kit", "contracts", name)
            if not (root / dest).is_file():  # A source distribution already contains both files.
                build_data["force_include"][str(root.parents[1] / "contracts" / name)] = str(dest)
