"""Independent checks on the shared Head detail charts and the resident mip tail."""

import importlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit import compute_sha256, verify_linear_uastc_tint_mask
from avatar_rig_kit.asset_library import resolve_asset_file

LIBRARY = tools.FOUNDRY_ROOT / "assets-library"
BASES = ("protagonist-human", "protagonist-masculine", "protagonist-feminine")
SHARED = LIBRARY / "bases" / BASES[0]
KEYS = ("cosmetic_decal", "micro_pore", "wrinkle")
BOXES = {
    "brow_scar": [0.55, 0.22, 0.72, 0.36],
    "cheek_scar": [0.24, 0.43, 0.42, 0.56],
    "nose_bridge_band": [0.42, 0.36, 0.58, 0.44],
}


@pytest.fixture
def realism(monkeypatch):
    monkeypatch.syspath_prepend(str(tools.FOUNDRY_ROOT / "scripts/protagonist"))
    return importlib.import_module("realism")


@pytest.fixture(scope="module")
def delivery():
    if not (SHARED / "protagonist_hero_desktop.glb").exists():
        pytest.skip("No base meshes in this metadata-only checkout")
    if not shutil.which("ktx"):
        pytest.skip("KTX-Software is needed for decoding the release")


def test_shared_head_roles():
    catalog = json.loads((LIBRARY / "catalog.json").read_text())["assets"]
    for base in BASES:
        entry = json.loads((LIBRARY / "bases" / base / "manifest.json").read_text())
        assert entry == catalog[base]
        meta = entry["metadata"]["skinDetails"]
        assert meta["markBoxes"] == BOXES
        assert meta["markUVOffset"] == [0, 44 / 512]
        assert meta["wrinkleChannels"] == ["forehead", "glabella", "crowsFeet", "nasolabial"]
        for key in KEYS:
            role = key + "_ktx2"
            (record,) = [f for f in entry["files"] if f["role"] == role]
            expected = SHARED / f"head_{key}.ktx2"
            assert LIBRARY / record["path"] == expected and record["tier"] == "shared"
            assert meta["firstResidentMip"][role] == int(key == "cosmetic_decal")
            if expected.exists():
                assert record["sizeBytes"] == expected.stat().st_size
                assert record["sha256"] == compute_sha256(expected)
                assert resolve_asset_file(base, role, assets_dir=LIBRARY, tier="shared") == expected


def test_regenerating_legacy_landmarks_keeps_the_registered_cap(delivery, realism, tmp_path):
    landmarks = importlib.import_module("landmarks")
    doc = json.loads((SHARED / "landmarks.json").read_text())
    landmarks.preserve_groom_grid(tmp_path, doc, SHARED)
    assert (tmp_path / "Scalp.glb").read_bytes() == (SHARED / "protagonist_scalp_cap.glb").read_bytes()
    with np.load(tmp_path / "GroomGrid.npz") as grid:
        assert grid["vertices"].shape == (57**2, 3)
        assert len(grid["triangles"]) == 2 * 56**2
        assert len(np.unique(grid["uv"], axis=0)) == doc["scalpVertexCount"]


def test_mask_channels_are_independent(realism):
    # Sample pixel centres in glTF orientation with no V flip in the test.
    masks = realism.cosmetics()
    assert masks.shape == (512, 512, 4)
    assert 0 <= masks.min() and masks.max() <= 1.000001
    assert masks[250, 256, 0] > 0.98
    assert masks[134, 187, 1] == masks[134, 325, 1] == 0
    assert masks[118:127, 176:202, 1].max() > 0.70
    assert masks[171:205, 156:202, 2].max() > 0.58
    assert 0.13 < masks[180:198, 325:346, 2].mean() < 0.40
    y, x = np.indices(masks.shape[:2])
    u, v = (x + 0.5) / 512, (y + 0.5) / 512
    alpha = masks[:, :, 3]
    counts = np.zeros_like(alpha)
    for x0, y0, x1, y1 in BOXES.values():
        in_box = (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
        counts += in_box
        assert (alpha[in_box] > 0.40).sum() > 75
        assert (alpha[in_box] > 0.85).any()
    assert np.all(counts[alpha > 0.01] == 1)
    assert not alpha[counts == 0].any()


def test_crease_order_and_periodic_pore_tile(realism):
    tile = realism.pores()
    assert tile.shape == (128, 128, 4)
    np.testing.assert_allclose(tile[:, :, :2].mean(axis=(0, 1)), 128 / 255, atol=0.002)
    assert 0.82 <= tile[:, :, 2].min() < 0.91 and tile[:, :, 2].max() > 0.99
    assert tile[:, :, 3].std() > 0.08
    # Every wrap is a normal finite difference on the same torus.
    for axis in (0, 1):
        seam = np.abs(tile.take(0, axis) - tile.take(-1, axis)).mean(0)
        interior = np.abs(np.diff(tile, axis=axis)).mean((0, 1))
        assert (seam < 1.5 * interior).all()
    creases = realism.wrinkles()
    assert creases.shape == tile.shape
    for channel, (x0, y0, x1, y1) in enumerate(
        ((50, 14, 77, 22), (60, 23, 68, 30), (90, 30, 97, 38), (71, 51, 81, 62))
    ):
        peak = creases[y0:y1, x0:x1].max((0, 1))
        assert peak[channel] > 0.35 and peak.argmax() == channel


def test_ktx2_residency_is_real_and_lossless(delivery, realism, tmp_path: Path):
    report = realism.verify_maps(SHARED)
    assert report["cosmetic_decal"]["fileBytes"] < 100 * 1024
    assert sum(r["residentBytes"] for r in report.values()) == 131152 < 150 * 1024
    assert sum(r["fullMipBytes"] for r in report.values()) == 393296
    source = SHARED / "head_cosmetic_decal.ktx2"
    staged = tmp_path / source.name
    staged.write_bytes(realism.resident_decal(source))
    assert verify_linear_uastc_tint_mask(staged)["dimensions"] == [256, 256]
    for level in range(9):
        assert tools.ktx_extract_raw_level(staged, level) == tools.ktx_extract_raw_level(source, level + 1)
    for key in KEYS[1:]:
        with pytest.raises(ValueError):
            realism.resident_decal(SHARED / f"head_{key}.ktx2")
    for base in BASES:
        for tier in ("desktop", "mobile"):
            path = resolve_asset_file(base, "head_tint_ktx2", assets_dir=LIBRARY, tier=tier)
            values = np.frombuffer(tools.ktx_extract_raw_level(path, 0), np.uint8)
            assert not values[3::4].any()
