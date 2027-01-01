"""Contract, texture and Blender 5.3.1 regression tests for the shared face kit."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from avatar_rig_kit import face3d_clean as clean
from avatar_rig_kit import face_rig3d as rig
from avatar_rig_kit import resolve_asset_file
from avatar_rig_kit._face3d import ARKIT_NAMES, MODES, normalize_config
from avatar_rig_kit._face3d_split import split_budget
from avatar_rig_kit._tooling import find_blender, run_blender_script
from avatar_rig_kit.face3d_qa import verify_glb

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(rig.__file__).parent
_FIXTURES_ENV = (os.environ.get("FOUNDRY_FACE3D_FIXTURES_DIR") or "").strip()
FIXTURES = (
    Path(_FIXTURES_ENV).expanduser().resolve() if _FIXTURES_ENV else ROOT / ".local/face3d-fixtures"
)
SCHOLAR = FIXTURES / "assets/neko-scholar"


@pytest.fixture
def local_dir():
    with tempfile.TemporaryDirectory() as folder:
        yield Path(folder)


def _blender(script, *args, success=True):
    try:
        blender = find_blender()
    except FileNotFoundError:
        pytest.skip("Local Blender 5.3.1 is unavailable")
    with tempfile.TemporaryDirectory() as folder:
        return _run_blender(Path(folder), blender, script, args, success)


def _run_blender(work, blender, script, args, success):
    env = os.environ.copy()
    for key, folder in {
        "TMPDIR": "tmp",
        "TEMP": "tmp",
        "TMP": "tmp",
        "BLENDER_USER_RESOURCES": "blender",
        "BLENDER_USER_CONFIG": "blender/config",
        "BLENDER_USER_SCRIPTS": "blender/scripts",
        "BLENDER_USER_DATAFILES": "blender/datafiles",
        "BLENDER_USER_EXTENSIONS": "blender/extensions",
        "BLENDER_USER_CACHE": "cache/blender",
        "XDG_CACHE_HOME": "cache",
    }.items():
        path = work / folder
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        result = run_blender_script(
            script,
            args,
            blender=blender,
            cwd=ROOT,
            env=env,
            capture_output=True,
            timeout=180,
        )
        output = result.stdout + result.stderr
        ok = True
    except RuntimeError as exc:
        output = str(exc)
        ok = False
    assert "Blender 5.3.1" in output, output
    assert ok == success, output
    return output


def _asset(path):
    if path.parent == SCHOLAR:
        role = path.name.replace(".", "_").replace("-", "_")
        try:
            return resolve_asset_file("neko-scholar", role, legacy_fallback=path)
        except (FileNotFoundError, KeyError):
            pytest.skip(f"Local character fixture missing: {path.name} (set FOUNDRY_FACE3D_FIXTURES_DIR)")
    if not path.is_file():
        pytest.skip(f"Local character fixture missing: {path} (set FOUNDRY_FACE3D_FIXTURES_DIR)")
    return path


def test_protagonist_face3d_toml():
    path = ROOT / "assets-library/bases/protagonist-masculine/face3d.toml"
    cfg = rig.load_config(path)
    assert cfg == clean.load_config(path)
    assert cfg["version"] == 2
    assert cfg["rig"] == {key: choices[0] for key, choices in MODES.items()}
    assert cfg["clean"]["defect_inpaint"] and not cfg["clean"]["stylized_porcelain_flatten"]


def test_v2_toml_and_legacy_rejections(local_dir):
    path = local_dir / "face3d.toml"
    path.write_text("""version=2
[rig]
eye_mode="spherical_eyeball"
lash_mode="sculpted_rim"
lip_seam="sealed_recess"
brow_mode="surface_skin"
shader_mode="stylized-pbr"
[clean]
defect_inpaint=true
stylized_porcelain_flatten=false
""")
    cfg = rig.load_config(path)
    assert cfg["rig"] == {key: choices[0] for key, choices in MODES.items()}
    assert cfg["head"]["bone"] == "head"
    assert cfg["clean"]["defect_inpaint"]
    assert not cfg["clean"]["stylized_porcelain_flatten"]
    assert not normalize_config({"version": 2})["clean"]["stylized_porcelain_flatten"]
    cfg = normalize_config(
        {"version": 2, "clean": {"defect_inpaint": False, "stylized_porcelain_flatten": True}}
    )
    assert not cfg["clean"]["defect_inpaint"] and cfg["clean"]["stylized_porcelain_flatten"]
    assert (
        len(ARKIT_NAMES) == 52
        and list(ARKIT_NAMES) == json.loads((ROOT / "contracts/arkit52.json").read_text())["channels"]
    )
    with pytest.raises(ValueError, match="Expected 2"):
        normalize_config({"version": 1})
    with pytest.raises(ValueError, match="lining"):
        normalize_config({"version": 2, "lining": {}})
    for key, legacy in (
        ("eye_mode", "disc_slide"),
        ("lash_mode", "ribbon"),
        ("lip_seam", "parted_roll"),
        ("brow_mode", "floating_ribbon"),
    ):
        with pytest.raises(ValueError, match=key):
            normalize_config({"version": 2, "rig": {key: legacy}})


@pytest.mark.parametrize("key", list(MODES))
def test_bad_mode(key):
    with pytest.raises(ValueError, match=key):
        normalize_config({"version": 2, "rig": {key: "invalid"}})


@pytest.mark.parametrize("flag", ["defect_inpaint", "stylized_porcelain_flatten"])
def test_reject_string_booleans(flag):
    with pytest.raises(ValueError, match=flag):
        normalize_config({"clean": {flag: "false"}})


def test_repair_keeps_skin_gradients():
    y, x = np.indices((37, 45), dtype=np.uint8)
    rgb = np.dstack((150 + x, 120 + y, 95 + x))
    nrm = np.dstack((104 + x, 108 + y, np.full_like(x, 252)))
    rgh, mtl = 92 + x + y, np.zeros_like(y)
    maps = (rgb, nrm, rgh, mtl)
    expected = tuple(a.copy() for a in maps)
    domain = x > 5
    mask = (x >= 16) & (x <= 21) & (y >= 14) & (y <= 18)
    for a in maps:
        a[mask] = 0
    mtl[mask] = 255
    clean.defect_inpaint(*maps, mask | ~domain, domain)
    for actual, reference in zip(maps, expected, strict=True):
        assert np.array_equal(actual[~mask], reference[~mask])
        assert np.max(abs(actual[mask].astype(int) - reference[mask])) <= 1
    clean.stylized_porcelain_flatten(nrm, rgh, mtl, domain, {"skin_roughness": 0.8})
    assert np.all(nrm[domain] == [128, 128, 255]) and np.all(rgh[domain] == 204) and not mtl.any()
    assert np.array_equal(nrm[~domain], expected[1][~domain])
    assert np.array_equal(rgh[~domain], expected[2][~domain])


def test_spherical_gaze_rotates_without_shear():
    center = np.array([42.0, -140.0, 1360.0])
    points = center + np.array([[0, -14, 0], [3, -12, 2], [5, -9, 7], [-6, -11, 4]])
    for yaw, pitch, axis in [(25.0, 0.0, 0), (0.0, -17.0, 2)]:
        shifted = rig.spherical_gaze(points, center, yaw, pitch)
        assert np.sign(shifted[0, axis] - center[axis]) == np.sign(yaw + pitch)
        assert np.allclose(np.linalg.norm(shifted - center, axis=1), np.linalg.norm(points - center, axis=1))
        assert np.allclose(
            np.linalg.norm(shifted - shifted[0], axis=1), np.linalg.norm(points - points[0], axis=1)
        )


def test_budget_and_missing_body():
    assert split_budget(7000, 52, 0)["head_morph_vram_bytes"] == 7000 * 52 * 16
    assert split_budget(7000, 52, 0)["passed"]
    assert not split_budget(7001, 52, 0)["passed"]
    assert not split_budget(7000, 52, 1)["passed"]
    assert not split_budget(7000, 51, 0)["passed"]
    assert not verify_glb(_asset(SCHOLAR / "rig.glb"), check_split_head=True)["passed"]


def test_blender_semantic_ink_and_posed_neck():
    log = _blender(Path(__file__).with_name("_blender_face3d.py"))
    stats = json.loads(log.split("FACE_FIXTURES ", 1)[1].splitlines()[0])
    counts = stats["ink"]
    assert counts["eye"] > 500 and counts["teeth"] > 400 and counts["tongue"] > 400
    assert all(counts[part] > 0 for part in ("jaw", "hair", "body"))
    assert stats["split"]["seam"] == stats["raised_cut"]["seam"] == 24
    assert stats["raised_cut"]["head"] < stats["split"]["head"]


@pytest.mark.parametrize("precheck", [True, False])
def test_scholar_qa_cli(precheck, local_dir):
    asset = _asset(SCHOLAR / ("rig-body.blend" if precheck else "rig.blend"))
    args = (
        ["--precheck"]
        if precheck
        else ["--base", _asset(SCHOLAR / "rig-body.blend"), "--glb", _asset(SCHOLAR / "rig.glb")]
    )
    output = _blender(PACKAGE / "face3d_qa.py", "--blend", asset, "--out", local_dir, "--no-render", *args)
    report = json.loads((local_dir / ("precheck.json" if precheck else "checks.json")).read_text())
    count = 4 if precheck else 12
    assert report["all_passed"] and sum(report["checks"].values()) == len(report["checks"]) == count
    assert report["blend"] == str(asset)
    assert f"{count}/{count}" in output


@pytest.mark.parametrize("smooth", [True, False], ids=["smooth", "over-budget-flat-faces"])
def test_v2_vrm_eye_bones_and_spherical_gaze(local_dir, smooth):
    src = _asset(FIXTURES / "cast/neko-scholar/face3d.toml").read_text()
    config = local_dir / "face3d.toml"
    options = """version = 2
[rig]
eye_mode = "spherical_eyeball"
lash_mode = "sculpted_rim"
lip_seam = "sealed_recess"
brow_mode = "surface_skin"
shader_mode = "stylized-pbr"
"""
    src = src.replace(
        "[parts]",
        """[parts]
eyeball = {group="EyeGlobe{side}", pair=true}
nostril = {group="SocketNostril"}""",
    )
    src = src.replace("[eye]", "[eye]\npivot_mm=[45.7,-166.0,1373.3]\nradius_mm=16.0")
    src = src.replace("[clean]", "[clean]\nstylized_porcelain_flatten=false\ndefect_inpaint=true")
    config.write_text(options + src)
    log = _blender(
        Path(__file__).with_name("_blender_face3d.py"),
        _asset(SCHOLAR / "rig-body.blend"),
        config,
        local_dir,
        "smooth" if smooth else "flat",
        success=smooth,
    )
    if not smooth:
        assert "exceeds budget after UV/normal splits" in log
        assert not (local_dir / "rig.glb").exists() and not (local_dir / "rig.blend").exists()
        return
    stats = json.loads(log.split("FACE_FIXTURES ", 1)[1].splitlines()[0])
    assert stats["eye_mask"] >= stats["vrm_eye_vertices"] > 1000
    _blender(
        PACKAGE / "face3d_qa.py",
        "--blend",
        local_dir / "rig.blend",
        "--out",
        local_dir,
        "--config",
        config,
        "--no-render",
        "--check-split-head",
    )
    report = json.loads((local_dir / "checks.json").read_text())
    assert report["all_passed"] and report["metrics"]["skeleton"] == "vrm-core"
    assert report["metrics"]["glb"]["skeleton"] == "vrm-core"
    assert report["metrics"]["bone_count"] == 54


def test_qa_rejects_unsplit_without_losing_report(local_dir):
    log = _blender(
        PACKAGE / "face3d_qa.py",
        "--blend",
        _asset(SCHOLAR / "rig.blend"),
        "--out",
        local_dir,
        "--check-split-head",
        "--no-render",
        success=False,
    )
    report = json.loads((local_dir / "checks.json").read_text())
    assert "QA_SUMMARY" in log and not report["all_passed"]
    assert not report["checks"]["split_head_budget"]
    assert report["metrics"]["glb"]["reason"] == "Expected a split Head and Body"


def test_stylized_pbr_detects_local_defects_without_a_porcelain_palette():
    from types import SimpleNamespace

    cfg = normalize_config(
        {
            "version": 2,
            "rig": {"shader_mode": "stylized-pbr"},
            "clean": {"defect_dilate_px": 0, "glasses_band_mm": 1.0},
        }
    )
    # A dark skin tone, broad normal gradient and satin roughness are valid.
    y, x = np.indices((45, 50))
    xyz = np.stack((x, np.full_like(x, -175), 1350 + y), axis=-1).astype(np.float32)
    rgb = np.full_like(xyz, [105, 73, 64], dtype=np.uint8)
    normal = np.dstack((95 + x, 110 + y, np.full_like(x, 251))).astype(np.uint8)
    rough = (85 + x).astype(np.uint8)
    metal = np.zeros_like(rough)
    face = SimpleNamespace(cfg=cfg, mid=0.0, glasses={0}, src=xyz[10, 10].reshape(1, 3))
    editable = np.ones_like(rough, dtype=bool)
    mask, _ = clean._defects(face, rgb, normal, rough, metal, xyz, editable)
    assert not mask.any()
    rgb[10, 10] = [36, 25, 18]
    normal[20, 25] = [230, 110, 190]
    rough[30, 30] = 10
    normal[22, 22] = [255, 20, 124]
    editable[22, 22] = False
    mask, stats = clean._defects(face, rgb, normal, rough, metal, xyz, editable)
    assert set(zip(*np.nonzero(mask), strict=True)) == {(10, 10), (20, 25), (30, 30)}
    assert stats["sig_glasses_texels"] == stats["sig_rough_bleed_texels"] == stats["sig_normal_texels"] == 1


def test_unversioned_new_controls_are_idempotent():
    original = {"eye": {"eye_mode": "spherical_eyeball"}, "shading": {"shader_mode": "stylized-pbr"}}
    cfg = normalize_config(original)
    assert cfg["version"] == 2 and not cfg["clean"]["stylized_porcelain_flatten"]
    assert cfg["rig"]["eye_mode"] == "spherical_eyeball"
    assert cfg["rig"]["shader_mode"] == "stylized-pbr"
    assert normalize_config(cfg) == cfg
    assert "rig" not in original and "clean" not in original
    with pytest.raises(ValueError, match="Conflicting shader_mode"):
        normalize_config({**original, "rig": {"shader_mode": "cel"}})


def test_v2_scan_keeps_normal_and_roughness_detail(local_dir):
    raw = _asset(FIXTURES / "art/raw/neko-scholar/base-raw/rig-raw.blend")
    source = _asset(FIXTURES / "cast/neko-scholar/face3d.toml").read_text()
    config = local_dir / "face3d.toml"
    # Retain the old flatten_normal=true flag to exercise v2 precedence.
    config.write_text(
        'version = 2\n[rig]\nshader_mode = "stylized-pbr"\n'
        + source.replace("[clean]", "[clean]\ndefect_inpaint=true\nstylized_porcelain_flatten=false")
    )
    blend = local_dir / "rig-body.blend"
    log = _blender(PACKAGE / "face3d_clean.py", "--input", raw, "--config", config, "--out-blend", blend)
    summary = json.loads(log.split("CLEAN_SUMMARY ", 1)[1].splitlines()[0])
    assert summary["defect_inpaint"] and not summary["stylized_porcelain_flatten"]
    assert 0 < summary["defect_texels"] < summary["skin_texels"] // 2
    assert summary["flatten_texels"] == 0 and summary["sclera_texels"] > 0
    for signal in ("sig_glasses_texels", "sig_normal_texels", "sig_rough_bleed_texels"):
        assert summary[signal] > 0
    # Omit --config here. The cleanup result carries the finish used for QA.
    _blender(PACKAGE / "face3d_qa.py", "--precheck", "--blend", blend, "--out", local_dir, "--no-render")
    report = json.loads((local_dir / "precheck.json").read_text())
    assert report["all_passed"] and report["passed"] == 4
    assert report["checks"]["valid_tangent_normals"] and report["checks"]["skin_roughness_in_range"]
    assert report["metrics"]["normal_dev_p90"] > 3
    assert report["metrics"]["roughness_span_90"] > 0.5


def test_qa_reports_truncated_glb(local_dir):
    broken = local_dir / "truncated.glb"
    broken.write_bytes(b"glTF")
    report = verify_glb(broken)
    assert report["present"] and not report["passed"] and report["reason"]


def test_blender_packed_orm_and_independent_cleanup_switches(local_dir):
    log = _blender(Path(__file__).with_name("_blender_face3d.py"), "atlas", local_dir)
    assert json.loads(log.split("FACE_FIXTURES ", 1)[1].splitlines()[0]) == {"combinations": 4}
