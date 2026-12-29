"""Unit tests for shared avatar_rig_kit._tooling helpers."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from avatar_rig_kit import _gnm_io, _portrait, asset_library, bust_baker
from avatar_rig_kit import _tooling as tooling


def test_study_clips_canonical_and_reused():
    expected = (
        "idle",
        "talk",
        "talk_ask",
        "explain",
        "listen_think",
        "nod",
        "shake_no",
        "think",
        "shrug",
        "surprised",
        "wave",
    )
    assert tooling.STUDY_CLIPS == expected
    assert len(tooling.STUDY_CLIPS) == 11
    assert bust_baker.STUDY_CLIPS is tooling.STUDY_CLIPS
    assert _gnm_io.CLIPS is tooling.STUDY_CLIPS


def test_portrait_helpers_share_the_asset_tools():
    assert _gnm_io.dump is tooling.write_json
    assert _gnm_io.sha is asset_library.compute_sha256
    assert _portrait.unit is tooling.unit and _portrait.smooth is tooling.smooth
    # A fitted profile has local start and stop positions for every vertex.
    ends = np.array([1.0, 0.0, 4.0])
    np.testing.assert_allclose(tooling.smooth([0.0, 1.0, 2.0], ends, 0.75), [0.84375, 0.15625, 0.0])
    pixels = np.array([2, 12, 30], dtype=np.uint8)
    np.testing.assert_allclose(tooling.smooth(8, 16, pixels), [0.0, 0.5, 1.0])
    np.testing.assert_allclose(tooling.smooth(16, np.full_like(pixels, 8), pixels), [1.0, 0.5, 0.0])
    with pytest.raises(ValueError, match="distinct"):
        tooling.smooth(np.array([0, 1, 4]), ends, 0.75)


def test_smooth_and_smoothstep_handle_scalars_arrays_and_inverted_edges():
    assert tooling.smoothstep is tooling.smooth
    # Scalar inputs return Python float and clamp cleanly.
    assert isinstance(tooling.smooth(0.0, 1.0, 0.5), float)
    assert tooling.smooth(0.0, 1.0, -0.5) == 0.0
    assert tooling.smooth(0.0, 1.0, 0.0) == 0.0
    assert tooling.smooth(0.0, 1.0, 0.5) == pytest.approx(0.5)
    assert tooling.smooth(0.0, 1.0, 1.0) == 1.0
    assert tooling.smooth(0.0, 1.0, 2.0) == 1.0
    # Inverted edges (edge0 > edge1) ramp down smoothly.
    assert tooling.smooth(2.0, 0.0, 2.0) == 0.0
    assert tooling.smooth(2.0, 0.0, 1.0) == pytest.approx(0.5)
    assert tooling.smooth(2.0, 0.0, 0.0) == 1.0
    # NumPy arrays of various shapes and dtypes.
    arr = np.array([-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 2.0], dtype=np.float32)
    out = tooling.smooth(0.0, 1.0, arr)
    assert isinstance(out, np.ndarray) and out.shape == arr.shape
    np.testing.assert_allclose(out, [0.0, 0.0, 0.15625, 0.5, 0.84375, 1.0, 1.0])
    grid = np.array([[0.0, 1.0], [2.0, 3.0]])
    np.testing.assert_allclose(tooling.smooth(1.0, 3.0, grid), [[0.0, 0.0], [0.5, 1.0]])
    with pytest.raises(ValueError, match="distinct"):
        tooling.smooth(1.0, 1.0, 1.0)


def test_find_blender_and_run_blender_script(tmp_path, monkeypatch):
    fake_blender = tmp_path / "Blender"
    fake_blender.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("BLENDER", str(fake_blender))
    assert tooling.find_blender() == fake_blender

    monkeypatch.delenv("BLENDER", raising=False)
    monkeypatch.setattr(tooling.shutil, "which", lambda _: None)
    monkeypatch.setattr(tooling, "DEFAULT_BLENDER", tmp_path / "missing-blender")
    with pytest.raises(FileNotFoundError, match="Blender"):
        tooling.find_blender()

    recorded = {}

    def fake_run(cmd, **kwargs):
        recorded["cmd"] = cmd
        recorded["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(tooling.subprocess, "run", fake_run)
    script = tmp_path / "job.py"
    script.write_text("pass\n", encoding="utf-8")
    proc = tooling.run_blender_script(
        script,
        ["stage", tmp_path],
        blender=fake_blender,
        cwd=tmp_path,
        env={"FOO": "bar"},
        threads=4,
        offline=True,
        capture_output=True,
    )
    assert proc.returncode == 0
    assert recorded["cmd"] == [
        str(fake_blender),
        "--background",
        "--threads",
        "4",
        "--factory-startup",
        "--disable-autoexec",
        "--offline-mode",
        "--python-exit-code",
        "1",
        "--python",
        str(script.resolve()),
        "--",
        "stage",
        str(tmp_path),
    ]
    assert recorded["kwargs"]["cwd"] == tmp_path
    assert recorded["kwargs"]["env"] == {"FOO": "bar"}

    with pytest.raises(ValueError, match="threads"):
        tooling.run_blender_script(script, blender=fake_blender, threads=0)

    def fail_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 2, stdout="out", stderr="boom")

    monkeypatch.setattr(tooling.subprocess, "run", fail_run)
    with pytest.raises(RuntimeError, match=r"(?s)job\.py failed \(exit 2\).*boom"):
        tooling.run_blender_script(script, blender=fake_blender, capture_output=True)


def test_find_toktx_and_run_toktx_rejects_uastc_hdr(tmp_path, monkeypatch):
    fake_toktx = tmp_path / "toktx"
    fake_toktx.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("TOKTX", str(fake_toktx))
    monkeypatch.setenv("TOKTX_OPTIONS", "--bad-ambient-flag")
    assert tooling.find_toktx() == fake_toktx

    called = False

    def fake_run(cmd, **kwargs):
        nonlocal called
        called = True
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(tooling.subprocess, "run", fake_run)
    out = tmp_path / "out.ktx2"
    src = tmp_path / "in.png"

    for bad_codec in ("UASTC_HDR", "uastc_hdr", "uastc-hdr", "astc_hdr", "bc7"):
        with pytest.raises(ValueError, match="UASTC_HDR|Unsupported KTX2 codec"):
            tooling.run_toktx(out, src, codec=bad_codec)
    for bad_extra in (("--uastc_hdr",), ("--encode", "uastc_hdr"), ("--encode=UASTC_HDR_4x4",)):
        with pytest.raises(ValueError, match="UASTC_HDR"):
            tooling.run_toktx(out, src, codec="uastc", extra_args=bad_extra)
    assert not called

    with pytest.raises(ValueError, match="OETF"):
        tooling.run_toktx(out, src, oetf="pq")
    with pytest.raises(ValueError, match="mutually exclusive"):
        tooling.run_toktx(out, src, genmipmap=True, mipmap=True)
    with pytest.raises(ValueError, match="at least one input"):
        tooling.run_toktx(out, [])

    seen = {}

    def capture_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["env"] = kwargs["env"]
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(tooling.subprocess, "run", capture_run)
    tooling.run_toktx(
        out,
        src,
        codec="etc1s",
        oetf="srgb",
        primaries="bt709",
        qlevel=180,
        clevel=2,
        threads=2,
    )
    assert seen["cmd"] == [
        str(fake_toktx),
        "--t2",
        "--encode",
        "etc1s",
        "--qlevel",
        "180",
        "--clevel",
        "2",
        "--genmipmap",
        "--assign_oetf",
        "srgb",
        "--assign_primaries",
        "bt709",
        "--threads",
        "2",
        str(out),
        str(src),
    ]
    assert "TOKTX_OPTIONS" not in seen["env"]

    monkeypatch.delenv("TOKTX", raising=False)
    monkeypatch.setattr(tooling.shutil, "which", lambda _: None)
    with pytest.raises(FileNotFoundError, match="toktx"):
        tooling.find_toktx()


def test_run_gltf_asset_pack_bridge(tmp_path, monkeypatch):
    fake_cli = tmp_path / "cli.ts"
    fake_cli.write_text("// cli\n", encoding="utf-8")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"ok": True, "bytes": 42}), stderr="")

    monkeypatch.setattr(tooling.subprocess, "run", fake_run)
    result = tooling.run_gltf_asset_pack(
        "verify",
        tmp_path / "a.glb",
        "--max-size",
        2048,
        tmpdir=tmp_path,
        cli=fake_cli,
    )
    assert result == {"ok": True, "bytes": 42}
    assert seen["cmd"] == ["node", str(fake_cli), "verify", str(tmp_path / "a.glb"), "--max-size", "2048", "--json"]
    assert seen["kwargs"]["env"]["TMPDIR"] == str(tmp_path)

    def fail_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="budget exceeded")

    monkeypatch.setattr(tooling.subprocess, "run", fail_run)
    with pytest.raises(ValueError, match="budget exceeded"):
        tooling.run_gltf_asset_pack("verify", tmp_path / "a.glb", cli=fake_cli)

    with pytest.raises(FileNotFoundError, match="gltf-asset-pack"):
        tooling.run_gltf_asset_pack("verify", cli=Path(tmp_path / "absent.ts"))


def test_read_glb_chunks_and_ktx_helpers(tmp_path, monkeypatch):
    from avatar_rig_kit._gltf import Document, read_glb_chunks, write_glb_chunks

    doc = Document()
    doc.data["nodes"].append({"name": "root"})
    doc.add([[0.0, 1.0, 2.0]], "VEC3")
    glb_path = tmp_path / "sample.glb"
    doc.write(glb_path)

    parsed_path, bin_path = read_glb_chunks(glb_path)
    parsed_bytes, bin_bytes = read_glb_chunks(glb_path.read_bytes())
    assert parsed_path == parsed_bytes
    assert bin_path == bin_bytes
    assert parsed_path["nodes"][0]["name"] == "root"

    parsed_path["extras"] = {"assetId": "protagonist-human"}
    rewritten = tmp_path / "rewritten.glb"
    write_glb_chunks(rewritten, parsed_path, bin_path)
    rt_data, rt_bin = read_glb_chunks(rewritten)
    assert rt_data == parsed_path
    assert rt_bin == bin_path

    with pytest.raises(ValueError, match="Invalid GLB"):
        read_glb_chunks(b"not-a-glb-payload")

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(tooling.subprocess, "run", fake_run)
    tooling.ktx_validate(b"ktx-bytes")
    tooling.ktx_validate(tmp_path / "a.ktx2", gltf_basisu=False, warnings_as_errors=False)
    tooling.ktx_extract_rgba8_file(tmp_path / "a.ktx2", tmp_path / "a.png", level=2)
    assert calls[0][0] == ["ktx", "validate", "--gltf-basisu", "--warnings-as-errors", "--stdin"]
    assert calls[0][1]["input"] == b"ktx-bytes"
    assert calls[1][0] == ["ktx", "validate", str(tmp_path / "a.ktx2")]
    assert calls[2][0] == [
        "ktx",
        "extract",
        "--transcode",
        "rgba8",
        "--level",
        "2",
        str(tmp_path / "a.ktx2"),
        str(tmp_path / "a.png"),
    ]

