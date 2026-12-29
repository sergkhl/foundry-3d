"""Straight-alpha CPU tests and an isolated native Cycles smoke test."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from avatar_rig_kit.hair_card_gen.atlas_baker import coverage_preserving_mipmaps, strand_maps
from PIL import Image


def columns(width, lane):
    return ((2 * np.arange(width) + 1) * 6) // (2 * width) == lane


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
@pytest.mark.parametrize("cutoff", [0.25, 0.5])
def test_uneven_lanes_preserve_sparse_fibers_through_mip_six(dtype, cutoff):
    # Deliberately odd rows and lane widths. Leave one lane entirely empty.
    source = np.zeros((181, 389, 4), dtype=dtype)
    one = 255 if dtype == np.uint8 else 1
    for lane in range(6):
        x = np.flatnonzero(columns(source.shape[1], lane))
        source[:, x, :3] = one * (lane % 2)
        if lane != 2:
            source[:, x[:: 2**lane], 3] = one
    source[:, columns(source.shape[1], 5), 3] = 0
    source[-1, -1, 3] = one
    original = source.copy()
    mips = coverage_preserving_mipmaps(source, lanes=6, cutoff=cutoff)
    assert len(mips) == 7
    for level, mip in enumerate(mips):
        assert mip.dtype == dtype
        assert mip.shape == (181 >> level, 389 >> level, 4)
        for lane in range(6):
            base = original[:, columns(389, lane), 3]
            strip = mip[:, columns(mip.shape[1], lane)]
            hits = np.count_nonzero(base >= cutoff * one)
            target = max(1, round(hits * strip[..., 3].size / base.size)) if hits else 0
            assert np.count_nonzero(strip[..., 3] >= cutoff * one) == target
            np.testing.assert_allclose(strip[..., :3], one * (lane % 2))
    np.testing.assert_array_equal(source, original)


def test_equal_footprints_split_deterministically_and_keep_straight_linear_color():
    source = np.zeros((64, 128, 4), dtype=np.float32)
    source[:, ::2] = [1, 0.4, 0, 0]
    source[:, 1::2] = [0, 0.6, 1, 1]
    chain = coverage_preserving_mipmaps(source, levels=None)
    assert len(chain) == 8 and chain[-1].shape == (1, 1, 4)
    again = coverage_preserving_mipmaps(source, levels=None)
    for actual, repeated in zip(chain[1:], again[1:], strict=True):
        np.testing.assert_array_equal(actual, repeated)
        np.testing.assert_allclose(actual[..., :3], 0.5)
        assert np.count_nonzero(actual[..., 3] >= 0.25) == max(1, actual[..., 3].size // 2)


def test_byte_rounding_and_tail_do_not_invent_or_drop_hits():
    # A box average of 63.5 rounds up across the 0.25 cutoff in UNORM8.
    a = np.zeros((1, 8, 4), dtype=np.uint8)
    a[0, :, 3] = [63, 64, 65, 63, 0, 0, 0, 0]
    chain = coverage_preserving_mipmaps(a, levels=None)
    assert [np.count_nonzero(m[..., 3] >= 64) for m in chain] == [2, 1, 1, 1]
    a[0, :, 3] = 0
    a[0, -1, 3] = 255
    for mip in coverage_preserving_mipmaps(a, lanes=6, levels=None):
        assert np.count_nonzero(mip[..., 3] >= 64) == 1


def test_no_coverage_correction_for_unused_or_opaque_texels():
    rgba = np.full((3, 11, 4), [73, 118, 216, 0], dtype=np.uint8)
    for alpha in (0, 24, 255):
        rgba[..., 3] = alpha
        for mip in coverage_preserving_mipmaps(rgba):
            np.testing.assert_array_equal(mip, np.broadcast_to(rgba[0, 0], mip.shape))
    assert len(coverage_preserving_mipmaps(rgba, levels=0)) == 1


def test_invalid_inputs_rejected_without_guessing_the_alpha_encoding():
    base = np.zeros((4, 4, 4), dtype=float)
    for options in ({"cutoff": 0}, {"cutoff": 1.1}, {"levels": -1}, {"lanes": 0}, {"lanes": 5}):
        with pytest.raises(ValueError):
            coverage_preserving_mipmaps(base, **options)
    for invalid in (base[:0], base[..., :3], base.astype(np.int32), base + np.nan, base + 255):
        with pytest.raises(ValueError):
            coverage_preserving_mipmaps(invalid)


def test_three_pass_pack_keeps_transparent_gutters_and_linear_data(tmp_path):
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    for lane in range(6):
        x = np.flatnonzero(columns(64, lane))[4]
        image[::2, x] = [255, 255, 255, 255]
        image[1::2, x] = [0, 0, 0, 255]
    Image.fromarray(image).save(tmp_path / "cycles_albedo.png")
    for name, offset in (("flow", 50), ("depth", 100)):
        for lane in range(6):
            x = np.flatnonzero(columns(64, lane))[4]
            image[:, x, :3] = [offset + lane, 215, 37]
        Image.fromarray(image).save(tmp_path / f"cycles_{name}.png")

    maps = {key: (master, runtime) for key, master, runtime in strand_maps(tmp_path)}
    master, albedo = maps["albedo"]
    assert master.shape == (64, 64, 4) and albedo.shape == (16, 64, 4)
    # Linear-light midpoint of black and white, including transparent gutters.
    np.testing.assert_array_equal(albedo[..., :3], 188)
    for lane in range(6):
        assert np.count_nonzero(albedo[:, columns(64, lane), 3]) == 16
        for name, offset in (("flow", 50), ("depth", 100)):
            data = maps[name][1]
            assert data.shape == (8, 32, 3)
            strip = data[:, columns(32, lane)]
            np.testing.assert_array_equal(strip, np.broadcast_to([offset + lane, 215, 37], strip.shape))
    image[0, 0, 3] = 255
    Image.fromarray(image).save(tmp_path / "cycles_depth.png")
    with pytest.raises(ValueError, match="Mismatched coverage"):
        list(strand_maps(tmp_path))


@pytest.mark.skipif(not shutil.which("blender"), reason="Local Blender 5.3.1 is unavailable")
def test_cycles_renders_matched_repeatable_strand_fields(tmp_path):
    script = f"""
import bpy, sys
sys.dont_write_bytecode = True
sys.path.insert(0, {str(Path(__file__).resolve().parents[3] / "python" / "avatar_rig_kit")!r})
from avatar_rig_kit.hair_card_gen.atlas_baker import bake_strand_atlas
scene = bpy.context.scene
collections = bpy.data.scenes, bpy.data.objects, bpy.data.hair_curves, bpy.data.cameras, bpy.data.materials
counts = list(map(len, collections))
for directory in ("first", "second"):
    bake_strand_atlas(directory, [[75, 60, 42], [121, 108, 90], [193, 169, 139]], size=256, samples=4)
    assert bpy.context.scene == scene and list(map(len, collections)) == counts
"""
    subprocess.run(
        [
            "blender",
            "--background",
            "--threads",
            "2",
            "--factory-startup",
            "--offline-mode",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python-expr",
            script,
        ],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "TMPDIR": str(tmp_path)},
        check=True,
        timeout=60,
    )
    first, second = (strand_maps(tmp_path / key) for key in ("first", "second"))
    for (key, master, runtime), (_, repeated, _) in zip(first, second, strict=True):
        np.testing.assert_array_equal(master, repeated)
        if key == "albedo":
            for lane in range(6):
                assert 0 < np.mean(runtime[:, columns(256, lane), 3] >= 64) < 1
            mip = coverage_preserving_mipmaps(runtime, lanes=6)[5]
            assert np.any(mip[:, columns(mip.shape[1], 5), 3] >= 64)
        elif key == "flow":
            assert np.ptp(master[..., 0]) > 10 and master[..., 1].min() > 128
            assert np.ptp(master[..., 2]) > 50
        else:
            assert key == "depth" and np.all(np.ptp(master, axis=(0, 1)) > 100)


@pytest.mark.skipif(not shutil.which("toktx") or not shutil.which("ktx"), reason="KTX tools unavailable")
def test_authored_mips_survive_etc1s_and_linear_uastc(monkeypatch, tmp_path):
    from avatar_portrait_gnm import _gnm_export as export

    ktx = tmp_path / "ktx"
    decoded = tmp_path / "decoded"
    ktx.mkdir()
    decoded.mkdir()
    for name, folder in (("WORK", tmp_path), ("KTX_DIR", ktx), ("DECODED", decoded)):
        monkeypatch.setattr(export, name, folder)

    def extract(name, level):
        path = tmp_path / f"{name}_{level}.png"
        subprocess.run(
            ["ktx", "extract", "--transcode", "rgba8", "--level", str(level), ktx / f"{name}.ktx2", path],
            cwd=tmp_path,
            check=True,
            timeout=30,
        )
        with Image.open(path) as img:
            return np.array(img.convert("RGBA"))

    # One blond texel per 64-column lane. Ordinary box filtering loses every
    # passing texel from the third mip onward at the portrait cutoff.
    image = np.full((128, 384, 4), [218, 194, 163, 0], dtype=np.uint8)
    image[:, 37::64, 3] = 255
    Image.fromarray(image).save(tmp_path / "hair_blonde_albedo.png")
    export.encode_texture("hair_blonde_albedo")
    for level in (5, 6):
        small = extract("hair_blonde_albedo", level)
        for lane in range(6):
            assert np.any(small[:, columns(small.shape[1], lane), 3] >= 64)

    # Oil is a data channel. Its zero texels carry AO and thickness just as
    # the high-oil texels do. Test actual compression and the mip cache key.
    orm = np.empty((32, 32, 4), np.uint8)
    orm[:, ::2] = [240, 100, 20, 0]
    orm[:, 1::2] = [20, 100, 180, 240]
    Image.fromarray(orm).save(tmp_path / "skin_orm_sss.png")
    normal = np.full((32, 32, 3), [128, 128, 255], np.uint8)
    Image.fromarray(normal).save(tmp_path / "skin_normal.png")
    export.encode_texture("skin_orm_sss")
    flat = extract("skin_orm_sss", 4)
    expected = np.broadcast_to([130, 100, 100, 120], flat.shape)
    np.testing.assert_allclose(flat, expected, atol=6)
    normal[:, ::2] = [204, 128, 230]
    normal[:, 1::2] = [51, 128, 230]
    Image.fromarray(normal).save(tmp_path / "skin_normal.png")
    export.encode_texture("skin_orm_sss")
    rough = extract("skin_orm_sss", 5)
    assert rough[0, 0, 1] > 180
    np.testing.assert_allclose(rough[0, 0, [0, 2, 3]], [130, 100, 120], atol=6)
