"""Portable card and attachment tests plus a native Blender Hair Curves round trip."""

import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from avatar_rig_kit.hair_card_gen import HairGuide, Scalp
from avatar_rig_kit.hair_card_gen.curves_groom import (
    EncodedStrands,
    MicroStrand,
    build_groom_cards,
    encode_micro_strands,
)


@pytest.mark.parametrize("mobile", [False, True])
def test_tiers_retain_camber_and_clear_even_buried_crown_edges(mobile):
    scalp = Scalp(center=(0, 1.63, 0))
    p, n = scalp.trace([-25, -10, 0, 20, 35, 70, 100], [40, 52, 67, 80, 69, 53, 24])
    guides = [
        HairGuide(p - 0.003 * n, 0.014, layers=6, region="base"),
        HairGuide(p, 0.008, region="locks"),
        HairGuide(p, 0.003, region="temple"),
        HairGuide(p, 0.001, region="fly"),
    ]
    meshes = build_groom_cards(guides, scalp, mobile=mobile)
    repeat = build_groom_cards(iter(guides), scalp, mobile=mobile)
    assert list(meshes) == ["base", "locks", "temple", "fly"]
    for key, mesh in meshes.items():
        np.testing.assert_array_equal(mesh.positions, repeat[key].positions)
        assert "_PROXY_NORMAL" in mesh.attributes
        np.testing.assert_allclose(np.linalg.norm(mesh.proxy_normals, axis=1), 1)
        np.testing.assert_allclose((mesh.normals * mesh.tangents[:, :3]).sum(1), 0, atol=1e-12)
        surface, up = scalp.project(mesh.positions)
        assert np.min(((mesh.positions - surface) * up).sum(1)) >= 0.0002 - 1e-12
        a, b, c = mesh.positions[mesh.triangles].transpose(1, 0, 2)
        face = np.cross(b - a, c - a)
        assert np.all((face * mesh.normals[mesh.triangles].mean(1)).sum(1) > 0)
        left, ridge, right = mesh.positions.reshape(-1, 3, 3).transpose(1, 0, 2)
        assert np.all(((ridge - (left + right) / 2) * mesh.normals[1::3]).sum(1) > 0)

    def lanes(key):
        mesh = meshes[key]
        return (mesh.uv[mesh.uv[:, 1] == 0.007, 0][1::3] * 6).astype(int)

    assert lanes("base").tolist()[3:] == [4, 4, 4]
    assert lanes("base")[0] in (0, 1) and lanes("locks")[0] in (2, 3)
    assert lanes("temple").tolist() == [4] and lanes("fly").tolist() == [5]

    def proxy_bend(key):
        mesh = meshes[key]
        return np.linalg.norm(mesh.proxy_normals - mesh.normals, axis=1).mean()

    assert proxy_bend("base") > proxy_bend("fly") * 2


def test_clustering_uses_whole_curves_and_preserves_free_tips():
    root = [0, 0.11, 0.02]
    guides = []
    for shift in (-0.001, 0.001):
        for sign in (-1, 1):
            p = np.array([root, [0.09 * sign, 0.07, 0.05], [0.12 * sign, -0.19, 0.08]])
            guides.append(HairGuide(p + [shift, 0, 0], width=0.00008, region="locks"))
    desktop = build_groom_cards(guides, Scalp(), cluster_size=4)["locks"]
    mobile = build_groom_cards(guides, Scalp(), cluster_size=4, mobile=True)["locks"]
    assert len(desktop.triangles) == 2 * len(mobile.triangles)
    for mesh in (desktop, mobile):
        tips = mesh.positions[mesh.uv[:, 1] == 0.993][1::3]
        np.testing.assert_allclose(tips, [[-0.12, -0.19, 0.08], [0.12, -0.19, 0.08]], atol=0.00005)
        tail = mesh.uv[:, 1] > 0.9
        np.testing.assert_allclose(mesh.proxy_normals[tail], mesh.normals[tail])


HEAD = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0.1, 0.1]])
FACES = [[0, 0, 0], [0, 1, 2], [2, 1, 3]]


def test_micro_strand_layout_quantization_and_skin_deformation():
    guides = [
        MicroStrand([[0.02, 0.03, 0.001], [0.02, 0.031, 0.01], [0.022, 0.031, 0.013]], [45e-6, 31e-6, 0]),
        MicroStrand([[0.025, 0.075, 0.04], [0.029, 0.077, 0.044]], 20e-6, 2),
    ]
    batch = encode_micro_strands(guides, HEAD, FACES)
    assert batch == encode_micro_strands(iter(guides), HEAD, FACES)
    prefix = encode_micro_strands(guides[:1], HEAD, FACES)
    assert batch.attachments.startswith(prefix.attachments) and batch.points.startswith(prefix.points)
    assert len(batch.attachments) == 2 * 16 and len(batch.points) == 5 * 8
    a, b, c, kind, count, wb, wc, first = struct.unpack_from("<3H2B2HI", batch.attachments)
    assert (a, b, c, kind, count, first) == (0, 1, 2, 0, 3, 0)
    np.testing.assert_allclose(np.array([wb, wc]) / 65535, [0.2, 0.3], atol=1 / 65535)
    assert struct.unpack_from("<3H2B2HI", batch.attachments, 16)[:5] == (2, 1, 3, 2, 2)
    assert struct.unpack_from("<I", batch.attachments, 28)[0] == 3
    assert struct.unpack_from("<3hH", batch.points) == (0, 0, 66, 45)

    rest = batch.decode(HEAD)
    rotate = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    shift = [0.01, 1.54, -0.04]
    moved = batch.decode(HEAD @ rotate + shift)
    for source, neutral, posed in zip(guides, rest, moved, strict=True):
        assert source.kind == neutral.kind == posed.kind
        np.testing.assert_allclose(neutral.radii, source.radii, atol=0.5e-6)
        assert np.linalg.norm(neutral.points - source.points, axis=1).max() <= np.sqrt(3) / 131072
        np.testing.assert_allclose(posed.points, neutral.points @ rotate + shift, atol=1e-12)
    # A single displaced skin vertex moves the root by its barycentric weight.
    stretched = HEAD.copy()
    stretched[1, 0] += 0.01
    displacement = batch.decode(stretched)[0].points[0] - rest[0].points[0]
    np.testing.assert_allclose(displacement, [0.01 * wb / 65535, 0, 0], atol=1e-12)
    with pytest.raises(ValueError, match="attachment"):
        EncodedStrands(batch.attachments, batch.points[:-8]).decode(HEAD)


def test_invalid_guide_and_strand_data_are_rejected_before_export():
    p = [[0, 0, 0.1], [0, 0.01, 0.1]]
    for kwargs in ({"columns": 0}, {"cluster_size": 0}, {"clearance": -0.001}):
        with pytest.raises(ValueError):
            build_groom_cards([HairGuide(p, 0.01)], Scalp(), **kwargs)
    with pytest.raises(ValueError, match="layers"):
        build_groom_cards([HairGuide(p, 0.01, 7)], Scalp())
    for strand in (
        MicroStrand(p, -1e-4),
        MicroStrand(p, np.nan),
        MicroStrand(p, 1e-4, 256),
        MicroStrand([p[0], p[0]], 1e-4),
        MicroStrand([[0, 0, 0], [0, 0, 1]], 1e-4),
        MicroStrand(p * 128, 1e-4),
    ):
        with pytest.raises(ValueError):
            encode_micro_strands([strand], HEAD, FACES)


@pytest.mark.skipif(not shutil.which("blender"), reason="Local Blender 5.3.1 is unavailable")
def test_native_hair_curves_apply_cc0_profile_and_preserve_guide_metadata(tmp_path):
    script = f"""
import sys, bpy, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, {str(Path(__file__).resolve().parents[3] / "python" / "avatar_rig_kit")!r})
from avatar_rig_kit.hair_card_gen import HairGuide, curves_groom as groom
guides = [
    HairGuide([[0, 0.1, 0.02], [0.08, 0.09, 0.04], [0.1, -0.1, 0.03]], 0.012, 3, "base"),
    HairGuide([[0.01, 0.11, 0.02], [0.01, 0.13, 0.03]], 0.001, 1, "fly"),
]
obj = groom.create_hair_curves("Waves", guides, node_groups=("Set Hair Curve Profile",))
assert obj.type == "CURVES" and len(obj.modifiers) == 1
obj.location = (0.01, -0.02, 0.03)
result = groom.read_hair_curves(obj)
for src, dst in zip(guides, result, strict=True):
    np.testing.assert_allclose(dst.anchors, np.asarray(src.anchors) + [0.01, 0.03, 0.02], atol=1e-7)
    np.testing.assert_allclose(dst.width, src.width)
    assert (src.layers, src.region) == (dst.layers, dst.region)
evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
np.testing.assert_allclose([evaluated.points[i].radius for i in [0, 2, 3, 4]], [40e-6, 3e-6] * 2)
bpy.ops.mesh.primitive_plane_add(size=1)
surface = bpy.context.object
surface.data.uv_layers.active.name = "ScalpUV"
obj = groom.create_hair_curves(
    "Roots", guides, surface=surface, node_groups=("Attach Hair Curves to Surface",)
)
assert obj.data.surface == surface and obj.data.surface_uv_map == "ScalpUV"
for guide in groom.read_hair_curves(obj):
    np.testing.assert_allclose(guide.anchors[0, 1], 0, atol=1e-7)
"""
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "TMPDIR": str(tmp_path)}
    result = subprocess.run(
        [
            "blender",
            "--background",
            "--factory-startup",
            "--offline-mode",
            "--disable-autoexec",
            "--threads",
            "2",
            "--python-exit-code",
            "1",
            "--python-expr",
            script,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_portrait_prefix_keeps_all_five_fiber_types_and_binds_to_the_split_skin(monkeypatch):
    from types import SimpleNamespace

    from avatar_portrait_gnm import _gnm_hair as hair

    # One fan per eye and material. Use identity coordinates with the same
    # eye anchor as the portrait rig, without loading a cached neutral mesh.
    anchor = hair.EYE_ANCHOR
    frame = SimpleNamespace(world=lambda p: p + anchor)
    grid = (1, 3, 2)
    y, x = np.mgrid[0:3, 0:2]
    fan = np.stack((x * 0.015, y * 0.002, y * y * 0.001), -1).reshape(-1, 3)
    parts = [
        SimpleNamespace(material=label, name=label + suffix, xyz=fan + [offset, 0, 0])
        for label in ("Eyelash_Upper", "Eyelash_Lower", "Eyebrow")
        for suffix, offset in (("_L", 0.024), ("_R", -0.039))
    ]
    monkeypatch.setattr(hair, "cache", lambda key: {"grid": grid})
    guides = [HairGuide([[0, 0.01, 0], [0.02, 0.03, 0.001]], 0.002, region=r) for r in ("temple", "fly")]
    strands = hair.micro_guides(iter(guides), frame, parts)
    vertices = anchor + [[-0.12, -0.1, 0], [0.12, -0.1, 0], [0, 0.15, 0]]
    batch = encode_micro_strands(strands, vertices, [[0, 1, 2]])
    assert len(batch.attachments) == 1024 * 16 and len(batch.points) == 1024 * 9 * 8
    for count, counts in ((256, [64, 32, 80, 64, 16]), (1024, [256, 128, 320, 256, 64])):
        prefix = EncodedStrands(batch.attachments[: count * 16], batch.points[: count * 9 * 8])
        decoded = prefix.decode(vertices)
        np.testing.assert_array_equal(np.bincount([s.kind for s in decoded]), counts)
        assert all(len(s.points) == 9 and s.radii[0] > s.radii[-1] for s in decoded)
        error = np.array([s.points for s in decoded]) - np.array([s.points for s in strands[:count]])
        assert np.max(np.linalg.norm(error, axis=-1)) <= np.sqrt(3) / 131072
    with pytest.raises(ValueError, match="Missing fly"):
        hair.micro_guides(guides[:1], frame, parts)
