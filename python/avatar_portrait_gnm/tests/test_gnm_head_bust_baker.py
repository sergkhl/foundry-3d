"""Offline release, geometry, material and privacy checks for the GNM studio tutor."""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
import math
import os
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from avatar_portrait_gnm import _gnm_hair
from avatar_portrait_gnm import gnm_head_bust_baker as baker
from avatar_portrait_gnm._gnm_qa import piercing_depth_mm
from avatar_portrait_gnm._gnm_runtime import EXTRA_DEPENDENCIES, THREE_LOAD
from avatar_portrait_gnm.portrait_face import IRIS_UV_CENTER, IRIS_UV_RADIUS, aperture_mask
from avatar_rig_kit import _tooling as tooling
from avatar_rig_kit._gltf import DTYPES, WIDTHS, Document, hierarchy, read_glb_chunks
from avatar_rig_kit.cage_baker import verify_linear_uastc_tint_mask
from avatar_rig_kit.hair_card_gen import Scalp, curves_groom
from avatar_rig_kit.normalize_humanoid_rig import _audit_rig
from jsonschema import Draft202012Validator
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT / "assets-library/tutors/realistic-female"
PHOTO = FOLDER / "reference/reference_front_side.jpg"
STYLE = PHOTO.with_name("reference_hair_style.jpg")
GLB = FOLDER / "realistic_female.glb"
CHANNELS = json.loads((ROOT / "contracts/arkit52.json").read_text())["channels"]
CLIPS = [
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
]
UPPER = {"spine", "chest", "upperChest", "neck", "head"} | {
    side + part for side in ("left", "right") for part in ("Eye", "Shoulder", "UpperArm", "LowerArm", "Hand")
}
EYES = {f"Eye_{layer}_{s}" for layer in ("Interior", "Cornea") for s in "LR"}
FIBERS = {f"{layer}_{s}" for layer in ("Eyelash_Upper", "Eyelash_Lower", "Eyebrow") for s in "LR"}
ORAL = {"Teeth_Gums_Upper", "Teeth_Gums_Lower", "Tongue"}
HEAD = {"Head", "Eye_Conjunctiva", "Eye_TearLine", "Eye_Caruncle"} | EYES | FIBERS | ORAL
HAIR = {"Hair_Scalp", "Hair_Combed", "Hair_Temples", "Hair_Flyaways"}
SHADERS = {
    "skinShader": "realistic-skin",
    "eyeShader": "realistic-eye",
    "hairShader": "avatar-hair",
    "defaultHairAlphaMode": "mask",
}
PRIVATE_PLATES = {"qa_likeness_overlay.png", "qa_portrait_sheet.png"}
SYNTHETIC_PLATES = {"qa_arkit52_sheet.png", "qa_viseme_syllables_sheet.png"}
PLATES = PRIVATE_PLATES | SYNTHETIC_PLATES
SOURCES = ROOT / "assets-sources/tutors" / FOLDER.name
MESHOPT = "EXT_meshopt_compression"
BASIS = "KHR_texture_basisu"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_glb(raw):
    doc, binary = read_glb_chunks(raw)
    assert 0 <= len(binary) - doc["buffers"][0]["byteLength"] <= 3
    return Document(doc, binary)


@pytest.fixture(scope="module")
def packed():
    if not GLB.is_file():
        pytest.skip(f"Local realistic tutor GLB is not present: {GLB.name}")
    return parse_glb(GLB.read_bytes())


@pytest.fixture(scope="module")
def decoded():
    """Decode the shipping file in memory without the baker's private NPZ caches."""
    if not GLB.is_file():
        pytest.skip(f"Local realistic tutor GLB is not present: {GLB.name}")
    source = """
import {getNodeIO} from './packages/gltf-asset-pack/src/io.ts';
const buffers = [];
for await (const chunk of process.stdin) buffers.push(chunk);
const io = await getNodeIO();
const doc = await io.readBinary(Buffer.concat(buffers));
for (const ext of doc.getRoot().listExtensionsUsed()) {
  if (ext.extensionName === 'EXT_meshopt_compression') ext.dispose();
}
process.stdout.write(await io.writeBinary(doc));
"""
    command = [
        "node",
        "--permission",
        *(
            f"--allow-fs-read={ROOT / rel}"
            for rel in ("packages/gltf-asset-pack/*", "node_modules/*", "package.json")
        ),
        "--input-type=module",
        "-e",
        source,
    ]
    proc = subprocess.run(
        command, input=GLB.read_bytes(), capture_output=True, check=False, cwd=ROOT, timeout=90
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    parsed = parse_glb(proc.stdout)
    assert MESHOPT not in parsed.data.get("extensionsUsed", ())
    return parsed


@pytest.fixture(scope="module")
def manifest():
    path = FOLDER / "manifest.json"
    if not path.is_file():
        pytest.skip(f"Missing tutor manifest: {path}")
    return json.loads(path.read_text(encoding="ascii"))


@pytest.fixture(scope="module")
def qa():
    path = PHOTO.parent / "qa_report.json"
    if not path.is_file():
        pytest.skip("Local diagnostic qa_report.json is not present")
    return json.loads(path.read_text(encoding="ascii"))


def draws(doc, mesh_name):
    mesh = next(m for m in doc.data["meshes"] if m["name"] == mesh_name)
    named = {p["extras"]["name"]: p for p in mesh["primitives"]}
    assert len(named) == len(mesh["primitives"])
    return named


def streams(doc, prim):
    return {k: doc.array(i) for k, i in prim["attributes"].items()}


def targets(doc, prim):
    return np.stack([doc.array(t["POSITION"]) for t in prim["targets"]])


def test_reference_source_and_exact_crop_boundaries(tmp_path, monkeypatch):
    # Synthetic reference & style images verify env-var / arg resolution without any binary fixtures.
    ref_img = tmp_path / "front_side.jpg"
    style_img = tmp_path / "style.jpg"
    sample = np.zeros((1024, 1536, 3), dtype=np.uint8)
    sample[:, :768] = [180, 120, 90]
    sample[:, 768:] = [90, 140, 190]
    Image.fromarray(sample, mode="RGB").save(ref_img, format="JPEG", quality=95)
    Image.new("RGB", (512, 512), (160, 140, 110)).save(style_img, format="JPEG", quality=95)

    monkeypatch.setenv("GNM_REFERENCE_IMAGE", str(ref_img))
    monkeypatch.setenv("GNM_STYLE_IMAGE", str(style_img))
    assert baker.reference_path() == ref_img.resolve()
    assert baker.style_path() == style_img.resolve()
    ref_sha = baker.check_reference()
    assert ref_sha == digest(ref_img)
    assert baker.check_style() == digest(style_img)
    with pytest.raises(ValueError, match="SHA-256"):
        baker.check_reference(ref_img, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        baker.check_style(style_img, expected_sha256="0" * 64)

    with Image.open(ref_img) as photo:
        front, right = baker.crops()
        assert front.shape == right.shape == (1024, 768, 3)
        np.testing.assert_array_equal(np.hstack((front, right)), np.asarray(photo.convert("RGB")))

    # When an explicit local reference photo exists, verify it crops cleanly as well.
    monkeypatch.delenv("GNM_REFERENCE_IMAGE", raising=False)
    if PHOTO.is_file():
        with Image.open(PHOTO) as photo:
            assert photo.format == "JPEG" and photo.size == (1536, 1024)
            front, right = baker.crops(PHOTO)
            assert front.shape == right.shape == (1024, 768, 3)
            np.testing.assert_array_equal(np.hstack((front, right)), np.asarray(photo.convert("RGB")))


@pytest.mark.parametrize(
    "event", ["socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname"]
)
def test_no_outbound_network_events(event):
    # Exercise the guard without making a network request.
    with pytest.raises(PermissionError, match="Network access disabled"):
        baker.offline(event, ())
    assert baker.offline("open", ()) is None


def test_bake_installs_network_guard_in_child_process():
    # Python audit hooks cannot be unregistered. Keep them out of the pytest process.
    code = """
import sys
from avatar_portrait_gnm.gnm_head_bust_baker import environment
environment()
try:
    sys.audit('socket.connect', None, ('sentinel', 0))
except PermissionError:
    sys.exit(0)
raise RuntimeError('Missing socket audit guard')
"""
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(ROOT / "python/avatar_portrait_gnm"), str(ROOT / "python/avatar_rig_kit")]
        ),
    }
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=ROOT / "python/avatar_portrait_gnm",
        env=env,
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr


def test_baker_sources_have_no_network_clients():
    path = Path(baker.__file__)
    source = path.read_text(encoding="ascii")
    imports = set()
    for module in baker.baker_sources():
        for node in ast.walk(ast.parse(module.read_text(encoding="ascii"))):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
    assert not imports.intersection(
        {
            "requests",
            "http",
            "httpx",
            "aiohttp",
            "urllib",
            "socket",
            "boto3",
            "huggingface_hub",
            "tripo",
            "openai",
            "ftplib",
            "smtplib",
        }
    )
    tooling_source = Path(tooling.__file__).read_text(encoding="ascii")
    assert "offline=True" in source and "--offline-mode" in tooling_source
    assert "--permission" in source and "--allow-net" not in source
    assert "HF_HUB_OFFLINE" in source and "process.permission.has('net')" in source


def test_no_upload_clients_or_photo_in_runtime(packed, manifest, qa):
    assert qa["privacyZone"] == qa["source"]["privacyZone"] == "local_only"
    assert (
        qa["source"]["offMachineUploads"] == qa["source"]["tripoCredits"] == qa["source"]["apiCredits"] == 0
    )
    assert len(qa["source"]["sha256"]) == 64 and qa["build"]["offline"]
    for item in packed.data["buffers"] + packed.data["images"]:
        assert "uri" not in item
    raw = GLB.read_bytes()
    ref_dir = PHOTO.parent
    sources = sorted(p for p in ref_dir.rglob("*.jpg") if p.is_file()) if ref_dir.is_dir() else []
    for photo in sources:
        assert photo.read_bytes() not in raw and photo.stem.encode() not in raw
        assert digest(photo).encode() not in raw
    assert str(ROOT).encode() not in raw
    assert "reference" not in json.dumps(manifest)
    assert b"landmarkBinding" not in raw and "landmarkBinding" not in json.dumps(manifest)
    assert all(image["mimeType"] == "image/ktx2" for image in packed.data["images"])


@pytest.mark.parametrize("allowed", [False, True])
def test_optional_crown_follows_framing_contract(monkeypatch, tmp_path, allowed):
    from avatar_portrait_gnm import _gnm_export as export

    contract = tmp_path / "contracts/tutor-bust.schema.json"
    contract.parent.mkdir()
    props = {"crownHeightM": {"type": "number"}} if allowed else {}
    contract.write_text(json.dumps({"properties": {"framing": {"properties": props}}}))
    monkeypatch.setattr(export, "ROOT", tmp_path)
    doc = {
        "meshes": [{"primitives": [{"attributes": {"POSITION": i}}]} for i in range(3)],
        "accessors": [{"max": [1.9, y, 0.2]} for y in (1.656, 1.719578, 1.631)],
    }
    expected = {"crownHeightM": 1.7196} if allowed else {}
    assert export._framing(doc) == {**export.FRAMING, **expected}
    assert "crownHeightM" not in export.FRAMING


def test_framing_uses_world_gaze_height_independently_of_crown(monkeypatch, tmp_path):
    from avatar_portrait_gnm import _gnm_export as export

    contract = tmp_path / "contracts/tutor-bust.schema.json"
    contract.parent.mkdir()
    contract.write_text(json.dumps({"properties": {"framing": {"properties": {}}}}))
    monkeypatch.setattr(export, "ROOT", tmp_path)
    bones = {"leftEye": {"node": 2}, "rightEye": {"node": 0}}
    doc = {
        "nodes": [
            {"translation": [-0.032, 0.053, 0.066]},
            {"translation": [0, 1.531, 0.018], "children": [2, 0]},
            {"translation": [0.032, 0.051, 0.066]},
        ],
        "extensions": {"VRMC_vrm": {"humanoid": {"humanBones": bones}}},
    }
    assert export._framing(doc) == {**export.FRAMING, "eyeHeightM": 1.583}
    assert export.FRAMING["eyeHeightM"] == baker.EYE_ANCHOR[1]


@pytest.mark.parametrize("skip", [False, True])
def test_publish_catalog_is_optional(monkeypatch, tmp_path, skip):
    # Isolate the installation step from local binaries and rendering proofs.
    library, work = tmp_path / "library", tmp_path / "work"
    out = library / "tutors" / FOLDER.name
    out.mkdir(parents=True)
    work.mkdir()
    pin = library / "catalog.json"
    original = (ROOT / "assets-library/catalog.json").read_bytes()
    pin.write_bytes(original)
    packed_glb = work / "packed.glb"
    packed_glb.write_bytes(b"glTFsynthetic-packed-glb")
    monkeypatch.delenv("GNM_SKIP_CATALOG", raising=False)
    if skip:
        monkeypatch.setenv("GNM_SKIP_CATALOG", "1")
    for key, path in {"WORK": work, "OUTPUT": out, "GLB": out / GLB.name, "PACKED": packed_glb}.items():
        monkeypatch.setattr(baker, key, path)
    monkeypatch.setattr(baker, "PROOFS", {})
    monkeypatch.setattr(baker, "load_glb", lambda *_: ({}, b""))
    monkeypatch.setattr(baker, "check_reference", lambda *_, **__: "0" * 64)
    monkeypatch.setattr(baker, "record", lambda name: {"verification": {}, "memory": {}})
    monkeypatch.setattr(baker, "manifest_for", lambda *_: {"sha256": digest(packed_glb)})
    monkeypatch.setattr(baker, "release_report", lambda *_: {"qaSheets": sorted(PLATES)})
    baker.publish()
    assert {p.name for p in out.iterdir()} == {GLB.name, "manifest.json", "reference"}
    assert json.loads((out / "reference/qa_report.json").read_bytes())["qaSheets"] == sorted(PLATES)
    files = json.loads(pin.read_bytes())["assets"][FOLDER.name]["files"]
    assert {library / f["path"] for f in files} == {out / GLB.name, out / "manifest.json"}
    assert digest(out / GLB.name) == digest(packed_glb)
    if skip:
        assert pin.read_bytes() == original and not (work / "catalog.json").exists()
    else:
        for entry in files:
            path = library / entry["path"]
            assert entry["sha256"] == digest(path) and entry["sizeBytes"] == path.stat().st_size


def test_manifest_schema_identity_and_real_byte_budget(packed, manifest, qa):
    schema = json.loads((ROOT / "contracts/tutor-bust.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(manifest)
    assert manifest["id"] == FOLDER.name == "realistic-female"
    assert manifest["style"] == "realistic" and manifest["privacyZone"] == "public_asset"
    assert manifest["glbUrl"] == GLB.name and manifest["materials"] == SHADERS
    n = GLB.stat().st_size
    assert n == qa["asset"]["sizeBytes"] and 0 < n <= 6_000_000
    assert manifest["sha256"] == digest(GLB) == qa["asset"]["sha256"] == qa["likeness"]["glbSha256"]
    assert manifest["geometry"]["glbSizeMB"] == n / 1e6
    assert all(
        manifest["geometry"][key]
        for key in ("hasHairCards", "hasEyeCornea", "hasTearLine", "has3dLashes", "has3dBrows")
    )
    hints = packed.data["scenes"][0]["extras"]["foundryTutorBust"]
    assert hints == qa["runtimeHints"] and hints["materials"] == manifest["materials"]
    assert hints["framing"] == manifest["framing"] and not hints["framing"]["supportsCatExtras"]
    framing = manifest["framing"]
    assert framing["cameraFovDeg"] == 22.5
    old_span = 0.916 * math.tan(math.radians(29.5 / 2))
    assert framing["defaultCameraDistM"] == round(old_span / math.tan(math.radians(22.5 / 2)), 3)
    if "crownHeightM" in schema["properties"]["framing"]["properties"]:
        ceiling = max(
            packed.data["accessors"][p["attributes"]["POSITION"]]["max"][1]
            for mesh in packed.data["meshes"]
            for p in mesh["primitives"]
        )
        assert framing["crownHeightM"] == round(ceiling, 4)
    else:
        assert "crownHeightM" not in framing
    assert hints["headMesh"] == "Head" and hints["bodyMesh"] == "Body_Bust"
    assert hints["hairMesh"] == "Hair" and hints["eyeJoints"] == ["leftEye", "rightEye"]
    assert MESHOPT in packed.data["extensionsRequired"] and BASIS in packed.data["extensionsRequired"]
    assert any(MESHOPT in v.get("extensions", {}) for v in packed.views)
    assert qa["pack"]["ok"] and not qa["pack"]["errors"]
    assert qa["pack"]["preset"] == "game-etc1s-uastc" and qa["pack"]["accessorComparisons"] > 1000
    assert qa["pack"]["meshopt"] and qa["pack"]["ktx2"]
    validator = qa["pack"]["khronos"]
    assert validator["available"]
    for file in ("studio.raw.glb", "studio.ktx2.glb", "studio.unpacked.glb"):
        assert validator[file]["errors"] == 0
    assert all(qa["gates"].values())


def test_published_bust_is_self_contained_and_catalogued():
    library = FOLDER.parents[1]
    catalog = json.loads((library / "catalog.json").read_text())
    rows = catalog["assets"][FOLDER.name]["files"]
    files = {GLB.name, "manifest.json"}
    assert len(rows) == len(files)
    assert {library / row["path"] for row in rows} == {FOLDER / name for name in files}
    for row in rows:
        file = library / row["path"]
        if file.is_file():
            assert row["sizeBytes"] == file.stat().st_size and row["sha256"] == digest(file)
        else:
            assert file.name == GLB.name
    assert not any(file.suffix in {".npz", ".ktx2"} for file in FOLDER.iterdir())
    assert not list(FOLDER.glob("qa_*"))


def test_photo_and_synthetic_plate_destinations_are_disjoint():
    assert baker.QA_PLATES == {
        **{name: PHOTO.parent / name for name in PRIVATE_PLATES},
        **{name: SOURCES / name for name in SYNTHETIC_PLATES},
    }
    proofs = {name for outputs in baker.PROOFS.values() for name in outputs if name.endswith(".png")}
    assert proofs == PLATES


def test_embedded_data_textures_and_wound_skin_attachments(packed, decoded, qa):
    hints = packed.data["scenes"][0]["extras"]["foundryTutorBust"]
    for name, key in (
        ("skin_wrinkles", "wrinkleTextureIndex"),
        ("skin_micro_pores", "microPoreTextureIndex"),
    ):
        slot = hints["skin"][key]
        texture = packed.data["textures"][slot]
        image = packed.data["images"][texture["extensions"][BASIS]["source"]]
        assert texture["name"] == name and image["name"] == name + "_data"
        assert texture_data(packed, image)[:4] == (128, 128, 166, [3])
        assert qa["threePlayback"]["details"][name]["index"] == slot
    batch = hints["microStrands"]
    assert batch["standardCount"] == 256 and batch["ultraCount"] == 1024
    assert batch["pointCountPerStrand"] == 9

    def records(key, size, fmt):
        view = packed.views[batch[key + "BufferView"]]
        assert view["buffer"] == 0 and view["byteLength"] == size
        start = view["byteOffset"]
        assert start % 4 == 0 and not view.get("extensions")
        return np.frombuffer(packed.binary[start : start + size], np.dtype(fmt))

    # Deliberately read the wire layout independently of the author's codec.
    strands = records(
        "attachments",
        16_384,
        [("abc", "<u2", 3), ("kind", "u1"), ("n", "u1"), ("bc", "<u2", 2), ("first", "<u4")],
    )
    points = records("points", 73_728, [("xyz", "<i2", 3), ("radius", "<u2")]).reshape(1024, 9)
    assert len(strands) == 1024 and np.all(strands["n"] == 9)
    np.testing.assert_array_equal(strands["first"], np.arange(1024) * 9)
    np.testing.assert_array_equal(np.bincount(strands["kind"][:256]), [64, 32, 80, 64, 16])
    np.testing.assert_array_equal(np.bincount(strands["kind"]), [256, 128, 320, 256, 64])
    assert np.all(strands["bc"].sum(1) <= 65535) and np.all(points["xyz"][:, 0] == 0)
    assert np.all(np.diff(points["xyz"].astype(int), axis=1).any(2))
    assert np.all(points["radius"][:, 0] > points["radius"][:, -1])
    for kind, radius in ((0, 62), (1, 42)):
        radii = points["radius"][strands["kind"] == kind]
        assert np.median(radii[:, 0]) == pytest.approx(radius, abs=2)
        assert np.all(radii[:, -1] < 0.1 * radii[:, 0])
    face = draws(decoded, "Head")["Head"]
    triangles = decoded.array(face["indices"]).reshape(-1, 3)
    wound = {tuple(ids) for k in range(3) for ids in np.roll(triangles, k, axis=1)}
    assert all(tuple(ids) in wound for ids in strands["abc"])
    assert qa["microStrands"]["shaftCrossings"] == 0 and qa["microStrands"]["poses"] >= 100
    # The raised brow changes the support tangent more than either
    # elevator alone. Decode the actual shafts in that combined frame.
    fibers = curves_groom.EncodedStrands(strands.tobytes(), points.tobytes())
    skin = streams(decoded, face)["POSITION"].astype(float)
    motion = targets(decoded, face)
    skin += sum(motion[CHANNELS.index(key)] for key in ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"))
    paths = np.array([s.points for s in fibers.decode(skin) if s.kind <= 2])
    assert not len(piercing_depth_mm(skin, triangles, paths[:, :, None]))


def test_native_groom_motion_and_expression_clearance(qa):
    native = qa["microStrands"]["groom"]
    assert native["nativeType"] == "CURVES" and native["blender"] == "5.3.1"
    assert native["asset"] == "procedural_hair_node_assets.blend"
    assert "Set Hair Curve Profile" in native["modifiers"]
    assert set(native["guidesByRegion"]) == {"base", "locks", "temple", "fly"}
    groom = qa["blenderFaceQa"]["groom"]
    assert groom["crownVertices"] > 0 and groom["crownTriangles"] > 0
    assert min(groom["minScalpClearanceMm"], groom["minCrownClearanceMm"]) >= 0.2
    assert groom["buriedCrownTriangles"] == groom["buriedCrownVertices"] == 0
    assert groom["invertedCardTriangles"] == groom["staticIntersections"] == 0
    silhouette = qa["anatomy"]["crownSilhouette"]
    assert set(silhouette) == {"-25", "0", "25"}
    assert silhouette["0"]["cleftDepthMm"] == 0
    assert max(d["cleftDepthMm"] for d in silhouette.values()) < 1.0
    assert groom["expressionPoses"] > 300 and groom["expressionIntersections"] == 0
    assert groom["frames"] == qa["threePlayback"]["frames"] > 2000
    assert groom["intersections"] == groom["flyawayIntersections"] == 0
    assert groom["garmentIntersections"] == 0 and groom["maxSeamGapMm"] == 0
    assert groom["combinedFrames"] == groom["frames"]
    assert groom["combinedIntersections"] == groom["combinedFlyawayIntersections"] == 0
    angles = qa["threePlayback"]["testsDegrees"]
    assert {"turn", "pitch", "diagonal"} <= angles.keys()
    assert angles["neckTurn"] == [0, 30, 0] and angles["neckNod"] == [17, 0, 0]
    assert angles["lookHigh"] == [-12, 26, -4] and angles["lookLow"] == [12, 26, 4]
    assert groom["extremePoses"] == 2 * len(angles) * groom["expressionPoses"]
    assert groom["extremeIntersections"] == 0
    assert set(groom["clips"]) == {*CLIPS, *angles}
    assert groom["shoulderFlyaways"] == 16
    for name, rotation in angles.items():
        assert groom["clips"][name]["frames"] == (161 if len(rotation) == 3 else 121)
    ears = qa["anatomy"]["frontEarProjection"]
    # The anatomical left lobe peeks through the tuck on the viewer's right.
    assert 0.50 < ears["left"]["fraction"] < 0.98
    assert ears["right"]["fraction"] < 0.15
    for row in groom["clips"].values():
        assert row["frames"] > 0 and not any(row["intersections"].values())
        assert row["flyaways"] == row["garmentIntersections"] == 0


def test_head_sparsity_canonical_order_and_morph_residency(packed, manifest, qa):
    meshes = {m["name"]: m for m in packed.data["meshes"]}
    assert set(meshes) == {"Head", "Body_Bust", "Hair"}
    assert set(draws(packed, "Body_Bust")) == {"Body_Bust", "Neck", "Collar"}
    assert HAIR <= set(draws(packed, "Hair")) == set(qa["byMesh"]["Hair"])
    assert meshes["Head"]["extras"]["targetNames"] == CHANNELS == qa["arkit"]["order"]
    assert len(set(CHANNELS)) == len(CHANNELS) == 52
    for name in ("Body_Bust", "Hair"):
        assert all(not p.get("targets") for p in meshes[name]["primitives"])
        assert not meshes[name].get("weights")
    assert manifest["geometry"]["bodyBustMorphs"] == 0
    head = draws(packed, "Head")
    assert set(head) == HEAD
    total = 0
    for name, prim in head.items():
        n = packed.accessors[prim["attributes"]["POSITION"]]["count"]
        total += n
        assert n == qa["byMesh"]["Head"][name]["vertices"]
        assert len(prim["targets"]) == 52
        for target in prim["targets"]:
            assert set(target) == {"POSITION"}
            acc = packed.accessors[target["POSITION"]]
            assert (acc["count"], acc["type"], acc["componentType"]) == (n, "VEC3", 5126)
            assert "bufferView" not in acc
            if "sparse" in acc:
                assert 0 < acc["sparse"]["count"] <= n
                assert name not in EYES
            else:
                # Rigid eyes and uninvolved accessory channels use glTF's implicit zero.
                assert name != "Head" and acc["min"] == acc["max"] == [0, 0, 0]
    assert 0 < total == manifest["geometry"]["headVertices"] <= 7000
    assert manifest["geometry"]["morphTargetCount"] == 52
    dense = total * 52 * 4 * 4
    memory = qa["sceneVram"]
    assert dense == memory["denseMorphBytes"]
    assert memory["reclaimableMorphBytes"] == qa["threePlayback"]["reclaimBytes"] == 1_332_032
    assert memory["activeMorphBytes"] == dense - memory["reclaimableMorphBytes"] <= 4.5 * 2**20
    assert memory["activeTotalBytes"] == memory["totalBytes"] - memory["reclaimableMorphBytes"]
    assert dense / (2**20) == manifest["geometry"]["morphVramMiB"] <= 5.8
    assert qa["geometry"]["splitHead"]["morphAttributes"] == ["POSITION"]


def test_all_actual_position_targets_decode_and_move_their_support(decoded):
    primitives = draws(decoded, "Head")
    face = targets(decoded, primitives["Head"])
    assert len({d.tobytes() for d in face}) == 52
    assert np.isfinite(face).all()
    magnitude = np.linalg.norm(face, axis=2).max(1)
    assert np.all((magnitude > 1.0e-5) & (magnitude < 0.080))
    blink = CHANNELS.index("eyeBlinkLeft")
    assert np.linalg.norm(face[blink], axis=1).max() > 0.005
    for key, p in primitives.items():
        delta = targets(decoded, p)
        assert delta.shape == (52, len(decoded.array(p["attributes"]["POSITION"])), 3)
        assert np.isfinite(delta).all()
        if key in EYES or key == "Teeth_Gums_Upper":
            assert not delta.any()
        if key in FIBERS:
            suffix = "Left" if key.endswith("_L") else "Right"
            control = ("browOuterUp" if key.startswith("Eyebrow") else "eyeBlink") + suffix
            assert np.abs(delta[CHANNELS.index(control)]).max() > 0.0001
    assert np.abs(targets(decoded, primitives["Tongue"])[CHANNELS.index("tongueOut")]).max() > 0.020
    assert np.abs(targets(decoded, primitives["Teeth_Gums_Lower"])[CHANNELS.index("jawOpen")]).max() > 0.01
    assert np.abs(targets(decoded, primitives["Eye_TearLine"])[blink]).max() > 1.0e-5


def test_ocular_draws_have_no_oral_motion_and_brow_support_is_paired(decoded):
    primitives = draws(decoded, "Head")

    def support(name):
        d = targets(decoded, primitives[name])
        return {k for k, m in zip(CHANNELS, d, strict=True) if np.any(m)}

    for name in ("Eye_TearLine", "Eye_Caruncle", "Eye_Conjunctiva"):
        active = support(name)
        assert active and all(k.startswith(("eye", "brow", "cheekSquint", "noseSneer")) for k in active)
    left, right = support("Eyebrow_L"), support("Eyebrow_R")
    assert all(k.startswith(("eye", "brow")) for k in left | right)

    def opposite(k):
        for a, b in (("Left", "Right"), ("Right", "Left")):
            if k.endswith(a):
                return k.removesuffix(a) + b
        return k

    assert {opposite(k) for k in left} == right


def texture_data(doc, image):
    view = doc.views[image["bufferView"]]
    assert view.get("buffer", 0) == 0
    offset = view.get("byteOffset", 0)
    blob = memoryview(doc.binary)[offset : offset + view["byteLength"]]
    assert blob[:12] == b"\xabKTX 20\xbb\r\n\x1a\n"
    vk, type_size, w, h, depth, layers, faces, levels, supercompression, dfd, length = struct.unpack_from(
        "<11I", blob, 12
    )
    assert (vk, type_size, depth, layers, faces) == (0, 1, 0, 0, 1)
    assert 0 < w <= 2048 and 0 < h <= 2048 and w % 4 == h % 4 == 0
    assert levels == max(w, h).bit_length()
    assert dfd >= 80 + 24 * levels and dfd + length <= len(blob)
    assert struct.unpack_from("<I", blob, dfd)[0] == length
    model, primaries, transfer, flags = struct.unpack_from("4B", blob, dfd + 12)
    assert flags == 0
    assert (model, primaries, transfer, supercompression) in {(163, 1, 2, 1), (166, 0, 1, 2)}
    channels = [blob[dfd + i] & 15 for i in range(31, length, 16)]
    size = 0
    for lod in range(levels):
        start, n, _ = struct.unpack_from("<3Q", blob, 80 + 24 * lod)
        assert start >= dfd + length and 0 < n <= len(blob) - start
        width, height = max(1, w >> lod), max(1, h >> lod)
        size += math.ceil(width / 4) * math.ceil(height / 4) * 16
    return w, h, model, channels, size


def test_packed_skin_masks_use_gltf_data_primaries(packed, tmp_path):
    masks = {"skin_orm_sss", "skin_wrinkles_data", "skin_micro_pores_data"}
    for image in packed.data["images"]:
        name = image["name"]
        if name not in masks:
            continue
        masks.remove(name)
        view = packed.views[image["bufferView"]]
        start = view.get("byteOffset", 0)
        path = tmp_path / (name + ".ktx2")
        path.write_bytes(packed.binary[start : start + view["byteLength"]])
        info = verify_linear_uastc_tint_mask(path, gltf_data=True)
        assert info["dfd_primaries_id"] == 0 and info["transfer"] == "linear"
        assert info["channels"] == "RGBA"
        # The standalone cage contract remains strict about BT.709.
        with pytest.raises(ValueError, match="primaries"):
            verify_linear_uastc_tint_mask(path)
    assert not masks


def test_ktx2_channel_models_mips_and_packed_vram(packed, qa, manifest):
    fields = {img["name"]: texture_data(packed, img) for img in packed.data["images"]}
    assert len(fields) == len(packed.data["images"]) == 17
    assert set(fields) == {
        "skin_albedo",
        "skin_normal",
        "skin_orm_sss",
        "eye_L",
        "eye_R",
        "teeth_gums",
        "tongue",
        "Eyelash_Upper",
        "Eyelash_Lower",
        "Eyebrow",
        "hair_blonde_albedo",
        "hair_blonde_flow",
        "hair_blonde_depth",
        "studio_crepe",
        "studio_crepe_normal",
        "skin_micro_pores_data",
        "skin_wrinkles_data",
    }
    assert Counter(v[2] for v in fields.values()) == {163: 10, 166: 7}
    assert qa["textures"]["counts"] == {"ETC1S": 10, "UASTC": 7, "UASTC_HDR": 0}
    sizes = {
        "skin_albedo": (2048, 1536),
        "skin_normal": (2048, 1536),
        "skin_orm_sss": (2048, 512),
        "eye_L": (512, 512),
        "eye_R": (512, 512),
        "teeth_gums": (512, 256),
        "tongue": (256, 256),
        "hair_blonde_albedo": (2048, 512),
        "hair_blonde_flow": (1024, 256),
        "hair_blonde_depth": (1024, 256),
        "studio_crepe": (256, 128),
        "studio_crepe_normal": (256, 256),
        "skin_micro_pores_data": (128, 128),
        "skin_wrinkles_data": (128, 128),
    }
    assert qa["runtimeHints"]["hair"]["depthRGB"] == ["relief", "ao", "strandId"]
    for key, (w, h, codec, channels, _) in fields.items():
        assert codec == (166 if key.endswith(("_normal", "_sss", "_depth", "_flow", "_data")) else 163)
        if key in sizes:
            assert (w, h) == sizes[key]
        if key.startswith(("skin_", "hair_blonde_")) and not key.endswith("_data"):
            assert qa["textures"]["masters"][key] == [2048, 2048]
        if key == "skin_orm_sss" or key.endswith("_data"):
            assert channels == [3]  # UASTC RGBA
        if key in {"hair_blonde_albedo", "Eyelash_Upper", "Eyelash_Lower", "Eyebrow"}:
            assert channels == [0, 15]  # ETC1S RGB plus a distinct alpha slice
    for tex in packed.data["textures"]:
        assert "source" not in tex and 0 <= tex["extensions"][BASIS]["source"] < len(fields)
    tex_size = sum(v[-1] for v in fields.values())
    geom_size = 0
    dense = 0
    draws_count = 0
    for mesh in packed.data["meshes"]:
        for prim in mesh["primitives"]:
            draws_count += 1
            count = packed.accessors[prim["attributes"]["POSITION"]]["count"]
            dense += count * 16 * len(prim.get("targets", []))
            for key, i in {**prim["attributes"], "indices": prim["indices"]}.items():
                acc = packed.accessors[i]
                step = 4 if key == "JOINTS_0" else np.dtype(DTYPES[acc["componentType"]]).itemsize
                geom_size += 4 * math.ceil(acc["count"] * WIDTHS[acc["type"]] * step / 4)
    joints = len(packed.data["skins"][0]["joints"])
    bone_texel_width = 4 * math.ceil(math.sqrt(4 * joints) / 4)
    rig_size = 64 * joints + 16 * bone_texel_width**2 * draws_count
    assert tex_size == qa["sceneVram"]["textures8bppMipBytes"]
    assert geom_size == qa["sceneVram"]["verticesAndIndicesBytes"]
    assert rig_size == qa["sceneVram"]["skinBytes"]
    strands = qa["sceneVram"]["microStrandBytes"]
    assert strands == 90_112
    total = tex_size + geom_size + rig_size + dense + strands + 256 * 1024
    assert total == qa["sceneVram"]["totalBytes"] <= 22_000_000
    assert total / 1e6 == manifest["geometry"]["sceneVramBudgetMB"]


def test_calibrated_hair_and_skin_zones(qa):
    hair = qa["textures"]["hair"]
    palette = hair["palette"]
    assert palette["referenceSha256"] == qa["source"]["sha256"]
    assert len(palette["referenceSha256"]) == 64
    assert palette["quantiles"] == [0.15, 0.5, 0.85]
    assert hair["cyclesStrands"] > 2500 and hair["stripCount"] == 6
    for view, median in (("front", [110, 91, 73]), ("right", [136, 116, 95])):
        samples = palette["views"][view]
        assert samples["sampleCount"] > 10000
        assert samples["rgb"][1] == median
        assert np.all(np.diff(samples["rgb"], axis=0) > 0)
    assert palette["styleSha256"] == qa["source"]["style"]["sha256"]
    assert len(palette["styleSha256"]) == 64
    assert np.all(np.diff(palette["ashBlondeRgb"], axis=0) > 0)
    alpha = hair["coverage"]
    assert alpha["opaqueClampedLanes"] == 0 and alpha["maxCoverageChange"] < 0.04
    assert len(alpha["levels"]) == 6
    for i, row in enumerate(alpha["levels"]):
        assert row["size"] == [2048 >> i, 512 >> i]
        assert len(row["passing"]) == 6 and min(row["passing"]) > 0
        assert max(row["fraction"]) < 1
    skin = qa["anatomy"]["skinSamples"]
    assert skin["wetMargin"]["samples"] == 58 and skin["outerLip"]["samples"] > 50
    for key in ("wetMargin", "outerLip"):
        assert skin[key]["oil"]["min"] > 0.70
        assert 0.24 <= skin[key]["roughness"]["median"] <= 0.30
    assert skin["wetMargin"]["roughness"]["median"] < skin["outerLip"]["roughness"]["median"]
    assert skin["wetMargin"]["oil"]["median"] > skin["outerLip"]["oil"]["median"] > 0.78
    assert skin["cutaneousLip"]["samples"] >= 30
    assert skin["cutaneousLip"]["roughness"]["min"] >= 0.46
    assert skin["cutaneousLip"]["oil"]["max"] <= 0.24
    assert skin["concha"]["samples"] > 200 and skin["concha"]["roughness"]["min"] >= 0.58
    assert skin["concha"]["ao"]["median"] < 0.5
    assert skin["columella"]["samples"] > 50
    assert skin["columella"]["roughness"]["min"] >= 0.58
    assert skin["columella"]["oil"]["max"] <= 0.08
    assert skin["cavity"]["ao"]["max"] < skin["pinkReturn"]["ao"]["min"]
    assert skin["solidSkull"]["rayDepthMm"]["p25"] > 80
    for zone in ("helix", "earlobe", "alae", "lipFront"):
        assert 5 <= skin[zone]["rayDepthMm"]["median"] <= 8
        assert skin[zone]["thickness"]["median"] - skin["solidSkull"]["thickness"]["median"] > 0.48
    assert qa["anatomy"]["mandible"]["maxMm"] <= 11.0
    assert qa["anatomy"]["tearLine"]["minNormalArcDegrees"] > 60
    assert all(d["insideRegion"] for d in qa["anatomy"]["wrinkles"].values())
    for channel, floor in (("nasolabial", 50), ("glabella", 17), ("forehead", 65), ("crowsFeet", 44)):
        assert qa["anatomy"]["wrinkles"][channel]["integratedGradient"] > floor
    data = qa["textures"]["dataMaps"]
    assert data["pores"]["cavityVarianceCorrelation"] > 0.5
    assert data["pores"]["slopeVarianceCorrelation"] > 0.35
    rough = data["skin_orm_sss"]["meanRoughness"]
    assert rough[5] > rough[0]


def test_packed_nostril_pockets_across_morphs(qa):
    nose = qa["anatomy"]["nostrils"]
    assert nose["poses"] == qa["oralClearance"]["poses"] >= 213 + len(CHANNELS) + 3 + 36
    assert nose["intersections"] == 0 and nose["minNormalDot"] > 0
    assert nose["maxEdgeMm"] <= 4.0
    assert set(nose["sides"]) == {"left", "right"}
    for side in nose["sides"].values():
        assert side["samples"] >= 10
        assert np.all(np.array(side["maxSrgb"]) <= [130, 80, 70])
        assert 0.06 <= side["ao"][0] <= side["ao"][1] <= 0.12
        assert 0.88 <= side["roughness"][0] <= side["roughness"][1] <= 0.96
        assert side["maxOil"] == side["maxTransmission"] == 0


def test_runtime_bindings_and_eye_uv_rings(packed, decoded, qa):
    materials = {m["name"]: m for m in packed.data["materials"]}
    data = packed.data

    def map_name(slot):
        tex = data["textures"][slot["index"]]
        return data["images"][tex["extensions"][BASIS]["source"]]["name"]

    def color(mat):
        return map_name(mat["pbrMetallicRoughness"]["baseColorTexture"])

    skin = materials["Skin"]
    assert skin["extras"]["udim"] == 1001
    assert skin["extras"]["shader"] == "realistic-skin"
    assert skin["extras"]["channels"] == ["ao", "roughness", "thickness", "oil"]
    assert color(skin) == "skin_albedo" and map_name(skin["normalTexture"]) == "skin_normal"
    assert (
        map_name(skin["occlusionTexture"])
        == map_name(skin["pbrMetallicRoughness"]["metallicRoughnessTexture"])
        == "skin_orm_sss"
    )
    assert skin["pbrMetallicRoughness"]["metallicFactor"] == 0
    assert {materials[k]["extras"]["udim"] for k in ORAL} == {1006, 1007}
    assert all(color(materials[k]) == ("tongue" if k == "Tongue" else "teeth_gums") for k in ORAL)
    for name in ORAL:
        surface = materials[name]["pbrMetallicRoughness"]
        assert surface["metallicFactor"] == 0
        gloss = materials[name]["extensions"]["KHR_materials_specular"]["specularFactor"]
        if name == "Tongue":
            assert surface["roughnessFactor"] == pytest.approx(0.345) and gloss == pytest.approx(0.24)
        else:
            assert surface["roughnessFactor"] == pytest.approx(0.235) and gloss == pytest.approx(0.59)
    assert set(materials).isdisjoint({"StudioKnit", "StudioRib"})
    for key in ("StudioCrepe", "StudioHem"):
        mat = materials[key]
        assert color(mat) == "studio_crepe" and map_name(mat["normalTexture"]) == "studio_crepe_normal"
        assert mat["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(0.52)
        assert mat["normalTexture"]["scale"] == pytest.approx(0.57)
    eyes = qa["runtimeHints"]["eyes"]
    assert qa["runtimeHints"]["skin"]["oralLiningUvRect"] == [0.866, 0, 1, 0.063]
    assert eyes["irisUvCenter"] == [0.5, 0.5] and 0.34 < eyes["irisUvRadius"] < 0.38
    assert eyes["irisUvLinear"] is True and eyes["bakedLidShadow"] is False
    _, bind = hierarchy(decoded.data["nodes"])
    assert materials["Eye_TearLine"]["extras"]["shader"] == "createRealisticTearLineMaterial"
    assert materials["Eye_TearLine"]["alphaMode"] == "BLEND"
    assert materials["Eye_Caruncle"]["extras"]["binding"] == "lid margins"
    for i, (s, name) in enumerate((("L", "leftEye"), ("R", "rightEye"))):
        iris = materials["Eye_Interior_" + s]
        cornea = materials["Eye_Cornea_" + s]
        assert color(iris) == "eye_" + s
        assert iris["extras"]["shader"] == "realistic-eye"
        assert iris["extras"]["udim"] == 1002 + 2 * i and cornea["extras"]["udim"] == 1003 + 2 * i
        assert iris["extras"]["gazeBone"] == name
        assert (
            cornea["alphaMode"] == "BLEND" and cornea["extras"]["shader"] == "createRealisticCorneaMaterial"
        )
        assert cornea["extras"]["ior"] == pytest.approx(1.376)
        for k in ("irisUvLinear", "bakedLidShadow"):
            assert iris["extras"][k] is eyes[k]
        for k in ("irisUvCenter", "irisUvRadius"):
            assert iris["extras"][k] == eyes[k] == data["meshes"][0]["extras"][k]
        interior = streams(decoded, draws(decoded, "Head")["Eye_Interior_" + s])
        r = np.linalg.norm(interior["TEXCOORD_0"] - eyes["irisUvCenter"], axis=1)
        assert r.min() < 1.0e-6 and np.sum(np.isclose(r, eyes["irisUvRadius"], atol=2.0e-5)) >= 16
        joint = next(j for j, node in enumerate(decoded.data["nodes"]) if node["name"] == name)
        pivot = bind[joint, :3, 3]
        disk = r < eyes["irisUvRadius"] + 1.0e-5
        xy = (interior["POSITION"][disk, :2] - pivot[:2]) * 1000
        uv = (interior["TEXCOORD_0"][disk] - eyes["irisUvCenter"]) / eyes["irisUvRadius"]
        assert len(xy) >= 128
        np.testing.assert_allclose(xy, uv * [5.55, -5.55], atol=0.001)
        shell = streams(decoded, draws(decoded, "Head")["Eye_Cornea_" + s])
        points = (shell["POSITION"] - pivot) * 1000
        apex = points[points[:, 2].argmax()]
        np.testing.assert_allclose(apex[:2], 0, atol=0.001)
        sphere = np.median(np.linalg.norm(points, axis=1))
        assert 11.5 < sphere < 12.5 and 1.0 < apex[2] - sphere < 1.3
        # Independent sagittal reconstruction of the cap from the pole
        # and an annulus just inside the curvature transition.
        rho = np.linalg.norm(points[:, :2], axis=1)
        sel = (rho > 3) & (rho < 5.3) & (points[:, 2] > 0)
        depth = apex[2] - points[sel, 2]
        fitted = (rho[sel] ** 2 + depth**2) / (2 * depth)
        assert len(fitted) >= 24 and 8 <= fitted.min() <= fitted.max() <= 8.5
    for k in FIBERS:
        assert materials[k]["doubleSided"] and materials[k]["alphaMode"] == "BLEND"
        assert materials[k]["extras"]["binding"] == "barycentric"
        if k.startswith("Eyelash"):
            assert materials[k]["extensions"]["KHR_materials_specular"]["specularFactor"] == pytest.approx(
                0.24
            )
            rough = 0.79 if "Upper" in k else 0.76
            assert materials[k]["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(rough)
    for k in qa["runtimeHints"]["hair"]["materials"]:
        mat = materials[k]
        assert mat["extras"]["shader"] == "avatar-hair" and mat["extras"]["proxyNormal"] == "_PROXY_NORMAL"
        assert mat["alphaMode"] == "MASK" and mat["doubleSided"] and 0 < mat["alphaCutoff"] < 0.5
        assert color(mat) == "hair_blonde_albedo"
        assert mat["extras"]["vertexColors"] == (k == "HairScalp")
        assert mat["extras"]["castShadow"] == (k in qa["runtimeHints"]["hair"]["shadowCasters"])
        assert map_name(mat["normalTexture"]) == "hair_blonde_flow"
        assert map_name(mat["occlusionTexture"]) == "hair_blonde_depth"
        assert mat["normalTexture"]["scale"] == 0 and mat["extras"]["rootDirection"] == "+V"


def test_meniscus_full_uv_span_and_concave_circular_normals(decoded):
    tear = streams(decoded, draws(decoded, "Head")["Eye_TearLine"])
    a, b, c = tear["POSITION"].reshape(-1, 3, 3).transpose(1, 0, 2)
    assert np.median(np.linalg.norm(b - 0.5 * (a + c), axis=1)) > 0.00005
    n = tear["NORMAL"].reshape(-1, 3, 3)
    arc = np.arccos(np.clip((n[:, 0] * n[:, 2]).sum(1), -1, 1))
    v = tear["TEXCOORD_0"][:, 1].reshape(-1, 3)
    np.testing.assert_array_equal(v, np.tile([0.0, 0.5, 1.0], (len(a), 1)))
    assert 88 < np.degrees(arc).min() <= np.degrees(arc).max() < 94
    inward = 0.5 * (a + c) - b
    assert np.all((inward * n[:, 1]).sum(1) > 0)
    # Normals of a circular capillary section meet at one center.
    radius = np.linalg.norm(c - a, axis=1) / (2 * np.sin(arc / 2))
    centers = tear["POSITION"].reshape(-1, 3, 3) + n * radius[:, None, None]
    assert np.linalg.norm(centers - centers[:, 1:2], axis=2).max() < 0.000001


def test_skinning_primitive_integrity_and_uv_seam(decoded, qa):
    joints = [decoded.data["nodes"][i]["name"] for i in decoded.data["skins"][0]["joints"]]
    by_name = {}
    weighted = set()
    for mesh in decoded.data["meshes"]:
        for key, p in draws(decoded, mesh["name"]).items():
            by_name[key] = a = streams(decoded, p)
            xyz = a["POSITION"]
            assert all(np.isfinite(v).all() and len(v) == len(xyz) for v in a.values())
            assert np.max(np.abs(xyz)) < 2.0
            tri = decoded.array(p["indices"]).reshape(-1, 3)
            assert tri.min() >= 0 and tri.max() < len(xyz)
            assert np.all(tri != np.roll(tri, 1, axis=1))
            assert len(tri) == qa["byMesh"][mesh["name"]][key]["triangles"]
            assert a["WEIGHTS_0"].shape == (len(xyz), 4)
            assert np.all(a["WEIGHTS_0"] >= 0)
            np.testing.assert_allclose(a["WEIGHTS_0"].sum(1), 1.0, atol=1.0e-6)
            assert a["JOINTS_0"].max() < len(joints)
            weighted.update(joints[i] for i in np.unique(a["JOINTS_0"][a["WEIGHTS_0"] > 0]))
            np.testing.assert_allclose(np.linalg.norm(a["NORMAL"], axis=1), 1.0, atol=1.0e-4)
            if "TANGENT" in a:
                t = a["TANGENT"][:, :3]
                np.testing.assert_allclose((a["NORMAL"] * t).sum(1), 0.0, atol=2.0e-4)
                np.testing.assert_allclose(np.linalg.norm(t, axis=1), 1.0, atol=1.0e-4)
                assert np.all(np.abs(a["TANGENT"][:, 3]) == 1.0)
            if key in EYES:
                target = "leftEye" if key.endswith("_L") else "rightEye"
                assert np.all(a["JOINTS_0"][a["WEIGHTS_0"] > 0] == joints.index(target))
    # Preserve the parent chain and the VRM forearm/hand endpoints used by wave.
    assert set(joints) - weighted == {
        "root",
        "hips",
        "spine",
        "leftLowerArm",
        "leftHand",
        "rightLowerArm",
        "rightHand",
    }
    skin = by_name["Head"]
    neck = by_name["Neck"]
    scalp = {}
    duplicates = 0
    for i, vertex in enumerate(skin["POSITION"]):
        # In the closed mouth, opposite lip margins share coordinates
        # intentionally. They are different surfaces, not a UV seam.
        if vertex[2] > 0.065 and 1.49 < vertex[1] < 1.54:
            continue
        j = scalp.setdefault(vertex.tobytes(), i)
        if j != i:
            np.testing.assert_array_equal(skin["NORMAL"][i], skin["NORMAL"][j])
            duplicates += 1
    assert duplicates > 0
    seam = 0
    motion = targets(decoded, draws(decoded, "Head")["Head"])
    # Both sides of the center-back UV split must have a matching frame.
    split = {
        (xyz.tobytes(), uv.tobytes()): i
        for i, (xyz, uv) in enumerate(zip(skin["POSITION"], skin["TEXCOORD_0"], strict=True))
    }
    for j, vertex in enumerate(neck["POSITION"]):
        if vertex.tobytes() not in scalp:
            continue
        i = split[vertex.tobytes(), neck["TEXCOORD_0"][j].tobytes()]
        for k in ("NORMAL", "TANGENT", "JOINTS_0", "WEIGHTS_0"):
            np.testing.assert_array_equal(skin[k][i], neck[k][j])
        assert not np.any(motion[:, i])
        seam += 1
    assert seam >= qa["anatomy"]["seams"]["neckVertices"] > 80
    assert qa["anatomy"]["seams"]["normalDisagreement"] == 0.0


def test_boat_neck_is_closed_to_head_skin(decoded, qa):
    # Count directed edges on the decoded floats. A UV split can duplicate
    # vertices, but it must leave neither an open edge nor a reversed face.
    def edges(primitive):
        a = streams(decoded, primitive)
        keys = [v.tobytes() for v in a["POSITION"]]
        f = decoded.array(primitive["indices"]).reshape(-1, 3)
        return Counter((keys[i], keys[j]) for tri in f for i, j in zip(tri, tri[[1, 2, 0]], strict=True))

    def boundary(directed):
        return {(i, j) for i, j in directed if (j, i) not in directed}

    boat = qa["anatomy"]["boatNeck"]
    parts = draws(decoded, "Body_Bust")
    throat, binding, shell = (edges(parts[key]) for key in ("Neck", "Collar", "Body_Bust"))
    assert len(boundary(shell)) == boat["hemBodyJoin"] == boat["neckHemJoin"] > 80
    assert len(boundary(binding)) == boat["pairedHemEdges"] == 2 * boat["hemBodyJoin"]
    combined = throat + binding + shell
    assert set(combined.values()) == {1}
    head = boundary(edges(draws(decoded, "Head")["Head"]))
    rim = boundary(combined)
    assert len(rim) == boat["pairedHeadNeckEdges"] == qa["anatomy"]["seams"]["neckVertices"]
    assert all((j, i) in head for i, j in rim)


def test_strand_handedness_proxy_normals_and_spring_influence(packed, decoded):
    springs = packed.data["extensions"]["VRMC_springBone"]["springs"]
    roots = {s["joints"][0]["node"] for s in springs}
    weighted = set()
    for key, p in draws(decoded, "Hair").items():
        a = streams(decoded, p)
        ids = np.unique(a["JOINTS_0"][a["WEIGHTS_0"] > 0])
        weighted.update(decoded.data["skins"][0]["joints"][i] for i in ids)
        if key == "Hair_Scalp":
            alpha = a["COLOR_0"][:, 3]
            assert alpha.min() < 0.1 and alpha.max() == 1.0 and np.any((alpha > 0) & (alpha < 1))
        np.testing.assert_allclose(np.linalg.norm(a["_PROXY_NORMAL"], axis=1), 1.0, atol=1.0e-4)
        assert np.all((a["TEXCOORD_0"] >= 0) & (a["TEXCOORD_0"] <= 1))
        # dP/dV is the strand direction used by the hair lighting model.
        f = decoded.array(p["indices"]).reshape(-1, 3)
        x, y, z = a["POSITION"][f].transpose(1, 0, 2)
        u, v, w = a["TEXCOORD_0"][f].transpose(1, 0, 2)
        du, dv = (v - u).T
        eu, ev = (w - u).T
        det = du * ev - eu * dv
        along = (du[:, None] * (z - x) - eu[:, None] * (y - x)) * np.sign(det[:, None])
        bitangent = np.cross(a["NORMAL"], a["TANGENT"][:, :3]) * a["TANGENT"][:, 3:]
        alignment = np.sum(along * bitangent[f].mean(1), axis=1)
        assert np.mean(alignment[np.abs(det) > 1.0e-12] > 0) > 0.998
    assert roots <= weighted


def test_plates_activate_studio_crease_masks_on_the_posed_side():
    from avatar_portrait_gnm._gnm_plates import crease_weights

    pose = {"mouthSmileLeft": 0.8, "eyeSquintLeft": 0.6, "browInnerUp": 0.3, "browDownRight": 0.7}
    assert crease_weights(pose, "Left") == (0.8, 0, 0.3, 0.6)
    assert crease_weights(pose, "Right") == (0, 0.7, 0.3, 0)
    assert crease_weights({}, "Right") == (0, 0, 0, 0)


def test_crown_probe_rejects_an_invisible_bridge(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from avatar_portrait_gnm import _gnm_detail

    monkeypatch.setattr(_gnm_detail, "DECODED", tmp_path)
    monkeypatch.setattr(_gnm_detail, "Frame", lambda: SimpleNamespace(local=lambda p: p))
    Image.new("RGBA", (4, 4), (150, 120, 90, 255)).save(tmp_path / "hair_blonde_albedo.png")

    def strip(heights):
        xyz = [[x, y, -63] for x, h in zip((-60, -23, 0, 23, 60), heights, strict=True) for y in (90, h)]
        faces = [[i, i + 1, i + 2] for i in range(len(xyz) - 2)]
        return SimpleNamespace(
            material="HairScalp",
            xyz=np.array(xyz) / 1000,
            faces=np.array(faces),
            color=np.ones((len(xyz), 4)),
            uv=np.full((len(xyz), 2), 0.5),
        )

    parts = {"split": strip([109, 132, 124, 132, 109]), "bridge": strip([109, 132, 134, 132, 109])}
    parts["bridge"].color[:, 3] = 0
    assert _gnm_detail.crown_silhouette(parts)["0"]["cleftDepthMm"] > 7.5
    parts["bridge"].color[:, 3] = 1
    assert all(view["cleftDepthMm"] == 0 for view in _gnm_detail.crown_silhouette(parts).values())


def test_frontal_roots_have_a_softer_margin_than_the_back():
    from types import SimpleNamespace

    points = [[x, 0.065, z] for z in (0.023, -0.06) for x in np.linspace(0.03, 0.09, 7)]
    uv = np.column_stack((np.zeros(14), np.tile(np.linspace(0, 1, 7), 2)))
    mesh = SimpleNamespace(positions=np.repeat(points, 3, axis=0), uv=np.repeat(uv, 3, axis=0))
    color, tint = _gnm_hair._root_fade(mesh)
    front, back = color[1::3, 3].reshape(2, -1)
    assert front[0] == back[0] == 0
    assert 0 < front[1] < front[2] < front[3] < back[2] == 1
    assert np.all(np.diff(front) >= 0) and tint[0, 1] > tint[21, 1]
    np.testing.assert_array_equal(tint[:, 0], mesh.uv[:, 0])


def test_fitted_cards_clear_the_crown_and_use_one_spring_per_strip():
    scalp = Scalp(center=(0, 0.009, -0.062), radii=(0.085, 0.105, 0.10))
    guides = _gnm_hair.fitted_guides(baker.Sweep(scalp))
    meshes = curves_groom.build_groom_cards(guides, scalp, mobile=True)
    assert {_gnm_hair.HAIR_PARTS[key][0] for key in meshes} == HAIR
    for mesh in meshes.values():
        skin, outward = scalp.project(mesh.positions)
        clearance = ((mesh.positions - skin) * outward).sum(axis=1)
        assert clearance.min() >= 0.0002 - 1e-12
        a, b, c = mesh.positions[mesh.triangles].transpose(1, 0, 2)
        projected = (np.cross(b - a, c - a) * mesh.normals[mesh.triangles].mean(1)).sum(1)
        assert projected.min() > 1e-9

    locks = meshes["locks"]
    weights = _gnm_hair.drape_weights(locks)
    matrix = np.stack(list(weights.values()))
    np.testing.assert_allclose(matrix.sum(0), 1)
    assert matrix.min() >= 0 and (matrix > 0).sum(0).max() <= 4
    assert np.all(matrix.max(1) > 0)  # Every joint has support.
    influence = np.stack([sum(weights[k] for k in chain["joints"]) for chain in _gnm_hair.SPRINGS])
    starts = np.flatnonzero(np.diff(locks.uv[:, 1]) < 0) + 1
    for strip in np.split(influence, starts, axis=1):
        assert np.count_nonzero(strip.max(axis=1)) == 1
        np.testing.assert_array_equal(strip[:, :3], 0)
        np.testing.assert_allclose(strip[:, -3:].sum(0), 1)


def test_bust_skin_gaze_vrm_core_and_springs(packed, decoded, manifest, qa):
    d = packed.data
    assert len(d["skins"]) == 1
    assert all(n.get("skin") == 0 for n in d["nodes"] if "mesh" in n)
    s = d["skins"][0]
    names = [d["nodes"][i]["name"] for i in s["joints"]]
    spring_joints = {joint for chain in _gnm_hair.SPRINGS for joint in chain["joints"]}
    assert manifest["rig"]["bones"] == names and len(set(names)) == len(names) == 38
    assert manifest["rig"]["hasGazeJoints"] and UPPER | {"root", "hips"} | spring_joints == set(names)
    assert d["nodes"][s["skeleton"]]["name"] == "root"
    assert s["name"] == manifest["rig"]["standard"] == "humanoid-rig-v1-bust"
    ext = {"VRMC_vrm", "VRMC_springBone"}
    assert ext <= set(d["extensionsUsed"]) and set(qa["pack"]["vrmExtensionsPreserved"]) == ext
    errors = []
    parents, bind = hierarchy(d["nodes"])
    audit = _audit_rig(d, parents, bind, errors, bust=True)
    assert not errors and audit["zero_roll"]
    assert audit["total_skin_joints"] == len(names)
    vrm = d["extensions"]["VRMC_vrm"]
    assert vrm["specVersion"] == "1.0"
    humanoid = vrm["humanoid"]["humanBones"]
    legs = {side + bone for side in ("left", "right") for bone in ("UpperLeg", "LowerLeg", "Foot")}
    assert set(humanoid) == UPPER | {"hips"} | legs
    assert all(humanoid[bone]["node"] not in s["joints"] for bone in legs)
    for name, v in humanoid.items():
        assert d["nodes"][v["node"]]["name"] == name
    eyes = [humanoid[k]["node"] for k in ("leftEye", "rightEye")]
    assert all(parents[i] == humanoid["head"]["node"] for i in eyes)
    assert bind[eyes, 1, 3].mean() == pytest.approx(manifest["framing"]["eyeHeightM"], abs=1.0e-6)
    assert 0.05 < bind[eyes[0], 0, 3] - bind[eyes[1], 0, 3] < 0.08
    assert "VRMC_node_constraint" not in d["extensionsUsed"]
    assert all("VRMC_node_constraint" not in n.get("extensions", {}) for n in d["nodes"])
    inverse = decoded.array(decoded.data["skins"][0]["inverseBindMatrices"])
    np.testing.assert_allclose(
        bind[s["joints"]] @ inverse, np.broadcast_to(np.eye(4), inverse.shape), atol=2.0e-6
    )
    sb = d["extensions"]["VRMC_springBone"]
    assert [s["name"] for s in sb["springs"]] == manifest["rig"]["springBoneChains"]
    names = manifest["rig"]["springBoneChains"]
    assert len(set(names)) == len(names) == 7
    assert names == [chain["name"] for chain in _gnm_hair.SPRINGS]
    assert sb["specVersion"] == "1.0" and sb["colliderGroups"]
    assert {d["nodes"][collider["node"]]["name"] for collider in sb["colliders"]} == {
        "head",
        "neck",
        "upperChest",
        "leftShoulder",
        "rightShoulder",
    }
    for chain in sb["springs"]:
        assert len(chain["joints"]) >= 2
        for j in chain["joints"]:
            assert j["node"] in s["joints"] and j["stiffness"] > 0
            assert 0 <= j["dragForce"] <= 1 and j["hitRadius"] > 0
        linked = set()
        for k in chain["colliderGroups"]:
            assert 0 <= k < len(sb["colliderGroups"])
            linked.update(sb["colliderGroups"][k]["colliders"])
        assert linked == set(range(len(sb["colliders"])))


def test_only_upper_body_studies_have_finite_looping_rotations(decoded, manifest, qa):
    data = decoded.data
    assert manifest["clips"] == CLIPS == [a["name"] for a in data["animations"]]
    assert list(qa["clips"]) == CLIPS and qa["locomotionClips"] == 0
    for anim in data["animations"]:
        active = set()
        stats = qa["clips"][anim["name"]]
        assert stats["maxSeamGapMm"] < 0.001 and stats["yokeIntersections"] == 0
        for entry in anim["channels"]:
            target = entry["target"]
            joint = data["nodes"][target["node"]]["name"]
            assert target["node"] in data["skins"][0]["joints"]
            assert target["path"] == "rotation" and joint in UPPER and joint not in active
            assert not joint.endswith("Eye")
            active.add(joint)
            sampler = anim["samplers"][entry["sampler"]]
            assert sampler.get("interpolation", "LINEAR") == "LINEAR"
            t = decoded.array(sampler["input"])
            q = decoded.array(sampler["output"])
            assert len(t) == len(q) == stats["samples"] > 12
            assert t[0] == 0 and t[-1] == pytest.approx(stats["durationSeconds"])
            np.testing.assert_allclose(np.diff(t), 1 / 30, atol=6.0e-7)
            assert q.shape == (len(t), 4) and np.isfinite(q).all()
            np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0, atol=2.0e-6)
            np.testing.assert_array_equal(q[0], q[-1])
            assert np.max(np.abs(q[:, :3])) > 1.0e-6
            assert np.min(np.sum(q[1:] * q[:-1], axis=1)) > 0.99
        assert {"chest", "neck", "head"} <= active
        if anim["name"] == "wave":
            assert {"rightUpperArm", "rightLowerArm", "rightHand"} <= active


def test_paired_triangle_distance_handles_skew_parallel_and_piercing_edges():
    # Vertex-only distances miss each of these contacts, including the
    # interior crossing of two coplanar edges with no enclosed vertices.
    base = [[-3, 0, 0], [3, 0, 0], [0, 4, 0]]
    cases = [
        ([[0, 1, -2], [0, 1, 2], [5, 1, 2]], 0.0),
        ([[-3, 3, 0], [3, 3, 0], [0, -1, 0]], 0.0),
        ([[0, 1, 0], [0, 2, 0], [1, 1, 0]], 0.0),
        ([[0, -2, 1.5], [0, 2, 1.5], [0, 0, 2.5]], 1.5),
        ([[0, 1, 2], [0, 2, 3], [1, 1, 3]], 2.0),
        ([[-2, -3, 0], [2, -3, 0], [1, -5, 0]], 3.0),
        ([[0, -1, 0]] * 3, 1.0),
    ]
    right, distance = zip(*cases, strict=True)
    left = np.tile(np.array(base, dtype=float), (len(right), 1, 1))
    for a, b in [(left, np.asarray(right)), (np.asarray(right), left[:, ::-1])]:
        np.testing.assert_allclose(baker.triangle_distance_squared(a, b), np.square(distance), atol=1e-12)
    # Closest points strictly inside two skew edges, outside both faces.
    a = np.array([[[-3, 0, 0], [3, 0, 0], [0, 3, -1]]])
    b = np.array([[[0, -3, 2], [0, 3, 2], [1, 0, 5]]])
    np.testing.assert_allclose(baker.triangle_distance_squared(a, b), [4.0])


def test_seam_contact_excludes_only_the_joined_triangles():
    from avatar_portrait_gnm.portrait_face import surface_clearance

    a = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
    b = np.array([[[0, 0, 0], [0, 0, 1], [-1, 0, 0]], [[0.2, 0.2, 1], [0.2, 0.2, -1], [1, 0, 1]]])
    indices = np.array([[0, 1, 2]]), np.array([[0, 3, 4], [5, 6, 7]])
    assert surface_clearance(a, b) == (0, 2)
    assert surface_clearance(a, b, topology=indices) == (0, 1)


def test_continuous_incisal_edges_and_jaw_coupled_lower_arch(decoded):
    parts = draws(decoded, "Head")
    for upper in (True, False):
        arch = parts["Teeth_Gums_Upper" if upper else "Teeth_Gums_Lower"]
        attrs = streams(decoded, arch)
        xyz = attrs["POSITION"].astype(float) * 1000
        uv = attrs["TEXCOORD_0"]
        # Locate the incisal edge by its UV band. Adjacent crowns share
        # vertices so that the scallops cannot open up into black wedges.
        crest = np.flatnonzero(np.isclose(uv[:, 1], 0.88))
        crest = crest[np.argsort(uv[crest, 0])]
        assert len(crest) > 30
        triangles = decoded.array(arch["indices"]).reshape(-1, 3)
        edges = np.vstack([triangles[:, [j, (j + 1) % 3]] for j in range(3)])
        for a, b in itertools.pairwise(crest):
            assert np.count_nonzero((edges[:, 0] == a) & (edges[:, 1] == b)) == 1
            assert np.count_nonzero((edges[:, 0] == b) & (edges[:, 1] == a)) == 1
        motion = targets(decoded, arch).astype(float) * 1000
        if upper:
            assert not motion.any()
            continue
        # The central incisors read as one smooth row. The rear returns
        # sit low enough that a turn cannot reveal a tall, isolated tip.
        middle = crest[np.abs(uv[crest, 0] - 0.5) < 0.10]
        assert np.ptp(xyz[middle, 1]) < 0.5
        assert np.max(xyz[crest[[0, -1]], 1]) < np.mean(xyz[middle, 1]) - 3.5
        before = np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1)
        for key in ("jawOpen", "jawLeft", "jawRight", "jawForward", "tongueOut"):
            shifted = xyz + motion[CHANNELS.index(key)]
            after = np.linalg.norm(shifted[edges[:, 0]] - shifted[edges[:, 1]], axis=1)
            np.testing.assert_allclose(after, before, rtol=0, atol=0.0001)
        opening = motion[CHANNELS.index("jawOpen"), middle]
        assert np.all((-20 < opening[:, 1]) & (opening[:, 1] < -17))
        assert np.all(opening[:, 2] < -6)


def test_tongue_root_follows_the_floor_in_every_target_and_bone(decoded):
    parts = draws(decoded, "Head")
    tongue, shell = (streams(decoded, parts[name]) for name in ("Tongue", "Head"))
    roots = np.where(tongue["TEXCOORD_0"][:, 1] < 0.015)[0]
    assert len(roots) == 7
    distance = np.linalg.norm(tongue["POSITION"][roots, None] - shell["POSITION"][None], axis=-1)
    ids = np.argmin(distance, axis=1)
    assert len(np.unique(ids)) == len(roots)
    for key in ("POSITION", "WEIGHTS_0", "JOINTS_0"):
        np.testing.assert_array_equal(tongue[key][roots], shell[key][ids])
    np.testing.assert_array_equal(
        targets(decoded, parts["Tongue"])[:, roots], targets(decoded, parts["Head"])[:, ids]
    )
    for prim, chain in [(parts["Head"], ids), (parts["Tongue"], roots)]:
        faces = decoded.array(prim["indices"]).reshape(-1, 3)
        edges = {tuple(sorted(edge)) for i in range(3) for edge in faces[:, [i, (i + 1) % 3]]}
        assert all(tuple(sorted((a, b))) in edges for a, b in itertools.pairwise(chain))


def test_lip_piercing_probe_distinguishes_contact_from_crossings():
    from avatar_portrait_gnm._gnm_qa import _self_crossings

    faces = np.array([[0, 1, 2], [3, 4, 5]])
    xyz = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 0], [2, 0, 0], [0.5, 0.5, 1.0]])
    assert _self_crossings(xyz, faces) == 0  # Two distinct loops share a closed edge.
    xyz[3] = [0.5, 0.5, -1.0]
    assert _self_crossings(xyz, faces) > 0
    assert _self_crossings(xyz, faces[::-1, ::-1]) > 0


def test_reduced_cheek_diagonal_preserves_loop_and_uv_boundaries():
    from avatar_portrait_gnm._gnm_lips import condition_cheeks

    # A nearly straight turn at vertex 2 makes the broad cheek triangle
    # collapse under pressure if the decimator's 0-1 edge survives.
    uv = np.array([[0, 0.5], [1, 0.5], [0.5, 0.52], [0.5, 0.0]])
    xyz = np.c_[uv, np.zeros(4)] * 0.01
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    allowed = np.ones(4, bool)
    for fixed, near, chart in (
        (allowed & (np.arange(4) != 2), xyz[:1], uv),
        (allowed, xyz[:1] + 0.04, uv),
        (allowed, xyz[:1], uv[[0, 2, 1, 3]]),
    ):
        unchanged = faces.copy()
        condition_cheeks(xyz, unchanged, chart, fixed, near)
        np.testing.assert_array_equal(unchanged, faces)
    condition_cheeks(xyz, faces, uv, allowed, xyz[:1])
    assert set(faces[0]) & set(faces[1]) == {2, 3}
    a, b, c = xyz[faces].transpose(1, 0, 2)
    assert (np.cross(b - a, c - a)[:, 2] > 0).all()


def test_lip_support_spreads_combined_load_without_moving_contact_knots():
    from avatar_portrait_gnm._gnm_lips import _fit_support

    # Two individually safe pulls invert a cheek triangle together.
    # The first edge belongs to the fitted margin and stays constrained.
    xyz = np.array([[0.0, 0, 0], [2.0, 0, 0], [1.0, 1, 0]])
    fan = np.array([[0, 1, 2]])
    fixed = np.array([0, 1])
    motion = np.zeros((3, 3, 3))
    motion[:2, 2, 1] = -0.65
    motion[2, :, 2] = 0.4
    original = motion.copy()
    assert np.all(xyz[2, 1] + motion[:, 2, 1] > 0)
    assert xyz[2, 1] + motion[:, 2, 1].sum() < 0
    _fit_support(xyz, motion, fan, np.array([True]), fixed)
    np.testing.assert_array_equal(motion[:, fixed], original[:, fixed])
    np.testing.assert_array_equal(motion[2], original[2])
    np.testing.assert_array_equal(motion[0], motion[1])
    assert xyz[2, 1] + motion[:, 2, 1].sum() > 0
    safe = motion.copy()
    _fit_support(xyz, motion, fan, np.array([True]), fixed)
    np.testing.assert_array_equal(motion, safe)


def test_decoded_mouth_winding_through_articulation(decoded, qa):
    """Use only exported positions and UVs to detect a reversed strip.

    This volume caught all 46 lower-lip reversals in the original asset,
    including the first two at 13% opening. Keep the same volume through
    the entire motion by selecting the triangles once in bind space.
    """
    skin = draws(decoded, "Head")["Head"]
    attrs = streams(decoded, skin)
    p = attrs["POSITION"].astype(float) * 1000
    delta = targets(decoded, skin).astype(float) * 1000
    triangles = decoded.array(skin["indices"]).reshape(-1, 3)
    x, y, z = p.T
    outer = (abs(x) < 39) & (y > 1492) & (y < 1531) & (z > 93) & (attrs["TEXCOORD_0"][:, 1] > 0.1)
    faces = triangles[outer[triangles].all(1)]
    assert len(faces) >= 850

    def cross(xyz):
        a, b, c = xyz[faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    rest = cross(p)
    assert (rest[:, 2] > 0).all()
    jaw = delta[CHANNELS.index("jawOpen")]
    press = delta[CHANNELS.index("mouthClose")]
    poses = dict(zip(CHANNELS, delta, strict=True))
    poses.update(
        {
            name: sum(w * delta[CHANNELS.index(k)] for k, w in expr.items())
            for name, expr in qa["arkit"]["visemes"].items()
        }
    )
    poses["matchedFull"] = jaw + press

    def signed(area):
        return np.stack([area[:, 2], (area * rest).sum(1)])

    start = signed(rest)
    for name, offset in poses.items():
        # Each signed projection is quadratic along a linear morph.
        # Check the endpoints and the stationary point of every face.
        mid, end = signed(cross(p + 0.5 * offset)), signed(cross(p + offset))
        a = 2 * (start + end - 2 * mid)
        b = end - start - a
        t = np.divide(-b, 2 * a, out=np.zeros_like(a), where=a > 0).clip(0, 1)
        assert (end > 0).all() and (start + t * (b + t * a) > 0).all(), name


def _lip_pairs(skin, delta):
    """Recover the opposing wet edges from geometry and morphs alone."""
    unique, index, counts = np.unique(skin, axis=0, return_inverse=True, return_counts=True)
    # Two opposing edges times two UV copies. Check the complete trajectories
    # at the join before measuring the aperture at every physical pair.
    candidates = np.where(
        (counts == 4) & (unique[:, 2] > 0.080) & (unique[:, 1] > 1.496) & (unique[:, 1] < 1.531)
    )[0]
    # The native 30/28-edge split has 27 paired interior knots. Two
    # additional upper samples sit halfway along lower segments.
    assert len(candidates) == 27
    trajectories = []
    for k in candidates:
        ids = np.flatnonzero(index == k)
        _, idx, copies = np.unique(delta[:, ids], axis=1, return_index=True, return_counts=True)
        np.testing.assert_array_equal(copies, [2, 2])
        trajectories.append(ids[idx])
    pairs = np.asarray(trajectories)
    jaw = delta[CHANNELS.index("jawOpen")]
    pair = np.arange(len(pairs))
    top = jaw[pairs, 1].argmax(axis=1)
    upper, lower = pairs[pair, top], pairs[pair, 1 - top]
    return upper, lower


def test_lower_lip_roll_from_decoded_skin(decoded):
    """Check the visible folds and recover the pressed roll without GNM vertex IDs."""
    from avatar_portrait_gnm._gnm_plates import EXPRESSIONS, VISEMES
    from avatar_rig_kit._portrait import normals, transported_normals

    prim = draws(decoded, "Head")["Head"]
    attrs = streams(decoded, prim)
    skin = attrs["POSITION"].astype(float)
    x, y, z = skin.T * 1000
    nx = attrs["NORMAL"][:, 0]
    band = (y >= 1505) & (y <= 1513) & (z > 110)
    central = band & (abs(x) <= 10)
    assert np.count_nonzero(central & (abs(x) >= 5)) >= 12
    assert abs(nx[central]).max() <= 0.68

    # The third fold lands on the upper rim at full press. Pair its
    # stations about the actual seam center, slightly off the world axis.
    delta = targets(decoded, prim).astype(float)
    upper, _ = _lip_pairs(skin, delta)
    center = np.median(x[upper])
    knots = upper[abs(x[upper] - center) <= 10]
    closed = skin + delta[CHANNELS.index("mouthClose")]
    candidates = np.flatnonzero(band)
    gap = np.linalg.norm(closed[knots, None] - closed[candidates], axis=2)
    roll = candidates[gap.argmin(1)]
    assert len(roll) >= 7 and gap.min(1).max() < 1e-6
    np.testing.assert_allclose(z[roll], z[roll[::-1]], atol=0.01)
    n = attrs["NORMAL"][roll]
    np.testing.assert_allclose(n, n[::-1] * [-1, 1, 1], atol=0.01)
    assert (abs(np.diff(z[roll])) < 1.25 * np.diff(x[roll])).all()
    steps = np.diff(nx[roll])
    assert ((0 < steps) & (steps < 0.20)).all()

    # Track the same tissue vertically as the jaw opens, including
    # lateral stations that move into the central band during a pucker.
    faces = decoded.array(prim["indices"]).reshape(-1, 3)
    rest = normals(skin, faces)
    for name, pose in (EXPRESSIONS | VISEMES).items():
        posed = skin + sum(delta[CHANNELS.index(k)] * weight for k, weight in pose.items())
        moved = transported_normals(rest, normals(posed, faces), attrs["NORMAL"])
        assert abs(moved[band & (abs(posed[:, 0]) <= 0.010), 0]).max() <= 0.68, name


def test_commissure_arcs_and_inner_wall_from_decoded_uvs(decoded, qa):
    """Recover the two unequal arches and both returns without source vertex labels."""
    prim = draws(decoded, "Head")["Head"]
    attrs = streams(decoded, prim)
    p = attrs["POSITION"].astype(float) * 1000
    motion = targets(decoded, prim).astype(float) * 1000

    def ring(radii):
        q = (attrs["TEXCOORD_0"] - [0.927, 0.034]) / radii
        ids = np.flatnonzero(abs(np.linalg.norm(q, axis=1) - 1) < 2.0e-5)
        assert len(ids) == 58
        phase = np.arctan2(q[ids, 1], q[ids, 0]) / np.pi % 2
        phase[phase > 2 - 1.0e-5] = 0
        order = phase.argsort()
        return ids[order], phase[order]

    wet, s = ring([0.036, 0.012])
    wall, t = ring([0.021, 0.007])
    np.testing.assert_allclose(t, s, atol=1.0e-6)
    np.testing.assert_allclose(s[[0, 30]], [0, 1], atol=1.0e-6)
    # At rest the opposing arches coincide. Distinguish the UV duplicates
    # from genuine opposing contacts by their jaw trajectories.
    jaw = motion[CHANNELS.index("jawOpen")]
    dry = np.flatnonzero(attrs["TEXCOORD_0"][:, 1] > 0.1)
    lookup = {(tuple(p[i]), tuple(jaw[i])): i for i in dry}
    edge = [lookup[tuple(p[i]), tuple(jaw[i])] for i in wet]
    np.testing.assert_array_equal(attrs["NORMAL"][edge], attrs["NORMAL"][wet])
    np.testing.assert_array_equal(motion[:, edge], motion[:, wet])
    for tip, side, sign in ((0, "Left", 1), (30, "Right", -1)):
        near = np.array([tip - 1, tip, tip + 1])
        for name in ("mouthPucker", "mouthFunnel", "mouthStretch" + side):
            action = motion[CHANNELS.index(name)]
            np.testing.assert_allclose(action[wall[near]], action[wet[near]], atol=0.001)
        smile = motion[CHANNELS.index("mouthSmile" + side)]
        np.testing.assert_allclose(smile[wall[tip]], smile[wet[tip]], atol=0.001)
        assert (smile[wall[near], :2] * [sign, 1] > 0).all()  # both halves lift and pull outward

    poses = [*qa["arkit"]["visemes"].values(), {"jawOpen": 1}]
    poses += [
        {"jawOpen": 1, "mouthSmileLeft": 1, "mouthSmileRight": 1},
        {"jawOpen": 1, "mouthFunnel": 1, "mouthPucker": 1},
    ]
    for arc in (np.arange(31), np.r_[0, 57:29:-1]):
        ids = wet[arc]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[ids], axis=0), axis=1))]
        np.testing.assert_allclose(length / length[-1], np.minimum(s, 2 - s)[arc], atol=1.0e-5)
        for pose in poses:
            q = p[ids] + sum(w * motion[CHANNELS.index(k), ids] for k, w in pose.items())
            # The first four segments on either side used to form a sudden
            # hook even when the aperture at the center was correct.
            v = np.diff(q[:, :2], axis=0)
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            turns = (v[1:] * v[:-1]).sum(1)
            assert turns[np.r_[0:3, -3:0]].min() > math.cos(math.radians(20))


def test_blink_and_lip_contact_from_actual_vertices(decoded):
    parts = draws(decoded, "Head")
    skin = streams(decoded, parts["Head"])["POSITION"].astype(float)
    delta = targets(decoded, parts["Head"]).astype(float)
    upper, lower = _lip_pairs(skin, delta)
    unique, index = np.unique(skin, axis=0, return_inverse=True)
    jaw = delta[CHANNELS.index("jawOpen")]
    close = delta[CHANNELS.index("mouthClose")]
    pairs = np.column_stack((upper, lower))
    # Measure protrusion relative to the paired contact edge at the same
    # lateral position. The corners naturally recede behind the center.
    seam = skin[upper] * 1000
    x, y, z = skin.T * 1000
    height = y - np.interp(x, seam[:, 0], seam[:, 1])
    depth = z - np.interp(x, seam[:, 0], seam[:, 2])
    center = (abs(x) < 7) & (z > 114)
    assert 7.2 < depth[center & (height > 0) & (height < 12)].max() < 8.1
    assert 5.6 < depth[center & (height < 0) & (height > -12)].max() < 6.6
    midpoints = (skin[upper[:-1]] + skin[upper[1:]]) * 0.5
    distances = np.linalg.norm(midpoints[:, None] - unique[None, :], axis=2)
    intervals = np.flatnonzero(distances.min(1) < 0.000001)
    assert len(intervals) == 2 and intervals.sum() == len(midpoints) - 1
    for k in intervals:
        extra = np.flatnonzero(index == distances[k].argmin())
        assert len(extra) == 2
        np.testing.assert_array_equal(delta[:, extra[0]], delta[:, extra[1]])
        reference = delta[:, upper[k : k + 2]].mean(1)
        np.testing.assert_allclose(delta[:, extra[0]], reference, rtol=0, atol=1.0e-7)
    assert -0.004 < close[upper, 1].min() < -0.001
    assert 0.020 < close[lower, 1].max() < 0.024
    # With no mandibular release the inner margin tucks behind the upper
    # lip. Find the new contact independently, without the GNM strip IDs.
    closed = skin + close
    matches = np.linalg.norm(closed[upper, None] - closed[None], axis=2) < 1e-6
    # Each upper rim has two UV copies. At least one other vertex touches it.
    assert matches.sum(1).min() >= 3
    for weight in (0.25, 0.5, 0.75, 1.0):
        closed = skin + weight * (jaw + close)
        np.testing.assert_allclose(closed[upper], closed[lower], rtol=0, atol=1.0e-10)
    for key in ("mouthPressLeft", "mouthPressRight", "mouthSmileLeft", "mouthSmileRight", "mouthPucker"):
        closed += delta[CHANNELS.index(key)] * 0.4
        np.testing.assert_allclose(closed[upper], closed[lower], rtol=0, atol=1.0e-7)
    opened = skin + jaw
    gaps = np.linalg.norm(opened[pairs[:, 0]] - opened[pairs[:, 1]], axis=1)
    assert 0.022 < gaps.max() < 0.026
    assert np.median(gaps) > 0.012
    tongue = delta[CHANNELS.index("tongueOut")]
    separation = tongue[upper, 1] - tongue[lower, 1]
    assert 0.005 <= separation.max() <= 0.007
    assert (separation + 0.7 * (jaw[upper, 1] - jaw[lower, 1])).max() <= 0.028
    roll = delta[CHANNELS.index("mouthRollLower")]
    assert roll[:, 2].max() <= 1e-7 and roll[lower, 2].min() < -0.004
    center_lip = lower[np.abs(skin[lower, 0]) < 0.003]
    assert np.all((roll[center_lip, 1] > 0) & (roll[center_lip, 1] < 0.002))
    assert np.linalg.norm(roll[skin[:, 1] < 1.495], axis=1).max() < 0.0001
    for name in ("mouthUpperUp", "mouthLowerDown"):
        left, right = (delta[CHANNELS.index(name + side)] for side in ("Left", "Right"))
        # Order by the shared neutral edge. Correspondence is topological
        # because the two half-arches have different sample positions.
        np.testing.assert_allclose(left[pairs].sum(1), right[pairs[::-1]].sum(1) * [-1, 1, 1], atol=0.00025)
        assert np.max(abs(left[pairs[[0, -1]], 1])) < 0.0002
        assert np.max(abs(right[pairs[[0, -1]], 1])) < 0.0002
    # The very first segment opens on each side. A stationary four-column
    # run followed by a vertical drop would leave a sharp V at the corner.
    vertical = jaw[upper, 1] - jaw[lower, 1]
    assert (vertical > 0).all()
    assert (np.diff(vertical[:5]) > 0).all() and (np.diff(vertical[-5:]) < 0).all()
    for key in ("mouthFunnel", "mouthPucker"):
        rounded = skin + delta[CHANNELS.index(key)]
        assert np.ptp(rounded[pairs, 0]) < np.ptp(skin[pairs, 0]) - 0.004
        assert np.max(rounded[pairs, 2]) > np.max(skin[pairs, 2]) + 0.004

    lining = parts["Eye_Conjunctiva"]
    loops = baker.boundaries(decoded.array(lining["indices"]).reshape(-1, 3))
    assert len(loops) == 2
    ring_xyz = streams(decoded, lining)["POSITION"].astype(float)
    eye_moves = targets(decoded, lining).astype(float)
    blinked = eye_moves[CHANNELS.index("eyeBlinkLeft")] + eye_moves[CHANNELS.index("eyeBlinkRight")]
    for ring in loops:
        assert len(ring) == 40
        # Find the matching skin edges without using GNM source indices.
        ids = [np.argmin(np.linalg.norm(skin - x, axis=1)) for x in ring_xyz[ring]]
        np.testing.assert_allclose(skin[ids], ring_xyz[ring], atol=1.0e-7)
        np.testing.assert_allclose(delta[:, ids], eye_moves[:, ring], atol=1.0e-7)
        opened = ring_xyz[ring]
        closed = opened + blinked[ring]
        assert np.ptp(opened[:, 1]) > 0.008
        # Two shared canthi and nineteen coincident opposing pairs.
        dist = np.linalg.norm(closed[:, None] - closed[None], axis=2)
        np.fill_diagonal(dist, np.inf)
        assert np.count_nonzero(dist.min(axis=1) < 1.0e-6) == 38
        assert np.ptp(closed[:, 1]) < np.ptp(opened[:, 1]) * 0.7


def test_lower_face_range_and_bridge_isolation(decoded):
    skin = draws(decoded, "Head")["Head"]
    xyz = streams(decoded, skin)["POSITION"]
    mm = targets(decoded, skin).astype(float) * 1000
    for name in ("mouthLeft", "mouthRight"):
        assert 8.5 <= np.linalg.norm(mm[CHANNELS.index(name)], axis=1).max() <= 10.5
    shrug = mm[CHANNELS.index("mouthShrugLower")]
    assert 5.5 <= np.linalg.norm(shrug, axis=1).max() <= 7.0 and np.abs(shrug[:, 2]).max() < 2
    for name in ("mouthRollUpper", "cheekPuff", "jawOpen", "tongueOut"):
        assert np.linalg.norm(mm[CHANNELS.index(name), xyz[:, 1] > 1.56], axis=1).max() < 0.05


def test_gaze_signs_and_local_iris_control():
    for i, side in enumerate(("Left", "Right")):
        for direction, axis, expected in (
            ("Up", 1, 1.0),
            ("Down", 1, -1.0),
            ("Out", 0, 1.0 - 2 * i),
            ("In", 0, 2 * i - 1.0),
        ):
            rot = baker.gaze_rotation(np.eye(3), i, {"eyeLook" + direction + side: 1.0})
            np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1.0e-12)
            assert np.linalg.det(rot) == pytest.approx(1.0)
            assert (rot @ np.array([0.0, 0.0, 1.0]))[axis] * expected > 0.4
            np.testing.assert_array_equal(
                baker.gaze_rotation(np.eye(3), 1 - i, {"eyeLook" + direction + side: 1.0}), np.eye(3)
            )


def test_attachment_roots_follow_actual_triangles_in_every_target(decoded, qa):
    """Find the support geometrically without any private correspondence data."""
    head = draws(decoded, "Head")
    skin = head["Head"]
    xyz = streams(decoded, skin)["POSITION"].astype(float)
    morph = targets(decoded, skin).astype(float)
    faces = decoded.array(skin["indices"]).reshape(-1, 3)
    lo, hi = xyz[faces].min(1) - 1.0e-6, xyz[faces].max(1) + 1.0e-6
    checked = 0
    for name in sorted(FIBERS):
        part = head[name]
        coords = streams(decoded, part)
        roots = np.flatnonzero(coords["TEXCOORD_0"][:, 1] < 0.01)
        assert len(roots) == qa["anatomy"]["follicles"][name]["roots"]
        motion = targets(decoded, part).astype(float)
        for k in roots:
            p = coords["POSITION"][k].astype(float)
            found = False
            for tri in faces[((lo <= p) & (p <= hi)).all(1)]:
                points = xyz[tri]
                uv = np.linalg.lstsq((points[1:] - points[0]).T, p - points[0], rcond=None)[0]
                weights = np.r_[1 - uv.sum(), uv]
                if min(weights) < -0.001 or np.linalg.norm(weights @ points - p) > 2.0e-7:
                    continue
                # A root at a corner can have several valid support triangles.
                # The same coordinates must explain all 52 deltas at once.
                err = np.linalg.norm(weights @ morph[:, tri] - motion[:, k], axis=1)
                if err.max() < 1.0e-6:
                    found = True
                    break
            assert found, (name, k)
            checked += 1
    assert checked == 130


def test_portrait_eye_contours_on_both_calibrated_panels(decoded, qa):
    """Check the real aperture and optical pole independently of the GNM fitter."""
    head = draws(decoded, "Head")
    lining = head["Eye_Conjunctiva"]
    positions = streams(decoded, lining)["POSITION"].astype(float)
    loops = baker.boundaries(decoded.array(lining["indices"]).reshape(-1, 3))
    eyes = qa["runtimeHints"]["eyes"]
    front, right = qa["identity"]["independentCameras"]

    def project(xyz, camera):
        k = np.array(camera["K"])
        xyz = xyz @ np.array(camera["worldR"]).T + camera["worldTMeters"]
        return xyz[..., :2] * k[0, 0] + k[:2, 2]

    # Independently traced in reference_front_side.jpg, in subject order.
    # Heights at 30%, the pupil and 70% run from medial to temporal.
    traces = (
        ("R", [254.8, 434.7], [313.2, 455.7], [201.2, 438.7], [27.8, 36.7, 34.2]),
        ("L", [506.7, 435.1], [447.1, 455.2], [559.7, 439.0], [28.0, 36.8, 34.1]),
    )
    medials, depths = [], []
    scale = front["K"][0][0] / 1000
    side_scale = right["K"][0][0] / 1000
    for key, center, inner, outer, heights in traces:
        interior = streams(decoded, head["Eye_Interior_" + key])
        r = np.linalg.norm(interior["TEXCOORD_0"] - eyes["irisUvCenter"], axis=1)
        iris = project(interior["POSITION"], front)
        pupil = iris[r.argmin()]
        limbus = iris[np.isclose(r, eyes["irisUvRadius"], atol=1e-5)]
        assert np.max(abs(pupil - center)) / scale < 0.5
        assert abs(np.ptp(limbus[:, 0]) / scale - 11.2) < 0.5
        loop = min(loops, key=lambda ids: abs(project(positions[ids], front)[:, 0].mean() - center[0]))
        rim = project(positions[loop], front)
        distance = abs(positions[loop, 0])
        medial, lateral = distance.argmin(), distance.argmax()
        a, b = rim[medial], rim[lateral]
        medials.append(a[0])
        assert np.max(abs(a - inner)) / scale < 0.8
        assert np.max(abs(b - outer)) / scale < 0.8
        width = abs(a[0] - b[0])
        assert abs(width - abs(inner[0] - outer[0])) / scale < 0.8
        tilt = np.arctan2(a[1] - b[1], width)
        target = np.arctan2(inner[1] - outer[1], abs(inner[0] - outer[0]))
        assert abs(np.degrees(tilt - target)) < 1.5
        other = np.roll(rim, -1, axis=0)
        for x, height in zip(
            (0.7 * a[0] + 0.3 * b[0], pupil[0], 0.3 * a[0] + 0.7 * b[0]), heights, strict=True
        ):
            cut = (rim[:, 0] <= x) != (other[:, 0] <= x)
            u, v = rim[cut], other[cut]
            ys = u[:, 1] + (x - u[:, 0]) * (v[:, 1] - u[:, 1]) / (v[:, 0] - u[:, 0])
            assert len(ys) == 2 and abs(np.ptp(ys) - height) / scale < 0.7
            if x == pupil[0]:
                assert (ys.max() - limbus[:, 1].max()) / scale <= 0.3

        cornea = streams(decoded, head["Eye_Cornea_" + key])["POSITION"]
        apex = project(cornea, right)[:, 0].max()
        depths.append(apex)
        if key == "R":
            temporal = project(positions[loop[lateral]], right)[0]
            assert abs(apex - 567.5) / side_scale < 1
            assert abs(apex - temporal - 57.5) / side_scale < 1
    assert abs(np.ptp(medials) - 133.9) / scale < 0.8
    assert np.ptp(depths) / side_scale < 0.05


def test_portrait_lower_lid_support_does_not_fold_on_squint(decoded):
    """The reduced cheek mesh must follow the lower lid without folding or pinching."""
    skin = draws(decoded, "Head")["Head"]
    xyz = (streams(decoded, skin)["POSITION"].astype(float) - baker.EYE_ANCHOR) * 1000
    motion = targets(decoded, skin).astype(float) * 1000
    faces = decoded.array(skin["indices"]).reshape(-1, 3)
    # Eye-relative millimeters below both wet margins, above the oral fan.
    x, y, z = xyz.T
    cheek = (abs(x) > 12) & (abs(x) < 58) & (y < -8) & (y > -25) & (z > -12)
    support = faces[cheek[faces].all(1)]
    assert len(support) > 40

    def areas(coords):
        a, b, c = coords[support].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    rest = areas(xyz)
    lengths = np.linalg.norm(rest, axis=1)
    for suffix in ("Left", "Right"):
        tight = motion[CHANNELS.index("eyeSquint" + suffix)]
        raised = motion[CHANNELS.index("cheekSquint" + suffix)]
        blink = motion[CHANNELS.index("eyeBlink" + suffix)]
        for action in (tight, raised, tight + raised, blink, blink + raised):
            for amount in (0.25, 0.5, 0.75, 1.0):
                posed = areas(xyz + amount * action)
                projected = (rest * posed).sum(1)
                assert (projected > 0.30 * lengths**2).all()
                assert (projected > 0.70 * lengths * np.linalg.norm(posed, axis=1)).all()


def test_portrait_closed_medial_return_follows_contact_line(decoded):
    """A welded rim alone can still expose the underside of the upper lid."""
    head = draws(decoded, "Head")
    skin, lining = head["Head"], head["Eye_Conjunctiva"]
    xyz = streams(decoded, skin)["POSITION"].astype(float) * 1000
    motion = targets(decoded, skin).astype(float) * 1000
    rims = streams(decoded, lining)["POSITION"].astype(float) * 1000
    loops = baker.boundaries(decoded.array(lining["indices"]).reshape(-1, 3))
    for key, sign in (("Left", 1), ("Right", -1)):
        loop = max(loops, key=lambda ids: sign * rims[ids, 0].mean())
        tip = rims[loop[np.argmin(abs(rims[loop, 0]))]]
        # Include the skin backing both puncta, excluding the cheek and bridge.
        x, y, z = (xyz - tip).T
        near = (abs(x) < 3) & (y > -0.75) & (y < 4) & (z > -0.25) & (z < 5.65)
        assert near.sum() > 20
        u, v, _ = (xyz[near] + motion[CHANNELS.index("eyeBlink" + key), near]).T
        residual = v - np.polyval(np.polyfit(u, v, 1), u)
        assert np.ptp(residual) < 0.25


def _visible_lining(triangles, chart, iris_uv, rim, yaw, scale):
    """Return first hits through the lid opening and the nearest underlying iris UV radius."""
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    camera = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    loop = (rim @ camera[:2].T) * scale
    origin = np.floor(loop.min(0)) - 1
    width, height = np.ceil(loop.max(0) - origin + 2).astype(int)
    opening = aperture_mask(loop - origin, (height, width))
    view = triangles @ camera.T
    rays = baker.pixels(view[:, :, :2] * scale - origin, width, height)
    y, x, face, bary = (np.concatenate(chunks) for chunks in zip(*rays, strict=True))
    depth = (bary * view[face, :, 2]).sum(1)
    nearest = np.full(opening.shape, -np.inf)
    np.maximum.at(nearest, (y, x), depth)
    assert np.isfinite(nearest[opening]).all(), yaw
    visible = opening[y, x] & (face < len(chart)) & (depth == nearest[y, x])
    # A consistent chart winding alone cannot rule out both UV axes
    # reversing in projection. Check the slopes over every visible face.
    hits = np.unique(face[visible])
    xy, tex = view[hits, :, :2], chart[hits]
    slope = np.linalg.solve(xy[:, 1:] - xy[:, :1], tex[:, 1:] - tex[:, :1])
    assert (slope[:, 0, 0] > 0).all() and (slope[:, 1, 1] < 0).all()
    # A fold can cover the slit by going too far over the iris. The
    # pigment triangles come last, so test their UVs on the same rays.
    covered = np.zeros_like(opening)
    covered[y[visible], x[visible]] = True
    pigment = face - (len(triangles) - len(iris_uv))
    behind = (pigment >= 0) & covered[y, x]
    uv = (bary[behind, :, None] * iris_uv[pigment[behind]]).sum(1)
    closest = np.linalg.norm(uv - IRIS_UV_CENTER, axis=1).min(initial=np.inf)
    return face[visible], bary[visible], closest


def test_portrait_lining_hides_rear_cap_through_gaze_and_orbit(decoded):
    """A ray reaching the back of the socket passes a background-only coverage test."""
    parts = draws(decoded, "Head")
    nodes = decoded.data["nodes"]
    _, bind = hierarchy(nodes)
    lining = "Eye_Conjunctiva"
    names = (lining, "Head", "Eye_Caruncle", "Eye_Interior_L", "Eye_Interior_R")
    xyz = {k: streams(decoded, parts[k])["POSITION"].astype(float) * 1000 for k in names}
    delta = {k: targets(decoded, parts[k]).astype(float) * 1000 for k in names}
    faces = {k: decoded.array(parts[k]["indices"]).reshape(-1, 3) for k in names}
    loops = baker.boundaries(faces[lining])
    uv = streams(decoded, parts[lining])["TEXCOORD_0"].astype(float)
    normals = streams(decoded, parts[lining])["NORMAL"].astype(float)
    assert len(uv) + len(xyz["Eye_Caruncle"]) <= 202
    # Check the entire chart, including the folds that only come into
    # view in profile. V points down, so signed UV areas are negative.
    chart = uv[faces[lining]]
    assert (np.linalg.det(chart[:, 1:] - chart[:, :1]) < 0).all()
    for i, side in enumerate(("leftEye", "rightEye")):
        center = bind[next(j for j, n in enumerate(nodes) if n["name"] == side), :3, 3] * 1000
        ring = min(loops, key=lambda ids: abs(xyz[lining][ids, 0].mean() - center[0]))
        pigment = "Eye_Interior_" + "LR"[i]
        iris_uv = streams(decoded, parts[pigment])["TEXCOORD_0"][faces[pigment]]
        # The corneal shell and wet tear line transmit light. Only opaque
        # surfaces can hide a slit between the pigment disk and the fold.
        opaque = (lining, "Head", "Eye_Caruncle", pigment)
        for gaze in (
            {},
            {"eyeLookOutLeft": 1, "eyeLookInRight": 1},
            {"eyeLookInLeft": 1, "eyeLookOutRight": 1},
        ):
            pose = {k: xyz[k] - center for k in opaque}
            for channel, weight in gaze.items():
                for k in opaque:
                    pose[k] += weight * delta[k][CHANNELS.index(channel)]
            pose[pigment] = pose[pigment] @ baker.gaze_rotation(np.eye(3), i, gaze).T
            triangles = np.concatenate([pose[k][faces[k]] for k in opaque])
            for yaw in (0, 28, -28, 37, -37, 77 if not i else -77):
                # Resolve the sliver of the lower medial rim at grazing
                # incidence. Here the outer fold can obscure part of the iris.
                profile = abs(yaw) == 77
                hit, weights, closest = _visible_lining(
                    triangles, chart, iris_uv, pose[lining][ring], yaw, 24 if profile else 4
                )
                if not profile:
                    assert closest > IRIS_UV_RADIUS, (side, gaze, yaw)
                assert len(hit) > 0, (side, gaze, yaw)
                assert (triangles[hit, :, 2] * weights).sum(1).min() > -8, (side, gaze, yaw)
                ids = faces[lining][hit]
                # Catch a pole triangle even if the sampled point happens
                # to lie on its outer edge, far from the center UV.
                assert np.linalg.norm(uv[np.unique(ids)] - 0.5, axis=1).min() > 0.20
                nz = baker.unit((normals[ids] * weights[:, :, None]).sum(1))[:, 2]
                assert 0.75 < nz.min() <= nz.max() < 0.90


def test_portrait_caruncles_retract_without_collapsing(decoded):
    """The tear lake must retain a finite surface behind the closed seam."""
    parts = draws(decoded, "Head")
    tissue = parts["Eye_Caruncle"]
    xyz = streams(decoded, tissue)["POSITION"].astype(float)
    t, u = streams(decoded, tissue)["TEXCOORD_0"].T
    for sign in (-1, 1):
        # The free edge runs between the eyelids. Limit each turn and
        # chord so the silhouette remains rounded under magnification.
        ids = np.flatnonzero((sign * xyz[:, 0] > 0) & np.isclose(u, 1))
        edge = xyz[ids[np.argsort(t[ids])], :2] * 1000
        pigment = streams(decoded, parts["Eye_Interior_L" if sign > 0 else "Eye_Interior_R"])
        gap = (sign * pigment["POSITION"][:, 0]).min() * 1000 - (sign * edge[:, 0]).max()
        assert 0.4 < gap < 0.7
        segments = np.diff(edge, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        assert len(lengths) >= 10 and 0 < lengths.min() <= lengths.max() < 0.45
        tangent = segments / lengths[:, None]
        assert (tangent[1:] * tangent[:-1]).sum(1).min() > np.cos(np.radians(25))
    motion = targets(decoded, tissue)
    blink = motion[CHANNELS.index("eyeBlinkLeft")] + motion[CHANNELS.index("eyeBlinkRight")]
    faces = decoded.array(tissue["indices"]).reshape(-1, 3)
    areas = []
    for weight in np.linspace(0, 1, 5):
        a, b, c = ((xyz + weight * blink)[faces] * 1000).transpose(1, 0, 2)
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        assert area.min() > 1.0e-6
        areas.append(area.sum())
    assert np.all(np.diff(areas) < 0)
    assert areas[-1] < 0.05 * areas[0]


def test_gaze_pupils_visible_through_decoded_lids(decoded, qa):
    """Measure actual aperture and ray-test the skin above the rotating pupil."""
    data = decoded.data
    parts = draws(decoded, "Head")
    _, bind = hierarchy(data["nodes"])
    skin = parts["Head"]
    base = streams(decoded, skin)["POSITION"].astype(float)
    delta = targets(decoded, skin).astype(float)
    faces = decoded.array(skin["indices"]).reshape(-1, 3)
    lining = parts["Eye_Conjunctiva"]
    rim_base = streams(decoded, lining)["POSITION"].astype(float)
    rim_delta = targets(decoded, lining).astype(float)
    loops = baker.boundaries(decoded.array(lining["indices"]).reshape(-1, 3))
    values = qa["pupilToLidVerticalMm"]
    assert set(values) == {k for k in CHANNELS if k.startswith("eyeLook")}
    for i, side in enumerate(("Left", "Right")):
        joint = next(j for j, node in enumerate(data["nodes"]) if node["name"] == side.lower() + "Eye")
        center = bind[joint, :3, 3]
        interior = streams(decoded, parts["Eye_Interior_" + side[0]])
        uv = interior["TEXCOORD_0"] - qa["runtimeHints"]["eyes"]["irisUvCenter"]
        pupil = interior["POSITION"][np.argmin(np.linalg.norm(uv, axis=1))].astype(float)
        ring = min(loops, key=lambda ids: abs(rim_base[ids, 0].mean() - center[0]))
        up = rim_delta[CHANNELS.index("eyeLookUp" + side), ring, 1].max() * 1000
        wide = rim_delta[CHANNELS.index("eyeWide" + side), ring, 1].max() * 1000
        assert 2.2 <= up <= 2.7 and 2.8 <= wide <= 3.4
        lag = qa["eyeLookDownPitchFollow"][side]
        assert {"0.0", "0.5", "1.0"} <= lag.keys()
        assert all(d["contacts"] == 0 and d["minMm"] > 0.08 for d in lag.values())
        bounds = qa["eyeLookDownClearanceBoundMm"][side]
        assert set(bounds) == {"Head", "Eye_Conjunctiva", "Eye_TearLine", "Eye_Caruncle"}
        assert bounds["Eye_Caruncle"] > 1.0
        assert 0.08 < min(bounds.values()) <= min(d["minMm"] for d in lag.values())
        for direction in ("Up", "Down", "In", "Out"):
            name = "eyeLook" + direction + side
            k = CHANNELS.index(name)
            for weight in (0.25, 0.5, 0.75, 1.0):
                rotation = baker.gaze_rotation(np.eye(3), i, {name: weight})
                point = center + rotation @ (pupil - center)
                rim = rim_base[ring] + weight * rim_delta[k, ring]
                # Use the two ordered contour cuts to measure the opening
                # at this pupil's horizontal position, independently of GNM.
                ys = []
                for a, b in zip(rim, np.roll(rim, -1, axis=0), strict=True):
                    if min(a[0], b[0]) <= point[0] < max(a[0], b[0]):
                        ys.append(a[1] + (point[0] - a[0]) * (b[1] - a[1]) / (b[0] - a[0]))
                assert len(ys) == 2
                measured = np.array([max(ys) - point[1], point[1] - min(ys)]) * 1000
                expected = values[name][str(weight)]
                np.testing.assert_allclose(measured, [expected["upper"], expected["lower"]], atol=1.0e-3)
                assert measured.min() > 1.5
                # A folded upper lid could still hide the pupil center.
                # Check the projected triangles, including behind the rim.
                triangles = (base + weight * delta[k])[faces] - point
                selected = (triangles[:, :, 2].max(1) > 0) & (
                    (triangles[:, :, :2].min(1) <= 0) & (triangles[:, :, :2].max(1) >= 0)
                ).all(1)
                a, b, c = triangles[selected].transpose(1, 0, 2)
                areas = np.stack([np.cross(x, y)[:, 2] for x, y in ((b, c), (c, a), (a, b))], axis=1)
                front = (areas.min(1) >= 0) | (areas.max(1) <= 0)
                z = np.column_stack((a[:, 2], b[:, 2], c[:, 2]))
                assert not np.any(front & ((np.abs(areas) * z).sum(1) > 1.0e-14)), (name, weight)


def test_dual_view_metrics_and_calibration_report(qa):
    fit = qa["identity"]
    assert fit["sourceVertices"] == 17821 and fit["sharedIdentityDimensions"] == 253
    assert fit["views"] == 2 and not fit["temporalSmoothing"]
    assert fit["landmarksPerView"] == 729 and qa["source"]["cropBoxes"] == [
        [0, 0, 768, 1024],
        [768, 0, 1536, 1024],
    ]
    assert set(qa["build"]["checkpointSha256"]) == set(baker.CHECKPOINTS)
    assert qa["build"]["checkpointSha256"] == baker.CHECKPOINTS
    assert qa["build"]["python"].startswith("3.12.") and qa["build"]["threads"] == 4
    errors = qa["likeness"]
    n = 0
    total = 0.0
    for view, cam in zip(("front", "right"), fit["independentCameras"], strict=True):
        r = np.asarray(cam["R"])
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=2.0e-6)
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1.0e-6)
        assert np.asarray(cam["K"]).shape == (3, 3) and np.isfinite(cam["tMeters"]).all()
        row = errors[view]
        assert cam["projection"] == "orthographic"
        assert np.asarray(cam["worldTMeters"]).shape == (3,)
        world = np.asarray(cam["worldR"])
        np.testing.assert_allclose(world @ world.T, np.eye(3), atol=1.0e-10)
        assert row["yawDegrees"] == pytest.approx(np.degrees(np.arctan2(world[0, 2], world[0, 0])), abs=1e-9)
        assert row["yawDegrees"] == (0 if view == "front" else 90)
        assert row["landmarks"] > 200 and row["silhouetteSamples"] > 300
        assert 0 < row["landmarkRmsMm"] < 1.5 and 0 < row["silhouetteRmsMm"] < 1.5
        count = row["landmarks"] + row["silhouetteSamples"]
        squared = (
            row["landmarks"] * row["landmarkRmsMm"] ** 2
            + row["silhouetteSamples"] * row["silhouetteRmsMm"] ** 2
        )
        assert row["rmsMm"] == pytest.approx(math.sqrt(squared / count))
        assert row["rmsMm"] < fit["beforeAndAfterRefinement"]["initial"][view]["rmsMm"]
        n += count
        total += squared
    assert errors["rmsMm"] == pytest.approx(math.sqrt(total / n)) and errors["rmsMm"] < 1.5
    # Independent similarity calibration with the same profile yaw must agree.
    control = errors["fixedRightProfile"]
    assert control["yawDegrees"] == 90 and control["landmarks"] == errors["right"]["landmarks"]
    assert qa["review"]["fixed90DegreeRmsUnder1_5Mm"] and control["rmsMm"] < 1.5
    a, b = [np.asarray(cam["worldR"]) for cam in fit["independentCameras"]]
    assert abs(float(a[2] @ b[2])) < 1.0e-10
    # The unconstrained first-order solution sees the far eye. Keep the
    # comparison with its larger correspondence set visible in the report.
    assert all(c["projection"] == "perspective" for c in fit["firstOrderCameras"])
    before = fit["beforeAndAfterRefinement"]["freePoseRefined"]
    assert 50 < before["right"]["yawDegrees"] < 90
    for view in ("front", "right"):
        original = errors["originalCorrespondences"][view]
        counts = errors["selection"][view]
        assert (
            counts["shared"] + counts["onlyAtFittedYaw"] == original["landmarks"] == before[view]["landmarks"]
        )
        assert counts["shared"] + counts["onlyAtOrthographicYaw"] == errors[view]["landmarks"]
        assert original["yawDegrees"] == errors[view]["yawDegrees"]
        assert original["silhouetteRmsMm"] == pytest.approx(errors[view]["silhouetteRmsMm"])
        assert original["rmsMm"] < 1.5
        assert original["rmsMm"] ** 2 == pytest.approx(
            (
                original["landmarks"] * original["landmarkRmsMm"] ** 2
                + original["silhouetteSamples"] * original["silhouetteRmsMm"] ** 2
            )
            / (original["landmarks"] + original["silhouetteSamples"])
        )
    assert errors["selection"]["right"]["onlyAtFittedYaw"] > 0
    assert errors["originalCorrespondences"]["right"]["landmarkRmsMm"] > errors["right"]["landmarkRmsMm"]
    mix = qa["textureProjection"]["frontRightMirrorMix"]
    assert len(mix) == 3 and min(mix) > 0 and sum(mix) == pytest.approx(1.0)
    assert qa["textures"]["hair"]["cyclesStrands"] >= 1000
    assert 4 <= qa["textures"]["hair"]["stripCount"] <= 6


def test_reproject_cached_glr_observations_on_decoded_surface(decoded, qa):
    """Reproject the release's fitted markers against independent GLR observations.

    A shared working directory may contain a different neutral fit of the
    same photograph. Never substitute its geometry for this GLB's markers.
    """
    directory = baker.WORK
    if not (directory / "glr.npz").is_file():
        pytest.skip("No local GLR observations for the optional landmark reprojection")
    binding = qa["likeness"]["landmarkBinding"]
    assert qa["likeness"]["glbSha256"] == digest(GLB)
    assert binding["glrSha256"] == digest(directory / "glr.npz")
    with np.load(directory / "glr.npz", allow_pickle=False) as glr:
        ids, target = glr["ids"], glr["points"]
    masks = np.zeros(target.shape[:2], dtype=bool)
    for mask, selected in zip(masks, binding["observationIndices"], strict=True):
        mask[selected] = True
        np.testing.assert_array_equal(np.flatnonzero(mask), selected)
    used = masks.any(0)
    markers = np.full((len(ids), 3), np.nan)
    markers[used] = binding["neutralGnmMeters"]
    assert np.isfinite(markers[used]).all()
    neutral_file = directory / "neutral.npz"
    if neutral_file.is_file() and digest(neutral_file) == binding["neutralSha256"]:
        with np.load(neutral_file, allow_pickle=False) as neutral:
            np.testing.assert_array_equal(masks, neutral["masks"])
            np.testing.assert_array_equal(markers[used], neutral["xyz"][ids[used]])
    parts = draws(decoded, "Head")
    skin = parts["Head"]
    vertices = streams(decoded, skin)["POSITION"].astype(float)
    # The interior and cornea retain all optical landmarks. Additional
    # markers lie on skin triangles affected by the topology reduction.
    cloud = np.vstack([vertices, *[streams(decoded, parts[k])["POSITION"] for k in sorted(EYES)]])
    # The linear iris chart keeps the template meridians. Locate these
    # limbal markers by angular direction and the published outer radius,
    # independently of the fitter and of the baker's source indices.
    groups = baker.ENV / "models/v4_0/gnm_head.npz"
    optical = {}
    if groups.is_file():
        with np.load(groups, allow_pickle=False) as model:
            names = list(model["vertex_group_names"])
            weights = model["vertex_groups"]
            triangles, uv = model["triangles"], model["triangle_uvs"]
            for side in ("left", "right"):
                on_eye = (weights[names.index(side + "_eye")] > 0.5) & (
                    weights[names.index("eye_interiors")] > 0.5
                )
                eye = streams(decoded, parts["Eye_Interior_" + side[0].upper()])
                for source in ids[on_eye[ids]]:
                    u, v = uv[triangles == source][0]
                    hints = qa["runtimeHints"]["eyes"]
                    ray = np.array([u - 0.5, 0.5 - v])
                    target_uv = hints["irisUvCenter"] + ray * (hints["irisUvRadius"] / np.linalg.norm(ray))
                    error = np.linalg.norm(eye["TEXCOORD_0"] - target_uv, axis=1)
                    assert error.min() < 1e-6
                    optical[source] = eye["POSITION"][error.argmin()]
            assert len(optical) == 16
    tri = vertices[decoded.array(skin["indices"]).reshape(-1, 3)]
    lo, hi = tri.min(1), tri.max(1)

    def closest(point):
        # Independent point-triangle distance using only NumPy.
        nearest = cloud[np.argmin(np.linalg.norm(cloud - point, axis=1))]
        cutoff = np.linalg.norm(point - nearest)
        if cutoff < 1.0e-6:
            return nearest, nearest
        candidates = []
        inside = ((point + cutoff >= lo) & (point - cutoff <= hi)).all(1)
        nearby = tri[inside]
        for triangle in nearby:
            origin = triangle[0]
            ab = np.linalg.lstsq((triangle[1:] - origin).T, point - origin, rcond=None)[0]
            if ab.min() >= 0 and ab.sum() <= 1:
                candidates.append(np.r_[1 - ab.sum(), ab] @ triangle)
            else:
                edges = []
                for a, b in zip(triangle, np.roll(triangle, 1, axis=0), strict=True):
                    v = b - a
                    weight = np.clip((point - a) @ v / max(v @ v, 1.0e-20), 0, 1)
                    edges.append(a + weight * v)
                candidates.append(min(edges, key=lambda p: np.linalg.norm(point - p)))
        assert candidates
        # The baker uses trimesh.proximity.closest_point. Where two faces
        # tie to within its squared-distance tolerance, it selects the
        # better aligned normal. Audit the strict minimum independently too.
        delta = point - np.asarray(candidates)
        d2 = (delta**2).sum(axis=1)
        best = d2.argsort()[:2]
        minimum = candidates[best[0]]
        if len(best) == 2 and d2[best[0]] > 1e-8 and np.ptp(d2[best]) < 1e-8:
            a, b, c = nearby[best].transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-15)
            alignment = (normal * delta[best]).sum(1) / np.sqrt(d2[best])
            return candidates[best[alignment.argmax()]], minimum
        return minimum, minimum

    for i, view in enumerate(("front", "right")):
        cam = qa["identity"]["independentCameras"][i]
        rotation = np.array(cam["worldR"])
        offset = np.array(cam["worldTMeters"])
        intrinsic = np.array(cam["K"])
        select = masks[i]
        camera = markers[select] @ np.array(cam["R"]).T + np.array(cam["tMeters"])
        world = (camera - offset) @ rotation
        for index, source in enumerate(ids[select]):
            if source in optical:
                assert np.linalg.norm(world[index] - optical[source]) < 1.0e-6
                world[index] = optical[source]
        observed = target[i, select]
        on_glb = np.array([closest(x) for x in world])
        projected = on_glb @ rotation.T + offset
        pixels = projected[..., :2] * intrinsic[0, 0] + intrinsic[:2, 2]
        mm = np.linalg.norm(observed[:, None] - pixels, axis=2) * 1000 / intrinsic[0, 0]
        rms, minimum_rms = np.sqrt(np.mean(mm * mm, axis=0))
        assert len(mm) == qa["likeness"][view]["landmarks"]
        assert rms == pytest.approx(qa["likeness"][view]["landmarkRmsMm"], abs=1.0e-4)
        assert max(rms, minimum_rms) < 1.5

        # Keep the original, unadjusted observations in the full RMS
        # above. The lid and socket still meet their separate profile limits.
        if view == "right" and groups.is_file():
            use = weights[names.index("right_orbital_region"), ids[select]] > 0.5
            assert use.sum() >= 50
            assert np.sqrt(np.mean(mm[use] ** 2, axis=0)).max() < 1.2
            assert mm[use].max() < 1.8

            # The five traced limbal points span 3.72 mm in profile. The
            # old fit turned the globe outward to reproduce that gradient.
            # In a level gaze all limbal points have the same depth. The
            # standard deviation of the observed depths is the exact RMS
            # floor for any such plane. Account for the camera roll before
            # measuring that floor and keep the original point residuals.
            iris = weights[names.index("right_eye"), ids[select]] > 0.5
            assert iris.sum() >= 5
            axes = rotation[:2, 1:]
            yz = (observed[iris] - intrinsic[:2, 2]) @ axes / (intrinsic[0, 0] * 0.001)
            floor = np.std(yz[:, 1])
            assert np.ptp(on_glb[iris, :, 2]) * 1000 < 0.001
            assert np.sqrt(np.mean(mm[iris] ** 2, axis=0)).max() < floor + 0.10
            assert mm[iris].max() < 2.0
            measured = qa["anatomy"]["profileLimbus"]
            assert measured["landmarks"] == iris.sum()
            assert measured["planarRmsFloorMm"] == pytest.approx(floor, abs=1e-5)
            assert measured["rmsMm"] == pytest.approx(np.sqrt(np.mean(mm[iris] ** 2)), abs=1e-5)
            assert measured["maxMm"] == pytest.approx(mm[iris].max(), abs=1e-5)


def test_project_decoded_mesh_on_original_orthographic_contours(decoded, qa):
    """Reproduce both RMS values without relying on the fitter or any NPZ data."""
    if not baker.reference_path().is_file():
        pytest.skip("Local GNM reference photo is not present")
    prim = draws(decoded, "Head")["Head"]
    positions = streams(decoded, prim)["POSITION"].astype(float)
    tri = decoded.array(prim["indices"]).astype(int).reshape(-1, 3)
    views = qa["identity"]["independentCameras"]
    for i, (photo, params, view) in enumerate(zip(baker.crops(), views, ("front", "right"), strict=True)):
        # Independent central flood fill eliminates isolated compression
        # artifacts in the neutral backdrop. No OpenCV dependency in CI.
        fg = (np.ptp(photo, axis=-1) > 14) | (photo[..., 0] < 94) | (photo[..., 0] > 153)
        image = Image.fromarray(fg.astype(np.uint8)).copy()
        ImageDraw.floodfill(image, (384, 512), 2)
        component = np.asarray(image) == 2
        assert component.sum() > 350_000
        camera = baker.OrthographicCamera(
            np.array(params["worldR"]), np.array(params["worldTMeters"]), np.array(params["K"]), 90.0 * i
        )
        directions = camera.R[2]
        np.testing.assert_allclose(
            camera.project(positions), camera.project(positions + 0.2 * directions), atol=1.0e-8
        )
        samples = []
        for axis, points, targets_ in baker.outlines(camera, positions, tri, i, component):
            error = camera.project(points) - targets_
            np.testing.assert_allclose(error[:, 1 - axis], 0.0, atol=1.0e-8)
            samples.extend(error[:, axis] / camera.ppm(points))
        expected = qa["likeness"][view]
        assert len(samples) == expected["silhouetteSamples"] == (364 if i == 0 else 381)
        measured = math.sqrt(np.mean(np.square(samples)))
        assert measured == pytest.approx(expected["silhouetteRmsMm"], abs=0.001)
        assert measured < 1.5


def test_contact_sweep_includes_the_rendered_visemes_and_opposing_actions():
    from avatar_portrait_gnm._gnm_plates import VISEMES
    from avatar_portrait_gnm._gnm_qa import _contact_poses

    poses = _contact_poses()
    assert list(VISEMES) == ["AA", "IY", "UW", "EH", "OW", "PBM", "FV", "SZ", "TH"]
    for name, pose in VISEMES.items():
        assert poses[name] == pose and set(pose) <= set(CHANNELS)
        assert pose and all(0 < value <= 1 for value in pose.values())
    assert VISEMES["FV"]["mouthRollLower"] == VISEMES["TH"]["tongueOut"] == 1
    assert VISEMES["PBM"]["mouthClose"] == 1
    for label in ("UW", "OW", "mouthSmile", "mouthLowerDown", "mouthLowerDownLeft", "mouthLowerDownRight"):
        source = poses[label]
        for t in (0.25, 0.5, 0.75):
            pose = poses[f"{label} to PBM/{t}"]
            assert set(pose) == source.keys() | VISEMES["PBM"].keys()
            for key, weight in pose.items():
                assert weight == pytest.approx((1 - t) * source.get(key, 0) + t * VISEMES["PBM"].get(key, 0))
    for weight in (0.25, 0.5, 0.75, 1.0):
        assert {
            key + side: weight for key in ("mouthSmile", "mouthFrown") for side in ("Left", "Right")
        } in poses.values()
        assert {"mouthShrugLower": weight, "mouthRollLower": weight} in poses.values()
        assert {"jawOpen": weight, "mouthClose": weight} in poses.values()
        assert {"jawOpen": weight - 0.025, "mouthClose": weight} in poses.values()


def test_signed_area_certificate_rejects_an_interior_fold_with_upright_endpoints():
    from avatar_portrait_gnm._gnm_qa import _box_area_bound, _signed_area_bound

    # All three sampled values are positive. The interpolated triangle
    # still reverses between 0.2 and 0.3, even with independent closure.
    def signed(t, close=0):
        return (t - 0.2) * (t - 0.3) + (close - 0.5) ** 2 * 0.001

    assert all(signed(w) > 0 for w in (0, 0.5, 1))
    assert _signed_area_bound(signed) < 0
    assert _signed_area_bound(signed, square=True) < 0
    assert _signed_area_bound(lambda x, y: signed(x, y) + 1, square=True) > 0
    minimum = min(signed(x, y) for x, y in itertools.product((0, 1), repeat=2))
    assert minimum > 0
    assert _box_area_bound(minimum, [1, 0.001]) < 0
    assert _box_area_bound(minimum + 1, [1, 0.001]) > 0
    # A concave diagonal attains its minimum on the boundary.
    assert _box_area_bound(0.02, [-3.0, -1.0]) == pytest.approx(0.02)


def test_contact_sweeps_include_positive_controls_and_legacy_results(qa):
    assert all(qa["gates"].values())
    closing = qa["closure"]
    assert closing["resolutionScale"] >= 2 and len(closing["views"]) >= 9
    for row in closing["views"].values():
        assert set(row) == {
            "blink",
            "blinkWithSmile",
            "mouthClose",
            "neutralMouth",
            "PBM",
            "matchedHalf",
            "matchedFull",
            "halfJawFullClose",
        }
        for key, hits in row.items():
            assert (EYES if "blink" in key else ORAL) <= set(hits)
            assert sum(hits.values()) == 0
    positive = closing["positiveControls"]
    for k in EYES:
        assert positive["neutralEyes"][k] > 0
    assert positive["jawOpen"]["Teeth_Gums_Lower"] > 0
    assert positive["smile"]["Teeth_Gums_Upper"] > 0
    assert positive["tongueOut"]["Tongue"] > 0
    assert set(qa["gazeClearanceMm"]) == {c for c in CHANNELS if c.startswith("eyeLook")}
    assert min(qa["gazeClearanceMm"].values()) > 0
    assert set(qa["blinkGazeClearanceBoundMm"]) == set(qa["gazeClearanceMm"])
    for row in qa["blinkGazeClearanceBoundMm"].values():
        assert set(row) == {"Head", "Eye_Conjunctiva", "Eye_TearLine", "Eye_Caruncle"}
        assert min(row.values()) > 0
        assert row["Eye_Caruncle"] > 1.0
    lining = qa["socketClearance"]
    assert len(lining["poses"]) >= 100 and lining["maxAttachmentGapMm"] < 0.001
    assert set(baker.lid_combinations()) <= set(lining["poses"])
    assert all({"lidSelfCrossings", "liningSelfCrossings"} <= row.keys() for row in lining["poses"].values())
    assert all(not any(v.values()) for v in lining["poses"].values())
    sight = qa["openEyeSightlines"]["views"]
    assert len(sight) >= 12 and {"front", "90", "-90", "fittedRight"} <= set(sight)
    rows = [d for view in sight.values() for d in view]
    assert all(d["missedRays"] == 0 and d["raysThroughAperture"] > 0 for d in rows)
    assert sum(d["withoutLining"] for d in rows) > 0
    anatomical = qa["anatomy"]
    assert anatomical["tearLine"]["rimMotionErrorMm"] < 0.001
    assert set(anatomical["follicles"]) == FIBERS
    for d in anatomical["follicles"].values():
        assert d["skinCrossings"] == 0 and d["poses"] >= 180 and d["maxRootGapMm"] < 0.001
    for side in "LR":
        eye = anatomical["eyes"][side]
        assert eye["scleraVertexToCorneaMinMm"] > 0 and eye["corneaCrossings"] == 0
        assert eye["closed"]["maxApertureMm"] < 0.001
        for phase in ("rest", "quarter", "half", "closing", "closed"):
            assert eye[phase]["minLidToCorneaMm"] > 0 and eye[phase]["upperLowerLashCrossings"] == 0
    oral = qa["oralClearance"]
    assert oral["poses"] >= 336 and oral["tongueOutSteps"] >= 40 and not oral["crossings"]
    assert oral["liningTriangles"] == 234
    assert oral["exteriorLipTriangles"] >= 900 and not oral["lipSelfIntersections"]
    sweep = oral["exteriorLipOrientation"]
    assert sweep["supportTriangles"] > sweep["incidentTriangles"] >= 1000
    assert sweep["incidentTriangles"] > sweep["triangles"] and sweep["vertices"] >= 500
    assert sweep["triangles"] == oral["exteriorLipTriangles"] and sweep["singleChannels"] == 52
    assert set(sweep["heldVisemes"]) == {"AA", "EH", "IY", "OW", "UW", "FV", "SZ", "TH", "PBM"}
    assert set(sweep["compoundPoses"]) == {"Speech closeup", "Open smile", "Open round", "matchedFull"}
    assert set(sweep["independentControls"]) == {
        "jawOpen",
        "mouthClose",
        "mouthPucker",
        "mouthFunnel",
        *(
            name + side
            for name in ("mouthSmile", "mouthStretch", "mouthUpperUp", "mouthLowerDown")
            for side in ("Left", "Right")
        ),
    }
    assert sweep["extremeCombinations"] == 4096
    assert sweep["visemeTransitions"] == 36 and sweep["transitionSignedAreaLowerBoundMm2"] > 0
    assert sweep["speechTransitions"] == 78 and sweep["intermediatesPerTransition"] == 19
    assert sweep["jawCloseSamplesPerAxis"] == 41
    assert oral["foldIntermediates"] == 41**2 + 19 * sweep["speechTransitions"]
    assert qa["gates"]["lowerLipReturn"]
    assert set(oral["lowerReturn"]) == {"neutral", "jawOpen", "mouthClose", "matchedFull"}
    for row in oral["lowerReturn"].values():
        assert 0 < row["maxStretchRatio"] < 4 and 0 < row["maxEdgeMm"] < 9
    assert sweep["poses"] >= oral["poses"] + 41**2 + 4096 + 3 * 36
    assert sweep["controlBoxSignedAreaLowerBoundMm2"] > 0
    assert sweep["reversedTriangles"] == sweep["backwardNormals"] == 0 and not sweep["failures"]
    assert min(sweep["minTransportedNormalZ"], sweep["minTriangleNormalDot"]) > 0
    assert min(sweep["sweepSignedAreaLowerBoundMm2"], sweep["jawCloseSignedAreaLowerBoundMm2"]) > 0
    seam = anatomical["commissures"]
    assert seam["outsideLiningRect"] == 0 and seam["maxWetEllipseError"] < 1e-4
    assert seam["minSeamNormalDot"] > 0.99999
    assert seam["jawMedianGapMm"] > 12 and 22 < seam["jawMaxGapMm"] < 26
    assert 7.2 < seam["upperProjectionMm"] < 8.1 and 5.6 < seam["lowerProjectionMm"] < 6.6
    for side in "LR":
        corner = seam["corners"][side]
        assert corner["minAo"] >= 0.88 and corner["minRgb"][0] > 140 and corner["minRgb"][1] > 95
        eye = anatomical["optics"][side]
        assert max(eye["corneaAxisDegrees"], eye["irisAxisDegrees"]) < 0.1
        assert eye["maxIrisUvErrorMm"] < 0.001
        assert eye["maxLiningDifferenceSrgb"] < 4.0
    assert not oral["tongueSelfIntersections"]
    assert set(oral["minimumTongueToTeethMm"]) == ORAL - {"Tongue"}
    assert min(oral["minimumTongueToTeethMm"].values()) > 0
    assert oral["lipTriangles"] >= 600 and set(oral["minimumLipClearanceMm"]) == ORAL
    assert min(oral["minimumLipClearanceMm"].values()) >= 1
    assert oral["lipTriangleContacts"] == dict.fromkeys(ORAL, 0)
    assert oral["lowerBorderTriangles"] > 0 and oral["reversedLowerBorderTriangles"] == 0
    assert not oral["cheekLiningIntersections"]
    assert max(oral["maxMucosalSeamGapMm"], oral["maxTongueRootGapMm"]) < 0.001
    views = [v for group in oral["sightlines"].values() for v in group.values()]
    assert len(views) >= 78 and all(v["missedRays"] == 0 for v in views)
    assert sum(v["withoutLining"] for v in views) > 1000
    assert oral["reversedChinTriangles"] == 0 and oral["minimumChinTriangleAreaRatio"] > 0.2
    assert all(not any(d["crossings"].values()) for d in anatomical["oral"].values())
    face = qa["blenderFaceQa"]
    assert all(face["checks"].values()) and set(face["metrics"]["key_stats"]) == set(CHANNELS)
    assert qa["review"]["legacySingleMaterialLayout"] == face["legacyVerifier"]["passed"]
    assert qa["review"]["legacyMouthProbe"] == face["wholeHeadProbe"]["checks"]["neutral_mouth_closed"]
    assert qa["review"]["legacyMouthProbe"]
    assert face["wholeHeadProbe"]["metrics"]["neutral_mouth_open"]["center_mm"] <= 3.5
    assert face["wholeHeadProbe"]["metrics"]["jawopen_mouth_open"]["center_mm"] >= 10.0
    for col in qa["neutralMouthProbeByXMm"].values():
        assert col["oralCavityHits"] == 0
        assert all(y < -14 for y in col["offsetsFromLipMm"])


def test_local_qa_plates_have_verified_sizes_and_hashes(qa):
    studio = qa["build"]["studio"]
    assert studio["viewTransform"] == "AgX"
    lights = studio["areaLightsK"]
    assert 3800 <= lights["Key"] <= 4200 and 4600 <= lights["Fill"] <= 5000
    assert max(lights["Hair rim"], lights["Ear rim"]) < lights["Key"]
    calibration = qa["build"]["referencePair"]
    assert calibration["viewTransform"] == "Standard" and calibration["exposure"] == -2.26
    assert calibration["whiteBalanceK"] is None and not calibration["areaLightsK"]
    assert set(qa["qaSheets"]) == PLATES
    for name, meta in qa["qaSheets"].items():
        path = (PHOTO.parent if name in PRIVATE_PLATES else SOURCES) / name
        assert path.is_file()
        assert meta["sha256"] == digest(path)
        with Image.open(path) as sheet:
            assert sheet.format == "PNG" and sheet.mode == "RGB"
            assert sheet.size == (meta["width"], meta["height"])
            assert sheet.width >= 1500 and sheet.height >= 1350
            sheet.verify()
    assert list(qa["arkit"]["poses"]) == [
        "Neutral",
        "Smile",
        "Blink",
        "Jaw open",
        "Pucker",
        "Brow up",
        "Brows down",
        "Mouth close",
    ]
    assert qa["arkit"]["source"] == "GNMVariant.OPENXR_HEAD" and qa["arkit"]["faceActions"] == 63
    assert set(qa["arkit"]["poses"]["Blink"]) == {"eyeBlinkLeft", "eyeBlinkRight"}
    assert qa["arkit"]["poses"]["Mouth close"] == {"mouthClose": 1.0}
    assert list(qa["arkit"]["visemes"]) == ["AA", "IY", "UW", "EH", "OW", "PBM", "FV", "SZ", "TH"]


def _check_spoken_aperture(decoded, traces):
    """Measure the result of the speech filter on the decoded wet edges."""
    head = draws(decoded, "Head")["Head"]
    skin = streams(decoded, head)["POSITION"].astype(float)
    delta = targets(decoded, head).astype(float)
    upper, lower = _lip_pairs(skin, delta)
    separation = (delta[:, upper, 1] - delta[:, lower, 1]) * 1000
    openings = []
    for fps in (30, 60):
        weights = np.asarray(traces[str(fps)])
        assert weights.shape == (1 + fps // 5, 52)
        assert np.isfinite(weights).all() and (weights >= 0).all() and (weights <= 1).all()
        # When the lower edge slides behind the upper, its negative
        # displacement contributes zero visible aperture.
        gaps = (weights @ separation).clip(min=0)
        assert 10.0 < gaps[0].max() < 15.0
        assert (np.diff(gaps, axis=0) <= 0.001).all()
        assert gaps[fps // 15 :].max() < 0.001  # sealed within 67 ms
        openings.append(gaps.max(axis=1))
    np.testing.assert_allclose(openings[0], openings[1][::2], atol=0.01)


def test_three_runtime_transcoding_materials_driver_and_actions(qa, manifest, decoded):
    """Load the real asset in Three without a browser, remote fetch or GPU.

    Use the workspace's Meshopt and Basis WebAssembly decoders. The
    NodeMaterial factories validate their actual input textures. Nothing
    is emitted to disk by the TypeScript bundler or by Node.
    """
    if not GLB.is_file():
        pytest.skip(f"Local realistic tutor GLB is not present: {GLB.name}")
    engines = sorted((ROOT / "node_modules/.pnpm").glob("esbuild@*/node_modules/esbuild/bin/esbuild"))
    if not engines:
        engines = [ROOT / "node_modules/.bin/esbuild"]
    if not engines[0].is_file():
        pytest.skip("No workspace esbuild for the extra offline Three.js integration check")
    source = (
        THREE_LOAD
        + EXTRA_DEPENDENCIES
        + r"""
import { createRealisticSkinMaterial } from './packages/avatar-face-runtime/src/realisticSkinMaterialTsl';
import {
  createRealisticEyeInteriorMaterial, createRealisticCorneaMaterial, createRealisticTearLineMaterial,
} from './packages/avatar-face-runtime/src/realisticEyeMaterialTsl';
import { createAvatarHairMaterial } from './packages/avatar-face-runtime/src/hairMaterialTsl';
import { MicroStrandRibbons } from './packages/avatar-face-runtime/src/portrait/microStrandRibbons';
import {
  TutorFaceDriver, TUTOR_REACTIONS, TUTOR_REACTION_IDS,
} from './packages/avatar-face-runtime/src/tutorFaceDriver';
import { SPEECH_CALIBRATION_PROFILES } from './packages/avatar-face-runtime/src/speechCalibration';

// Check numerical content after Basis decoding, including alpha in linear
// data textures. This catches swapped channels that valid headers cannot.
function inspectPixels(name, region) {
  const tex = maps.find(t => t.name === name);
  assert(tex, name);
  const [w, h, data] = rgba.get(tex.source);
  const sum = [0,0,0,0], square = [0,0,0,0];
  let n = 0;
  for (let y = 0; y < h; y += 3) for (let x = 0; x < w; x += 3) {
    if (region && !region((x + 0.5) / w, (y + 0.5) / h)) continue;
    n++;
    for (let k = 0; k < 4; k++) {
      const value = data[4 * (w*y+x)+k];
      sum[k] += value;
      square[k] += value * value;
    }
  }
  assert(n > 30, name);
  const mean = sum.map(s => s / n);
  const sd = square.map((v,i) => Math.sqrt(Math.max(0, v / n - mean[i] ** 2)));
  return { mean, sd };
}
for (const name of ['eye_L','eye_R']) {
  const [cx,cy] = hints.eyes.irisUvCenter;
  const ring = (min,max) => inspectPixels(name, (u,v) => {
    const r = Math.hypot(u-cx,v-cy) / hints.eyes.irisUvRadius;
    return r >= min && r < max;
  }).mean;
  const black = ring(0,0.22), gold = ring(0.31,0.40), blue = ring(0.5,0.8);
  const rim = ring(0.90,0.97), white = ring(1.15,1.35);
  assert(Math.max(...black.slice(0,3)) < 25);
  assert(gold[0] - gold[2] > 12 && blue[2] - blue[0] > 15);
  assert(rim[2] > rim[0] && blue[1] - rim[1] > 15 && blue[1] - rim[1] < 50);
  assert(white[0] > white[1] && white[1] > 190 && white[1] > white[2]);
  const sclera = ring(1.23, 1.32);
  const lining = parser.json.materials.find(m => m.name === hints.eyes.lining);
  const rgb = lining.pbrMetallicRoughness.baseColorFactor.slice(0,3);
  assert(rgb.every((c,i) => Math.abs((1.055 * c ** (1/2.4) - 0.055) * 255 - sclera[i]) < 4));
  const arc = upper => inspectPixels(name, (u,v) => {
    const r = Math.hypot(u-cx,v-cy) / hints.eyes.irisUvRadius;
    return r > 0.5 && r < 0.8 && (v < cy) === upper;
  });
  const top = arc(true), bottom = arc(false);
  for (let i = 0; i < 3; i++) {
    assert(top.sd[i] > 10 && bottom.sd[i] > 10);
    assert(Math.abs(top.mean[i] - bottom.mean[i]) < 8);
  }
}
const orm = inspectPixels(hints.skin.ormSss);
assert(orm.mean[0] > 220 && orm.mean[1] > 116 && orm.mean[1] < 145);
assert(orm.sd[0] > 6 && orm.sd[1] > 3 && orm.sd[2] > 15 && orm.sd[3] > 4);
assert(orm.mean[3] > 20 && orm.mean[3] < 85);
const normal = inspectPixels(hints.skin.normal);
assert(normal.mean[2] > 247 && normal.sd[0] > 2 && normal.sd[1] > 2);
const flow = inspectPixels(hints.hair.flow);
assert(Math.abs(flow.mean[0] - 127.5) < 7 && flow.mean[1] > 235 && flow.sd[0] > 1);
const depth = inspectPixels(hints.hair.depth);
assert(depth.sd[0] > 25 && depth.sd[1] > 25 && depth.sd[2] > 12);
for (const tex of ['hair_blonde_albedo','Eyelash_Upper','Eyelash_Lower','Eyebrow']) {
  assert(inspectPixels(tex).sd[3] > 40, tex);
}
for (const [tex, color] of Object.entries({
  Eyelash_Upper: [20,14,12], Eyelash_Lower: [36,26,23], Eyebrow: [102,86,72],
})) {
  // ETC1S endpoint quantization shifts these very dark pigments by up to a few sRGB levels.
  const {mean} = inspectPixels(tex);
  assert(color.every((c,i) => Math.abs(c - mean[i]) <= 4), tex);
  if (tex.startsWith('Eyelash')) {
    const roots = inspectPixels(tex, (u,v) => v < 0.25).mean[3];
    const tips = inspectPixels(tex, (u,v) => v > 0.80).mean[3];
    assert(roots > (tex.endsWith('Upper') ? 165 : 65) && tips < 0.1 * roots, tex);
  }
}
// Sample the decoded data map at vertices of the actual skin. Bind-space
// anchors keep the test independent of the baker's private region masks.
function verifySkinPlacement(g, texture, albedo) {
  const { position, uv } = g.attributes;
  // Identify the seal from coincident exterior and lining vertices.
  // The lining island has its own oil values at these same positions.
  const key = i => [position.getX(i), position.getY(i), position.getZ(i)].join(',');
  const lining = new Set();
  for (let i = 0; i < position.count; i++) {
    if (uv.getY(i) < 0.10) lining.add(key(i));
  }
  const mid = (test, channel, map = texture) => {
    const [w, h, pixels] = rgba.get(map.source);
    const values = [];
    for (let i = 0; i < position.count; i++) {
      const x = Math.abs(position.getX(i)) * 1000;
      const y = position.getY(i) * 1000, z = position.getZ(i) * 1000;
      if (!test(x,y,z,i)) continue;
      const px = Math.floor(uv.getX(i) * w), py = Math.floor(uv.getY(i) * h);
      assert(px >= 0 && px < w && py >= 0 && py < h);
      values.push(pixels[4 * (py * w + px) + channel] / 255);
    }
    assert(values.length > 10);
    return values.sort((a,b) => a-b)[Math.floor(values.length / 2)];
  };
  const lip = (x,y,z,i) => x < 18 && y > 1500 && y < 1522 && z > 123 && !lining.has(key(i));
  const wet = (x,y,z,i) => x < 12 && y > 1513 && y < 1516 && z > 114 && uv.getY(i) > 0.10 && lining.has(key(i));
  const cheek = (x,y,z) => x > 29 && x < 50 && y > 1538 && y < 1560 && z > 73;
  const ear = (x,y,z) => x > 72 && y > 1540 && y < 1600 && z < 18 && z > -12;
  const forehead = (x,y,z) => x < 45 && y > 1620 && y < 1650 && z > 70;
  const nose = (x,y,z) => x < 9 && y > 1544 && y < 1558 && z > 136;
  assert(mid(nose, 1) >= 0.28 && mid(nose, 1) <= 0.36);
  for (const patch of [lip, wet]) {
    // Sample the same lip vertices in both maps. Keep warm rose pigment
    // through the wet return without losing the independent gloss lobe.
    const [r, g, b] = [0,1,2].map(c => 255 * mid(patch, c, albedo));
    assert(r - g > 36 && r - g < 56 && g >= b && g - b < 13);
    assert(mid(patch, 1) >= 0.24 && mid(patch, 1) <= 0.30);
    assert(mid(patch, 3) > 0.78);
  }
  assert(mid(wet, 0) > 0.65 && mid(wet, 0) < mid(lip, 0));
  for (const patch of [cheek,forehead]) assert(mid(patch, 1) >= 0.48 && mid(patch, 1) <= 0.58);
  assert(mid(ear, 2) > mid(forehead, 2) + 0.4 && mid(lip, 2) > mid(cheek, 2) + 0.2);
  assert(mid(wet, 3) > mid(lip, 3) + 0.03 && mid(nose, 3) > mid(cheek, 3) + 0.2);
}
function verifyLowerLipTransition({geometry,material}) {
  // Follow the first exterior ring below the center of the lower lip.
  // The ORM has a third of the normal map's vertical resolution.
  const {position,uv} = geometry.attributes;
  const [w,h,orm] = rgba.get(material.roughnessMap.source);
  const [nw,nh,normal] = rgba.get(material.normalMap.source);
  let samples = 0;
  let left = nw, right = 0, top = nh, bottom = 0;
  for (let i = 0; i < position.count; i++) {
    const x = Math.abs(position.getX(i)) * 1000;
    const y = position.getY(i) * 1000, z = position.getZ(i) * 1000;
    if (x >= 8.5 || y <= 1499 || y >= 1501.5 || z <= 119) continue;
    samples++;
    const u = uv.getX(i), v = uv.getY(i);
    const q = 4 * (Math.floor(v * h) * w + Math.floor(u * w));
    for (let j = -4; j < 1; j++) {
      const p = q + j * 4 * w;
      assert(Math.abs(orm[p+1] - orm[p+4*w+1]) < 0.10 * 255, 'Roughness discontinuity');
      assert(Math.abs(orm[p+3] - orm[p+4*w+3]) < 0.38 * 255, 'Oil discontinuity');
    }
    const col = Math.floor(u * nw), row = Math.floor(v * nh);
    left = Math.min(left, col);
    right = Math.max(right, col);
    top = Math.min(top, row - 5);
    bottom = Math.max(bottom, row + 1);
  }
  // A single compressed block between knots can still raise a bright
  // ridge across the lower roll. Check the complete intervening band.
  assert(samples >= 5 && right - left >= 40 && top >= 0 && bottom < nh);
  for (let row = top; row <= bottom; row++) {
    for (let col = left; col <= right; col++) {
      const p = 4 * (row * nw + col);
      assert(Math.hypot(normal[p]-127.5, normal[p+1]-127.5) < 0.18 * 127.5, 'Raised normal rim');
    }
  }
}
let sampledSkin = 0;
const rigs = meshes.filter(m => m.morphTargetInfluences);
const materials = new Set();
const eyes = [];
for (const mesh of meshes) {
  const src = mesh.material, key = src.name;
  materials.add(key);
  assert(mesh.isSkinnedMesh, mesh.name);
  if (key === 'Skin') {
    assert(src.map && src.normalMap && src.roughnessMap && src.aoMap);
    if (mesh.morphTargetInfluences) {
      verifySkinPlacement(mesh.geometry, src.roughnessMap, src.map);
      verifyLowerLipTransition(mesh);
      sampledSkin++;
    }
    mesh.material = createRealisticSkinMaterial({
      map: src.map, normalMap: src.normalMap, ormSssMap: src.roughnessMap,
      microPoreMap: maps[hints.skin.microPoreTextureIndex],
      wrinkleMap: maps[hints.skin.wrinkleTextureIndex],
    });
    assert(mesh.material.isNodeMaterial);
    assert(mesh.material.microPoreMap === maps[hints.skin.microPoreTextureIndex]);
    assert(mesh.material.wrinkleMap === maps[hints.skin.wrinkleTextureIndex]);
  } else if (key.startsWith('Eye_Interior')) {
    mesh.material = createRealisticEyeInteriorMaterial({
      map: src.map, irisUvCenter: new T.Vector2(...hints.eyes.irisUvCenter),
      irisUvRadius: hints.eyes.irisUvRadius,
    });
    eyes[key.endsWith('L') ? 0 : 1] = mesh.material;
  } else if (key.startsWith('Eye_Cornea')) {
    mesh.material = createRealisticCorneaMaterial();
  } else if (key === 'Eye_TearLine') {
    mesh.material = createRealisticTearLineMaterial();
  } else if (key.startsWith('Hair')) {
    const g = mesh.geometry;
    assert(g.attributes[hints.hair.threeAttribute] && g.attributes.tangent);
    g.setAttribute('proxyNormal', g.attributes[hints.hair.threeAttribute]);
    mesh.material = createAvatarHairMaterial({
      map: src.map, flowMap: src.normalMap, depthMap: src.aoMap,
      alphaMode: hints.hair.alphaMode, alphaCutoff: src.alphaTest,
    });
    assert(hints.hair.copyVertexColors);
    mesh.material.vertexColors = src.vertexColors;
    mesh.castShadow = hints.hair.shadowCasters.includes(key);
    assert.equal(mesh.material.vertexColors, src.userData.vertexColors);
    assert.equal(mesh.castShadow, src.userData.castShadow);
    if (key === 'HairScalp') {
      assert.equal(hints.hair.vertexAlpha[key], 'COLOR_0.a');
      assert(mesh.material.vertexColors && g.attributes.color.itemSize === 4);
    }
    assert(mesh.material.flowMap && mesh.material.depthMap);
  }
}
for (const key of ['Skin', 'Eye_Cornea_L', 'Eye_Cornea_R', 'Eye_TearLine', ...hints.hair.materials]) {
  assert(materials.has(key));
}
// Inspect the buffers Three really attached, accounting for the padded
// integer vertex format and the 4096-texel morph layer row in Three r187.
let vertexBytes = 0, morphBytes = 0;
const buffers = new Set();
for (const {geometry: g} of meshes) {
  for (const attribute of [...Object.values(g.attributes), g.index]) {
    if (buffers.has(attribute)) continue;
    buffers.add(attribute);
    const index = attribute === g.index;
    const size = index || attribute.normalized ? attribute.array.BYTES_PER_ELEMENT : 4;
    const stride = index ? size : Math.ceil(size * attribute.itemSize / 4) * 4;
    vertexBytes += 4 * Math.ceil(attribute.count * stride / 4);
  }
  if (g.morphAttributes.position) {
    assert.deepEqual(Object.keys(g.morphAttributes), ['position']);
    const count = g.attributes.position.count;
    const texels = Math.min(4096,count) * Math.ceil(count / 4096);
    morphBytes += texels * g.morphAttributes.position.length * 16;
  }
}
assert.equal(sampledSkin, 1);
const rig = {
  meshes: rigs, head: scene.getObjectByName('head'), neck: scene.getObjectByName('neck'),
  leftEye: scene.getObjectByName('leftEye'), rightEye: scene.getObjectByName('rightEye'),
  leftEyeMaterial: eyes[0], rightEyeMaterial: eyes[1],
};
assert(rig.head && rig.neck && rig.leftEye && rig.rightEye && eyes[0] && eyes[1]);
const options = { seed: 1313, supportsCatExtras: false, suppressWorldBeats: true };
const driver = new TutorFaceDriver(options);
driver.captureRestPose(rig);
function sample(weights) {
  // A partial override keeps ambient micro-saccades and idle actions.
  // Pin the other 51 channels for the single-action diagnostics only.
  driver.setDebugOverride({ ...neutral, ...weights });
  driver.update({ dt: 0 });
  driver.applyToRig(rig);
  scene.updateMatrixWorld(true);
}
const channels = JSON.parse(fs.readFileSync(process.cwd() + '/contracts/arkit52.json', 'utf8')).channels;
const neutral = Object.fromEntries(channels.map(key => [key, 0]));
// Compare the live ribbon control points with the actual morphed and
// skinned Head. Check the independent per-instance skin weights too.
const ribbons = new MicroStrandRibbons({ source: skinMesh, data, tier: 'standard' });
assert.equal(ribbons.activeStrands, batch.standardCount);
ribbons.setTier('ultra');
assert.equal(ribbons.activeStrands, batch.ultraCount);
const support = new Map(Array.from(new Set(data.corners), i => [i, new T.Vector3()]));
const anchor = new T.Vector3(), root = new T.Vector3();
function checkStrandRoots() {
  ribbons.updateFromSourceMesh();
  const controls = ribbons.controlBuffer.array;
  assert(controls.every(Number.isFinite));
  for (const [i, p] of support) skinMesh.getVertexPosition(i, p).applyMatrix4(skinMesh.matrixWorld);
  for (let s = 0; s < ribbons.activeStrands; s++) {
    const b = data.weights[2*s], c = data.weights[2*s+1];
    anchor.copy(support.get(data.corners[3*s])).multiplyScalar(1-b-c)
      .addScaledVector(support.get(data.corners[3*s+1]), b)
      .addScaledVector(support.get(data.corners[3*s+2]), c);
    root.fromArray(controls, 8 * data.firstPoints[s]);
    ribbons.mesh.applyBoneTransform(s, root).applyMatrix4(ribbons.mesh.matrixWorld);
    assert(root.distanceTo(anchor) < 1e-6, 'Detached micro-strand ' + s);
  }
}
// Pass the same supplier-owned neural packet through each path. Only
// the unscaled portrait profile can apply gain. Contact survives smoothing.
const realisticProfile = 'realistic-female/lam-int8';
const portraitOptions = { ...options, speechProfile: realisticProfile };
const speech = {source:'neural', speaking:true, energy:0.7, prosody:0.9, weights:new Float32Array(52)};
for (const [name, value] of Object.entries({jawOpen:0.18, mouthLowerDownLeft:0.23, mouthUpperUpRight:0.20})) {
  speech.weights[channels.indexOf(name)] = value;
}
const saved = speech.weights.slice();
const raw = new TutorFaceDriver(options).update({dt:0, speech}).weights;
const portrait = new TutorFaceDriver(portraitOptions);
const spoken = {...portrait.update({dt:0, speech}).weights};
assert(spoken.jawOpen > 2 * raw.jawOpen && spoken.jawOpen < 0.65 && raw.jawOpen < 0.25);
assert(spoken.browInnerUp > raw.browInnerUp && spoken.cheekSquintLeft > raw.cheekSquintLeft);
const reduced = new TutorFaceDriver(portraitOptions).update({dt:0, speech, reducedMotion:true}).weights;
assert(reduced.jawOpen === spoken.jawOpen && reduced.browInnerUp < spoken.browInnerUp);
const dsp = {...speech, source:'dsp'};
assert.equal(new TutorFaceDriver(portraitOptions).update({dt:0, speech:dsp}).weights.jawOpen,
  new TutorFaceDriver(options).update({dt:0, speech:dsp}).weights.jawOpen);
// The instantaneous target and the timed response are different. Test
// the target here, then measure the aperture through the smoothed stop.
const stop = portrait.update({dt:0, speech, bilabialContact:1}).weights;
assert(stop.mouthPressLeft > 0.3 && stop.mouthPressRight > 0.3 && stop.mouthClose > 0.8);
for (const k of ['jawOpen','mouthLowerDownLeft','mouthUpperUpRight','mouthFunnel','mouthPucker','tongueOut']) {
  assert.equal(stop[k], 0);
}
const contactTrace = {};
for (const fps of [30, 60]) {
  const live = new TutorFaceDriver(portraitOptions);
  const trace = [];
  for (let n = 0; n <= fps / 5; n++) {
    const {weights} = live.update({dt:n ? 1/fps : 0, speech, bilabialContact:n ? 1 : 0});
    trace.push(channels.map(k => weights[k]));
    if (n === fps / 5) {
      assert(weights.mouthClose > 0.8 && weights.mouthPressLeft > 0.3 && weights.mouthPressRight > 0.3);
      assert.equal(weights.jawOpen, 0);
    }
  }
  contactTrace[fps] = trace;
}
assert.deepEqual(speech.weights, saved);
speech.weights[channels.indexOf('mouthPucker')] = 0.16;
const back = portrait.update({dt:0, speech}).weights;
const inputPucker = speech.weights[channels.indexOf('mouthPucker')];
assert(back.mouthPucker > 3 * inputPucker && back.mouthFunnel > inputPucker);
assert(back.mouthFunnel < back.mouthPucker && back.jawOpen > 0 && back.jawOpen < spoken.jawOpen);
// Isolate the filtered release from the idle breathing offset. Confirm
// that it settles monotonically and then holds at zero.
const startJaw = back.jawOpen;
const release = Array.from({length: 16}, () =>
  portrait.update({dt:0.01, speech:null, reducedMotion:true}).weights.jawOpen);
assert(release[0] < startJaw && release[5] > 0);
assert(release.every((v, i) => v >= 0 && (!i || v <= release[i-1])));
assert(release[6] < startJaw / 2);
assert.deepEqual(release.slice(-3), [0, 0, 0]);
assert(portrait.update({dt:1/30, speech:null}).weights.jawOpen <= 0.011);
for (const m of rigs) assert.deepEqual(Object.keys(m.morphTargetDictionary), channels);
for (const key of channels) {
  sample({ [key]: 1 });
  checkStrandRoots();
  for (const m of rigs) {
    assert(m.morphTargetInfluences.every(Number.isFinite));
    assert(Math.abs(m.morphTargetInfluences[m.morphTargetDictionary[key]] - 1) < 1e-5, key);
    assert.equal(m.morphTargetInfluences.filter(w => w > 1e-5).length, 1, key);
  }
}
// Measure the driver in the same YXZ order used for gaze. Reading
// Object3D.rotation.x directly includes a cross term from convergence.
const gaze = joint => new T.Euler().setFromQuaternion(joint.quaternion, 'YXZ');
sample({});
const left = gaze(rig.leftEye), right = gaze(rig.rightEye);
assert(left.y <= 0 && left.y > -0.03 && Math.abs(left.y + right.y) < 1e-5);
assert(Math.max(Math.abs(left.x), Math.abs(right.x)) < 1e-5);
sample({ eyeLookUpLeft: 1, eyeLookUpRight: 1 });
for (const eye of [rig.leftEye, rig.rightEye]) assert(Math.abs(gaze(eye).x + 0.45) < 1e-5);
sample({ eyeLookOutLeft: 1, eyeLookInRight: 1 });
const yaw = [rig.leftEye, rig.rightEye].map(eye => gaze(eye).y);
assert(Math.abs(yaw[1] - 0.55) < 1e-5 && yaw[0] <= yaw[1] && yaw[0] >= yaw[1] + left.y - 1e-5);
// Blinking attenuates the lid motion. The gaze bones keep their
// fixation behind the moving lid throughout the blink.
for (const blink of [0.5, 1]) {
  sample({eyeLookOutLeft:1, eyeLookInRight:1, eyeBlinkLeft:blink, eyeBlinkRight:blink});
  for (const [i,eye] of [rig.leftEye,rig.rightEye].entries()) {
    assert(Math.abs(gaze(eye).y - yaw[i]) < 1e-5);
    assert(Math.abs(eyes[i].uBlinkAmount.value - blink) < 1e-5);
  }
  for (const key of ['eyeLookOutLeft', 'eyeLookInRight']) {
    assert(Math.abs(skinMesh.morphTargetInfluences[channels.indexOf(key)] - (1 - blink)) < 1e-5);
  }
}
sample({});

// Also run combinations actually emitted for the human tutor.
let reactions = 0;
for (const id of TUTOR_REACTION_IDS) {
  const active = new TutorFaceDriver(options);
  active.captureRestPose(rig);
  active.triggerReaction(id);
  const { attackSec, durationSec } = TUTOR_REACTIONS[id];
  for (const dt of [attackSec * 0.55, attackSec * 0.45 + 0.04, durationSec * 0.2, durationSec * 0.41]) {
    const pose = active.update({ dt, activity: 'study' });
    active.applyToRig(rig);
    for (const mesh of rigs) {
      for (const key of channels) {
        const value = mesh.morphTargetInfluences[mesh.morphTargetDictionary[key]];
        assert(value >= 0 && value <= 1 && Math.abs(value - pose.weights[key]) < 1e-5, key);
      }
    }
    reactions++;
  }
  sample({});
}
const mixer = new T.AnimationMixer(scene);
let poses = 0;
for (const clip of animations) {
  const action = mixer.clipAction(clip);
  action.play();
  for (const t of [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999]) {
    mixer.setTime(t * clip.duration);
    scene.updateMatrixWorld(true);
    checkStrandRoots();
    for (const m of meshes) {
      m.skeleton.update();
      assert(m.skeleton.boneMatrices.every(Number.isFinite));
    }
    poses++;
  }
  action.stop();
}
ribbons.dispose();
// Step the workspace solver at the real frame cadence. Check that
// every spring carries a finite, small offset and replays deterministically.
assert.equal(Object.keys(solver.humanoidBones).length, 22);
assert.deepEqual(Object.keys(solver.humanoidBones).sort(),
  Object.keys(parser.json.extensions.VRMC_vrm.humanoid.humanBones).sort());
assert.equal(solver.humanoidBones.head, rig.head);
assert.equal(solver.humanoidBones.leftEye, rig.leftEye);
const springs = parser.json.extensions.VRMC_springBone.springs.map(s => {
  const [node, tip] = s.joints.map(j => scene.getObjectByName(parser.json.nodes[j.node].name));
  assert(node && tip && tip.parent === node);
  return { node, tip, rest: node.quaternion.clone(), maxMm: 0, name: s.name };
});
let ticks = 0;
function evaluateClip(clip) {
  const action = mixer.clipAction(clip);
  action.reset().play();
  solver.reset();
  const length = Math.round(clip.duration * 60);
  const result = [];
  for (let i = 1; i <= length; i++) {
    mixer.setTime(i / 60);
    solver.step(1 / 60);
    for (const spring of springs) {
      const {node, tip, rest} = spring;
      const q = node.quaternion;
      assert(Math.abs(q.length() - 1) < 1e-6);
      const offset = tip.position.clone().applyQuaternion(q)
        .distanceTo(tip.position.clone().applyQuaternion(rest)) * 1000;
      spring.maxMm = Math.max(spring.maxMm, offset);
      result.push(offset);
    }
    ticks++;
  }
  action.stop();
  solver.reset();
  return result;
}
for (const clip of animations) {
  const offsets = evaluateClip(clip);
  if (clip.name === 'shake_no') {
    const replay = evaluateClip(clip);
    for (let i = 0; i < offsets.length; i++) assert(Math.abs(offsets[i] - replay[i]) < 1e-6);
  }
}
for (const s of springs) assert(s.maxMm > 0 && s.maxMm < 6, s.name + ' ' + s.maxMm);
console.log(JSON.stringify({
  vertexBytes, morphBytes, ticks, springMaxMm: Object.fromEntries(springs.map(s => [s.name, s.maxMm])),
  three: T.REVISION, morphs: channels.length, draws: meshes.length, headDraws: rigs.length,
  clips: animations.length, poses, reactions, eyeBindings: eyes.length, stats, contactTrace,
}));
"""
    )
    bundle = subprocess.run(
        [
            str(engines[0]),
            "--bundle",
            "--format=esm",
            # Bundle workspace imports (including the shared ARKit dictionary)
            # and keep Three.js external for its native WebGPU module graph.
            "--external:three",
            "--platform=node",
            "--target=node26",
            "--loader=ts",
        ],
        input=source,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert bundle.returncode == 0, bundle.stderr
    process = subprocess.run(
        [
            "node",
            "--permission",
            *(
                f"--allow-fs-read={ROOT / rel}"
                for rel in ("node_modules/*", "package.json", "contracts/arkit52.json")
            ),
            "--input-type=module",
            "-e",
            bundle.stdout,
        ],
        input=GLB.read_bytes(),
        cwd=ROOT,
        capture_output=True,
        check=False,
        timeout=90,
    )
    assert process.returncode == 0, process.stderr.decode(errors="replace")[-1600:]
    result = json.loads(process.stdout)
    _check_spoken_aperture(decoded, result["contactTrace"])
    assert result["morphs"] == 52 and result["headDraws"] == len(HEAD)
    assert result["draws"] == sum(len(parts) for parts in qa["byMesh"].values())
    assert result["clips"] == len(CLIPS) and result["poses"] == 7 * len(CLIPS)
    assert result["eyeBindings"] == 2 and result["reactions"] >= 60
    assert result["ticks"] > 1900
    assert result["vertexBytes"] == qa["sceneVram"]["verticesAndIndicesBytes"]
    assert result["morphBytes"] == qa["sceneVram"]["denseMorphBytes"]
    assert set(result["springMaxMm"]) == set(manifest["rig"]["springBoneChains"])
    assert all(0 < offset < 6 for offset in result["springMaxMm"].values())
    tex = result["stats"]
    assert tex["bytes"] == qa["sceneVram"]["textures8bppMipBytes"]
    assert tex["etc1s"] == qa["textures"]["counts"]["ETC1S"]
    assert tex["uastc"] == qa["textures"]["counts"]["UASTC"]
    assert tex["images"] == tex["etc1s"] + tex["uastc"] == 17 and tex["mips"] == 172
