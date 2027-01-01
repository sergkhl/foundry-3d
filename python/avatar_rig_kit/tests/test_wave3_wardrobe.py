"""Regression checks for the shipped starter wardrobe and its tracked sidecars."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from avatar_rig_kit._tooling import image_bytes, read_glb, read_primitive, run_blender_script
from avatar_rig_kit._weights import Skeleton, skin_vertices, unpack_weights
from avatar_rig_kit.armpit_qa import (
    _ktx_rgba8,
    audit_glb_shoulder_armpit,
    audit_shoulder_armpit_deformation,
    load_npz_clip_transforms,
)
from avatar_rig_kit.cage_baker import CageProjector, read_cage_bin
from avatar_rig_kit.hair_card_gen.binding import bind_hair
from avatar_rig_kit.hair_card_gen.fit import BAND_SLOPE, BAND_Y, GOGGLE_OFFSET
from avatar_rig_kit.trait_basis import read_trait_basis
from avatar_rig_kit.wearable_bvh_qa import SCULPT_CORNERS, check_bvh_intersections

ROOT = Path(__file__).resolve().parents[3]
LIBRARY = ROOT / "assets-library"
BASES = ("protagonist-masculine", "protagonist-feminine")
TIERS = ("desktop", "mobile")
GARMENTS = {
    "explorer-tshirt": "tops",
    "explorer-field-pants": "bottoms",
    "explorer-boots": "boots",
    "explorer-ceramic-suit": "suit",
    "explorer-tech-jacket": "outerwear",
    "explorer-survey-cloak": "backAccessory",
}
GEAR = ("forehead-goggles", "explorer-helmet")
CLOAK = "explorer-survey-cloak"
SUIT = "explorer-ceramic-suit"
CHANNELS = {"R": "suitPrimaryHex", "G": "suitSecondaryHex", "B": "suitAccentHex", "A": "metalTrimHex"}


@pytest.fixture(scope="module")
def catalog():
    assets = json.loads((LIBRARY / "catalog.json").read_text())["assets"]
    return {k: assets[k] for k in (*GARMENTS, *GEAR)}


@pytest.fixture(scope="module")
def synced(catalog):
    files = [
        LIBRARY / f["path"] for e in catalog.values() for f in e["files"] if not f["path"].endswith(".json")
    ]
    if not any(p.exists() for p in files):
        pytest.skip("Binary library is not synced in this metadata-only checkout")
    assert all(p.is_file() for p in files), "Incomplete binary wardrobe"
    return catalog


@pytest.mark.parametrize("item", (*GARMENTS, *GEAR))
def test_catalog_inventory_and_role_identity(catalog, item):
    entry = catalog[item]
    assert json.loads((LIBRARY / "wearables" / item / "manifest.json").read_text()) == entry
    m = entry["metadata"]
    assert entry["id"] == item and m["slot"] == GARMENTS.get(item, "headAccessory")
    bases = set(BASES)
    assert set(m["fits"].values()) == bases
    if item in GEAR:
        assert m["socket"] == "Socket_Head" and m["parentBone"] == "head"
        assert set(m["headFits"]) == bases
        for fit in m["headFits"].values():
            assert len(fit["scale"]) == 3 and all(0.8 < k < 1.1 for k in fit["scale"])
            assert np.linalg.norm(fit["offsetM"]) < 0.01
    else:
        assert set(m["fitFiles"]) == bases and m["cageRecordBytes"] == 20
        for base in bases:
            assert set(m["fitFiles"][base]) == set(TIERS)
            for tier, fit in m["fitFiles"][base].items():
                cut = json.loads((LIBRARY / fit["deleteGroup"]).read_text())
                assert (cut["asset"], cut["tier"], cut["index_space"]) == (base, tier, "packed")
                assert cut["hideRegionMask"] == sum(1 << r for r in cut["hiddenRegions"])
                assert (cut["triangles_pruned"] == 0) == (item == CLOAK)
                for key in ("vertex", "triangle"):
                    indices = cut[key + "_indices"]
                    assert indices == sorted(set(indices))
    if item != GEAR[0]:
        assert m["tintChannels"] == CHANNELS
        assert {f["tier"] for f in entry["files"] if f["role"] == "tint_ktx2"} == set(TIERS)
    assert len({(f["role"], f["tier"]) for f in entry["files"]}) == len(entry["files"])
    for f in entry["files"]:
        path = LIBRARY / f["path"]
        assert path.parent == LIBRARY / "wearables" / item
        if path.exists() or path.suffix == ".json":
            assert path.stat().st_size == f["sizeBytes"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == f["sha256"]


def test_contract_rejects_mutated_cloth_fits_dyes_and_cuts():
    if not shutil.which("node") or not (ROOT / "node_modules").is_dir():
        pytest.skip("Workspace JavaScript dependencies unavailable")
    # Negative controls use the public validators without modifying the library.
    code = """
    import {strict as assert} from 'node:assert';
    import {readFileSync} from 'node:fs';
    import {validateWardrobeEntry, validateWardrobeDelete, validateCeramicCalibration} from './contracts/check-contracts.mjs';
    const data = JSON.parse(readFileSync('assets-library/catalog.json')).assets;
    const cloak = data['explorer-survey-cloak'];
    validateWardrobeEntry(cloak);
    for (const [key, value] of Object.entries({vertexCount:281, substeps:2, anchorBone:'hips', fallback:null,
        maxActivePanels:2, pinUvVThreshold:.4, bendCompliance:.001, maxDistanceM:.23,
        iterations:3, hullBones:[], panelMesh:'Cloak_Yoke'})) {
      const broken = structuredClone(cloak);
      broken.metadata.clothSim[key] = value;
      assert.throws(() => validateWardrobeEntry(broken), /clothSim/);
    }
    const top = structuredClone(data['explorer-tshirt']);
    const base = 'protagonist-masculine';
    const fit = top.metadata.fitFiles[base].mobile;
    const cut = JSON.parse(readFileSync('assets-library/' + fit.deleteGroup));
    validateWardrobeDelete(cut, base, 'mobile');
    cut.triangle_indices[1] = cut.triangle_indices[0];
    assert.throws(() => validateWardrobeDelete(cut, base, 'mobile'));
    fit.cage = top.metadata.fitFiles['protagonist-feminine'].mobile.cage;
    assert.throws(() => validateWardrobeEntry(top));
    const helm = structuredClone(data['explorer-helmet']);
    helm.metadata.tintChannels.G = 'suitAccentHex';
    assert.throws(() => validateWardrobeEntry(helm));
    const m = Uint8Array.from([...Array(12).fill([0,255,0,0]).flat(), 0,0,255,0]);
    const albedo = new Uint8Array(m.length).fill(240);
    validateCeramicCalibration(m, albedo);
    albedo[2] = 40;
    assert.throws(() => validateCeramicCalibration(m, albedo), /non-neutral/);
    """
    subprocess.run(["node", "--input-type=module", "-e", code], cwd=ROOT, check=True)


def test_fast_gate_rejects_changed_input_evidence_and_measurements(tmp_path, monkeypatch):
    """A cached success must never authorize a different delivery or trace."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/wardrobe"))
    import verify

    incoming = tmp_path / "sample.glb"
    trace = tmp_path / "sample.f32"
    incoming.write_bytes(b"model")
    trace.write_bytes(b"frame")
    monkeypatch.setattr(verify, "inputs", lambda: verify.digest([incoming], tmp_path))
    monkeypatch.setattr(verify, "evidence", lambda work: verify.digest([trace], tmp_path))
    monkeypatch.setattr(verify, "audit_reports", lambda work: {"contacts": 0})
    report = {
        "inputsSHA256": verify.inputs(),
        "evidenceSHA256": verify.evidence(tmp_path),
        "contacts": 0,
        "triangles": 14000,
    }
    report["summarySHA256"] = verify.summary_hash(report)
    path = tmp_path / verify.REPORT
    path.write_text(json.dumps(report))
    assert verify.quick(tmp_path)["triangles"] == 14000
    incoming.write_bytes(b"Model")
    with pytest.raises(ValueError, match="Stale inputs"):
        verify.quick(tmp_path)
    incoming.write_bytes(b"model")
    trace.write_bytes(b"Frame")
    with pytest.raises(ValueError, match="incomplete check"):
        verify.quick(tmp_path)
    trace.write_bytes(b"frame")
    path.write_text(json.dumps({**report, "triangles": 123}))
    with pytest.raises(ValueError, match="delivery measurements"):
        verify.quick(tmp_path)
    trace.unlink()
    with pytest.raises(FileNotFoundError):
        verify.quick(tmp_path)


def check_ldr(data, *, linear, etc1s=False):
    assert data[:12] == b"\xabKTX 20\xbb\r\n\x1a\n"
    dfd = int.from_bytes(data[48:52], "little")
    assert data[dfd + 12] == (163 if etc1s else 166)  # ETC1S or LDR UASTC only
    assert int.from_bytes(data[44:48], "little") == (1 if etc1s else 2)
    assert data[dfd + 14] == (1 if linear else 2)


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("tier", TIERS)
def test_projection_indices_skin_and_outfit_budget(synced, base, tier):
    stem = base.replace("-", "_")
    folder = LIBRARY / "bases" / base
    doc = read_glb(folder / f"{stem}_{tier}.glb")
    body, faces, _ = read_primitive(doc, "Body")
    _, head, _ = read_primitive(doc, "Head")
    v = body["POSITION"].astype(float)
    basis = read_trait_basis(folder / f"{stem}_traits_{tier}.bin")
    tris, cuts = {}, {}
    for item in GARMENTS:
        m = synced[item]["metadata"]
        fit = m["fitFiles"][base][tier]
        garment = read_glb(LIBRARY / fit["glb"])
        a, f, _ = read_primitive(garment, m["cageMesh"])
        n = len(garment.data["skins"][0]["joints"])
        assert 64 <= n <= 96 and a["JOINTS_0"].max() < n
        assert a["WEIGHTS_0"].shape[1] <= 4
        np.testing.assert_allclose(a["WEIGHTS_0"].sum(axis=1), 1.0, atol=1e-6)
        assert np.isfinite(a["NORMAL"]).all() and np.isfinite(a["TANGENT"]).all()
        p = a["POSITION"].astype(float)
        cage = read_cage_bin(LIBRARY / fit["cage"])
        projector = CageProjector(cage, v, faces, p)
        np.testing.assert_allclose(projector.project(v), p, atol=1e-6)
        for scale in SCULPT_CORNERS:
            np.testing.assert_allclose(projector.project(v * scale, scale=scale), p * scale, atol=1e-6)
        for build in (-1, 1):
            q = projector.project(basis.apply("Body", v, {"build": build}))
            assert np.isfinite(q).all() and np.max(np.abs(p - q)) < 0.09
        if item in ("explorer-boots", SUIT):
            for sign in (-1, 1):
                assert 0 <= p[sign * p[:, 0] > 0, 1].min() < 0.002
        cut = json.loads((LIBRARY / fit["deleteGroup"]).read_text())
        assert cut["source_triangles"] == len(faces) and cut["source_vertices"] == len(v)
        visible = np.ones(len(faces), bool)
        visible[cut["triangle_indices"]] = False
        assert len(np.unique(faces[visible])) == cut["vertices_after_bake"]
        assert not np.intersect1d(faces[visible], cut["vertex_indices"]).size
        cuts[item] = set(cut["triangle_indices"])
        tris[item] = len(f) + (len(read_primitive(garment, "Cloak_Panel")[1]) if item == CLOAK else 0)
        assert tris[item] == fit["triangles"]
        for index in range(3):
            check_ldr(
                image_bytes(garment, index),
                linear=index != 0,
                etc1s=False,
            )
        check_ldr((LIBRARY / fit["tintMask"]).read_bytes(), linear=True)
    if tier == "desktop":
        for top in ("explorer-tshirt", "explorer-tech-jacket"):
            outfit = {top, "explorer-field-pants", "explorer-boots"}
            for group in (outfit, outfit | {CLOAK}):
                pruned = set.union(*(cuts[k] for k in group))
                total = len(head) + len(faces) - len(pruned) + sum(tris[k] for k in group)
                assert total <= 30000, (base, group, total)
    if tier == "mobile":
        assert tris["explorer-tshirt"] <= 2200 and tris["explorer-field-pants"] <= 2600
        assert tris["explorer-boots"] <= 1800
        for top in ("explorer-tshirt", "explorer-tech-jacket", SUIT):
            outfit = {top} if top == SUIT else {top, "explorer-field-pants", "explorer-boots"}
            for group in (outfit, outfit | {CLOAK}):
                pruned = set.union(*(cuts[k] for k in group))
                total = len(head) + len(faces) - len(pruned) + sum(tris[k] for k in group)
                assert total <= 15000, (base, group, total)


@pytest.mark.parametrize("base", BASES)
def test_welded_grid_pin_ramp_and_fallback_chains(synced, base):
    m = synced[CLOAK]["metadata"]
    config = m["clothSim"]
    assert config["fallback"] == "VRMC_springBone" and config["maxActivePanels"] == 1
    assert config["anchorBone"] == "upperChest" and len(set(config["hullBones"])) == 10
    assert (config["substeps"], config["iterations"]) == (1, 2)
    assert (config["bendCompliance"], config["maxDistanceM"], config["poseDamping"]) == (1.18, 0.034, 0.168)
    grids = []
    for tier in TIERS:
        doc = read_glb(LIBRARY / m["fitFiles"][base][tier]["glb"])
        j = doc.data
        assert j["scenes"][0]["extras"]["clothSim"] == config
        assert {g["name"] for g in j["meshes"]} == {"Cloak_Yoke", "Cloak_Panel"}
        marked = [node for node in j["nodes"] if node.get("extras", {}).get("clothPanel")]
        assert len(marked) == 1 and marked[0]["name"] == "Cloak_Panel"
        assert "cage" not in marked[0]["extras"] and "deleteGroup" not in marked[0]["extras"]
        a, f, _ = read_primitive(doc, "Cloak_Panel")
        assert len(f) == 450 and len(np.unique(f)) == len(np.unique(a["POSITION"], axis=0)) == 256
        edges = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        _, count = np.unique(edges, axis=0, return_counts=True)
        assert len(count) == 705 and (count == 2).sum() == 645 and (count == 1).sum() == 60
        u, v = a["TEXCOORD_0"].T
        ramp = a["COLOR_0"][:, 0]
        np.testing.assert_array_equal(ramp == 0, v >= 0.93)
        assert (ramp == 0).sum() == 32 and np.all(ramp[v == 0] == 1)
        assert (np.diff(ramp[np.lexsort((-v, u))].reshape(16, 16), axis=1) >= 0).all()
        # The pinned edge must coincide with, and deform with, the yoke.
        yoke, _, _ = read_primitive(doc, "Cloak_Yoke")
        nodes = j["skins"][0]["joints"]
        anchor = next(i for i, ref in enumerate(nodes) if j["nodes"][ref]["name"] == "upperChest")
        pins = (yoke["JOINTS_0"][:, 0] == anchor) & (yoke["WEIGHTS_0"][:, 0] == 1)
        assert np.all(a["JOINTS_0"][ramp == 0, 0] == anchor)
        assert np.all(a["WEIGHTS_0"][ramp == 0, 0] == 1)
        seam = a["POSITION"][v == 1]
        assert len(seam) == 16
        assert set(map(tuple, seam)) <= set(map(tuple, yoke["POSITION"][pins]))
        hem = a["POSITION"][v == 0][np.argsort(u[v == 0])]
        boot_fit = synced["explorer-boots"]["metadata"]["fitFiles"][base][tier]
        boot = read_primitive(read_glb(LIBRARY / boot_fit["glb"]), "Explorer_Boots")[0]["POSITION"]
        heel = boot[boot[:, 1] < 0.13, 2].min()
        centre = hem[6:10].mean(0)
        assert 0.06 <= heel - centre[2] <= heel - hem[:, 2].min() <= 0.14
        anchor_point = seam[np.argsort(u[v == 1])][6:10].mean(0)
        height, depth = (anchor_point - centre)[1:]
        assert height > 1 and np.degrees(np.arctan2(abs(depth), height)) < 1
        assert 0.14 < hem[:, 1].min() and hem[:, 1].max() < 0.26
        springs = j["extensions"]["VRMC_springBone"]
        joints = [bone for s in springs["springs"] for bone in s["joints"]]
        assert 4 <= len(springs["springs"]) <= 6 and len(joints) <= 18
        assert all("VRMC_springBone_limit" in bone["extensions"] for bone in joints)
        for chain in springs["springs"]:
            for i, bone in enumerate(chain["joints"]):
                angle = bone["extensions"]["VRMC_springBone_limit"]["limit"]["spherical"]
                assert angle["pitch"] == ([-0.065, 0.641] if i == 0 else [-0.049, 0.405])
                assert angle["yaw"] == [-0.017, 0.017]
                assert bone["gravityDir"] == [0, -1, 0] and bone["gravityPower"] > 0
        blockers = {j["nodes"][c["node"]]["name"] for c in springs["colliders"]}
        for side in ("left", "right"):
            assert {side + "Foot", side + "LowerLeg"} <= blockers
        assert len(j["skins"][0]["joints"]) <= 82
        assert np.any(a["JOINTS_0"][a["WEIGHTS_0"] > 0] >= 64)
        # Meshopt can rotate the starting corner of a triangle. Start at
        # its least vertex and retain the two oriented edges in order.
        first = np.argmin(f, axis=1)[:, None]
        f = np.take_along_axis(f, (first + np.arange(3)) % 3, axis=1)
        grids.append((*[a[k] for k in ("POSITION", "JOINTS_0", "WEIGHTS_0", "TEXCOORD_0", "COLOR_0")], f))
    for hi, lo in zip(*grids, strict=True):
        np.testing.assert_array_equal(hi, lo)


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("tier", TIERS)
def test_cloak_emblem_stays_round_on_the_lowered_shoulder(synced, base, tier, monkeypatch):
    """Measure the gold border on the draped cloth. The flat UV chart is skewed."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/wardrobe"))
    from patterns import layout

    fit = synced[CLOAK]["metadata"]["fitFiles"][base][tier]
    doc = read_glb(LIBRARY / fit["glb"])
    a, f, _ = read_primitive(doc, "Cloak_Yoke")
    sk = Skeleton.from_gltf(doc)
    clip = LIBRARY / "bases" / base / "clips/idle.npz"
    _, pose = load_npz_clip_transforms(clip, sk, max_frames=1)[0]
    weights = unpack_weights(a["JOINTS_0"], a["WEIGHTS_0"], len(sk.names))
    points = skin_vertices(a["POSITION"], weights, pose)

    # Project gold texels onto the exact shoulder triangles in Idle 00.
    lo, hi = np.array(layout("survey-cloak")["badge"]).reshape(2, 2) / 1024
    uv = a["TEXCOORD_0"][f]
    patch = ((uv > lo) & (uv < hi)).all(axis=(1, 2))
    mask = _ktx_rgba8((LIBRARY / fit["tintMask"]).read_bytes())
    y, x = np.nonzero(mask[:, :, 2] >= 128)
    dye = (np.column_stack((x, y)) + 0.5) / len(mask)
    gold = dye[((dye > lo) & (dye < hi)).all(axis=1)]
    assert len(gold) > 80 and patch.any()
    inv = np.linalg.inv(np.pad(uv[patch], ((0, 0), (0, 0), (0, 1)), constant_values=1))
    bary = np.pad(gold, ((0, 0), (0, 1)), constant_values=1) @ inv
    face = bary.min(axis=2).argmax(axis=0)
    local = bary[face, np.arange(len(face))]
    assert np.all(local >= -1e-4)
    xyz = np.einsum("ij,ijk->ik", local, points[f[patch][face]])

    # Measure across 48 directions in the tangent plane of the embroidery.
    centered = xyz - xyz.mean(axis=0)
    axes = np.linalg.svd(centered, full_matrices=False)[2][:2]
    phi = np.linspace(0, np.pi, 48, endpoint=False)
    diameter = np.ptp(centered @ axes.T @ np.array([np.cos(phi), np.sin(phi)]), axis=0)
    assert 0.07 < diameter.min() <= diameter.max() < 0.12
    assert diameter.max() / diameter.min() < 1.2


@pytest.mark.parametrize("item", [SUIT, "explorer-helmet"])
@pytest.mark.parametrize("tier", TIERS)
def test_neutral_plates_and_visor(synced, item, tier):
    entry = synced[item]
    assert entry["metadata"]["defaultTints"]["suitSecondaryHex"] == "#f5f4f0"
    files = {f["role"]: LIBRARY / f["path"] for f in entry["files"] if f["tier"] == tier}
    check_ldr(files["tint_ktx2"].read_bytes(), linear=True)
    mask = _ktx_rgba8(files["tint_ktx2"].read_bytes())
    plate = np.all(mask == [0, 255, 0, 0], axis=2)
    assert plate.mean() > 0.1 and 0 < (mask[:, :, 2] > 224).sum() < plate.sum() / 4
    for key, path in files.items():
        if key.endswith("_glb"):
            doc = read_glb(path)
            pixels = _ktx_rgba8(image_bytes(doc, 0))[plate, :3].astype(int)
            assert np.max(np.abs(pixels - 240)) <= 2
            assert np.ptp(pixels, axis=1).max() == 0
            if item == "explorer-helmet":
                visor = next(m for m in doc.data["materials"] if m.get("extras", {}).get("visorMaterial"))
                assert visor["alphaMode"] == "BLEND" and "emissiveTexture" in visor
                assert (visor["extras"]["minOpacity"], visor["extras"]["maxOpacity"]) == (0.15, 0.95)


@pytest.mark.parametrize("tier", TIERS)
def test_split_collar_has_a_bevel_metal_return_and_separate_lining(synced, tier, monkeypatch):
    """UV splits in the GLB must meet at the physical edge of each cheek guard."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/wardrobe"))
    from patterns import ARMOUR_TILES

    m = synced[SUIT]["metadata"]
    for fit in m["fitFiles"].values():
        doc = read_glb(LIBRARY / fit[tier]["glb"])
        a, _, _ = read_primitive(doc, m["cageMesh"])
        p = 1000 * a["POSITION"]
        u, v = 1024 * a["TEXCOORD_0"].T

        def surface(tile, p=p, u=u, v=v):
            x0, y0, x1, y1 = ARMOUR_TILES[tile]
            return p[(u > x0) & (u < x1) & (v > y0) & (v < y1)]

        face = surface("gorget")
        assert np.ptp(face[:, 1]) > 60 and np.abs(face[face[:, 2] > 0, 0]).min() > 45
        assert np.linalg.norm(face[:, None] - surface("band"), axis=-1).min() > 9
        rim = None
        for name in ("gorget", "plate", "metal", "band"):
            points = surface(name)
            current = set(map(tuple, points[points[:, 1] > face[:, 1].min() - 6]))
            if rim is not None:
                joint = np.asarray(list(rim & current))
                assert len(joint) >= 32
                for side in (-1, 1):
                    assert np.ptp(joint[joint[:, 0] * side > 0, 2]) > 150
            rim = current

        # Both tiers need separate shoulder keepers and upper arm plates.
        # A white area on the sleeve chart has no shell with a shared edge.
        sk = Skeleton.from_gltf(doc)
        reach, height, _ = 1000 * sk.rest[sk.names.index("leftUpperArm"), :3, 3]
        wall = set(map(tuple, surface("metal" if tier == "mobile" else "plate")))
        for tile, low, high in (("truss", 0.42, 0.79), ("cuff", 1.55, 1.98)):
            guard = surface(tile)
            for side in (-1, 1):
                span = guard[:, 0] * side / reach
                patch = guard[(span > low) & (span < high) & (guard[:, 1] > height)]
                joint = np.asarray(list(wall.intersection(map(tuple, patch))))
                assert len(joint) >= 8 and joint[:, 2].min() < -40 and joint[:, 2].max() > 35


@pytest.mark.parametrize(
    "item,base",
    [(item, base) for item in ("explorer-tshirt", SUIT, "explorer-tech-jacket") for base in BASES],
)
@pytest.mark.parametrize("tier", TIERS)
def test_packed_armpits_in_locomotion(synced, item, base, tier):
    m = synced[item]["metadata"]
    clips = LIBRARY / "bases" / base / "clips"
    limit = 0.005
    report = audit_glb_shoulder_armpit(
        LIBRARY / m["fitFiles"][base][tier]["glb"],
        mesh_name=m["cageMesh"],
        clip_paths=[clips / (key + ".npz") for key in ("idle", "walk", "run")],
        max_frames_per_clip=4,
        include_standard_poses=False,
        max_crater_depth_m=limit,
    )
    assert report["ok"], report["failures"]
    assert report["max_inverted_triangles"] == 0 and report["max_crater_depth_m"] < limit


@pytest.mark.parametrize("tier", TIERS)
def test_stand_collar_retains_skin_below_the_neck_joint(synced, tier):
    """Keep the cut edge recessed even in the original human's forward lean."""
    fits = synced["explorer-tech-jacket"]["metadata"]["fitFiles"]
    for base, files in fits.items():
        stem = base.replace("-", "_")
        doc = read_glb(LIBRARY / "bases" / base / f"{stem}_{tier}.glb")
        body, faces, _ = read_primitive(doc, "Body")
        sk = Skeleton.from_gltf(doc)
        neck = sk.rest[sk.names.index("neck"), 1, 3]
        cut = json.loads((LIBRARY / files[tier]["deleteGroup"]).read_text())
        centers = body["POSITION"][faces[cut["triangle_indices"]]].mean(1)
        assert centers[abs(centers[:, 0]) < 0.085, 1].max() < neck - 0.045, base


@pytest.mark.parametrize("tier", TIERS)
def test_shirt_hem_badge_and_jacket_materials(synced, tier):
    # Sample occupied UVs in the shipped KTX2, ignoring unused atlas space.
    for item in ("explorer-tech-jacket", "explorer-tshirt"):
        m = synced[item]["metadata"]
        for variants in m["fitFiles"].values():
            files = variants[tier]
            doc = read_glb(LIBRARY / files["glb"])
            a, f, _ = read_primitive(doc, m["cageMesh"])
            mask = _ktx_rgba8((LIBRARY / files["tintMask"]).read_bytes())
            uv = a["TEXCOORD_0"][f].mean(1)
            x, y = np.floor(uv * mask.shape[1::-1]).astype(int).T
            occupied = mask[y, x]
            if item == "explorer-tshirt":
                assert occupied[:, 2].max() == 0
                hips = Skeleton.from_gltf(doc)
                assert a["POSITION"][:, 1].min() < hips.rest[hips.names.index("hips"), 1, 3]
            else:
                roughness = _ktx_rgba8(image_bytes(doc, 2))[y, x, 1] / 255
                navy, white = (np.median(roughness[occupied[:, i] > 240]) for i in (0, 1))
                assert 0.78 <= navy <= 0.84 and 0.35 <= white <= 0.42


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("tier", TIERS)
def test_idle_hem_covers_waistband(synced, base, tier, monkeypatch):
    """Check the full circumference, including the raised edge over the buckle."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/wardrobe"))
    from patterns import layout
    from tripo_cut import RECTS

    # Intersect the actual posed edges with half-planes at 0.5 degree intervals.
    # Measuring just the four cardinal views misses the off-axis tuck.
    angles = np.deg2rad(np.arange(0, 360, 0.5) + 0.012)
    radial = np.stack((np.sin(angles), np.cos(angles)))
    normals = np.stack((radial[1], -radial[0]))

    def profile(item, charts, belt=False):
        m = synced["explorer-" + item]["metadata"]
        doc = read_glb(LIBRARY / m["fitFiles"][base][tier]["glb"])
        a, f, _ = read_primitive(doc, m["cageMesh"])
        sk = Skeleton.from_gltf(doc)
        path = LIBRARY / "bases" / base / "clips/idle.npz"
        _, pose = load_npz_clip_transforms(path, sk, max_frames=1)[0]
        w = unpack_weights(a["JOINTS_0"], a["WEIGHTS_0"], len(sk.names))
        v = skin_vertices(a["POSITION"], w, pose)
        uv = a["TEXCOORD_0"][f].mean(1) * 1024
        use = np.zeros(len(f), bool)
        for chart in charts:
            x, y, right, bottom = (RECTS if item == "field-pants" else layout(item))[chart]
            use |= np.all((uv > [x, y]) & (uv < [right, bottom]), axis=1)
        f = f[use & (v[f, 1].min(1) < 1.07)]
        p, q = v[f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)].transpose(1, 0, 2)
        start, end = p[:, [0, 2]] @ normals, q[:, [0, 2]] @ normals
        edge, angle = np.nonzero((start * end <= 0) & (abs(start - end) > 1e-10))
        t = start[edge, angle] / (start - end)[edge, angle]
        points = p[edge] + t[:, None] * (q[edge] - p[edge])
        forward = (points[:, [0, 2]] * radial[:, angle].T).sum(1) > 0
        heights = np.full(len(angles), -np.inf if belt else np.inf)
        (np.maximum if belt else np.minimum).at(heights, angle[forward], points[forward, 1])
        assert np.isfinite(heights).all()
        return heights

    waist = profile("field-pants", ["band"], belt=True)
    for item, charts in (("tshirt", ["welt"]), ("tech-jacket", ["body", "zip"])):
        coverage_mm = (waist - profile(item, charts)) * 1000
        assert coverage_mm.min() > 0, (item, base, tier, coverage_mm.min())


@pytest.mark.parametrize("tier", TIERS)
def test_feminine_waist_clearance_in_stride(synced, tier):
    """Include the trouser fabric inside the waistband as well as the hardware."""
    base = "protagonist-feminine"
    folder = LIBRARY / "bases" / base
    sk = Skeleton.from_gltf(read_glb(folder / f"protagonist_feminine_{tier}.glb"))
    frames = dict(load_npz_clip_transforms(folder / "clips/run.npz", sk, max_frames=10_000))

    def waist(item):
        m = synced["explorer-" + item]["metadata"]
        doc = read_glb(LIBRARY / m["fitFiles"][base][tier]["glb"])
        a, f, _ = read_primitive(doc, m["cageMesh"])
        v = a["POSITION"].astype(float)
        w = unpack_weights(a["JOINTS_0"], a["WEIGHTS_0"], len(sk.names))
        use = (v[f, 1].max(1) > 0.80) & (v[f, 1].min(1) < 1.08)
        return v, w, f[use]

    pants, pw, pf = waist("field-pants")
    for item in ("tshirt", "tech-jacket"):
        top, tw, tf = waist(item)
        for label, pose in frames.items():
            inner = skin_vertices(pants, pw, pose)
            outer = skin_vertices(top, tw, pose)
            assert check_bvh_intersections(outer, tf, inner, pf) == 0, (label, item, tier)


@pytest.mark.parametrize("item,build", [(SUIT, -1), ("explorer-tech-jacket", 1), ("explorer-tshirt", 1)])
def test_deep_landing_after_build_projection(synced, item, build, monkeypatch):
    """The inner thigh return and the dipped clavicle are critical on opposite builds."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/wardrobe"))
    from patterns import ARMOUR_TILES

    base = "protagonist-masculine"
    folder = LIBRARY / "bases" / base
    rig = read_glb(folder / "protagonist_masculine_desktop.glb")
    sk = Skeleton.from_gltf(rig)
    body, triangles, _ = read_primitive(rig, "Body")
    bind = body["POSITION"].astype(float)
    basis = read_trait_basis(folder / "protagonist_masculine_traits_desktop.bin")
    m = synced[item]["metadata"]
    fit = m["fitFiles"][base]["desktop"]
    a, f, _ = read_primitive(read_glb(LIBRARY / fit["glb"]), m["cageMesh"])
    cp = CageProjector(read_cage_bin(LIBRARY / fit["cage"]), bind, triangles, a["POSITION"])
    q = cp.project(basis.apply("Body", bind, {"build": build})).astype(float)
    w = unpack_weights(a["JOINTS_0"], a["WEIGHTS_0"], len(sk.names))
    motion = dict(load_npz_clip_transforms(folder / "clips/land.npz", sk, max_frames=64))
    if item == SUIT:
        x0, y0, x1, y1 = ARMOUR_TILES["leg"]
        u, v = 1024 * a["TEXCOORD_0"][f].mean(1).T
        liner = (x0 < u) & (u < x1) & (y0 < v) & (v < y1)
        x, y, z = a["POSITION"][f].mean(1).T
        medial = (abs(x) < 0.12) & (y > 0.55) & (y < 0.75) & (z > 0)
        shell, cloth = f[medial & ~liner], f[medial & liner]
        assert len(shell) and len(cloth)
    for frame in range(6, 11):
        name = f"land:f{frame}"
        matrix = motion[name]
        x = skin_vertices(q, w, matrix)
        if item == SUIT:
            assert check_bvh_intersections(x, shell, x, cloth) == 0, name
        else:
            result = audit_shoulder_armpit_deformation(
                q,
                x,
                f,
                joint_positions=dict(zip(sk.names, sk.rest[:, :3, 3], strict=True)),
                skin_weights=w,
                bone_transforms=matrix,
                bone_names=sk.names,
                pose_name=name,
                max_crater_depth_m=0.005,
            )
            assert result["ok"] and result["max_crater_depth_m"] < 0.005, result["failures"]


@pytest.mark.parametrize("tier", TIERS)
def test_ceramic_fastener_stays_proud_at_takeoff(synced, tier):
    """The shoulder turn at Jump 04 loads the outer edge of the strap."""
    metadata = synced[SUIT]["metadata"]
    for base in BASES:
        folder = LIBRARY / "bases" / base
        rig = read_glb(folder / f"{base.replace('-', '_')}_{tier}.glb")
        sk = Skeleton.from_gltf(rig)
        fit = metadata["fitFiles"][base][tier]
        attrs, faces, _ = read_primitive(read_glb(LIBRARY / fit["glb"]), metadata["cageMesh"])
        rest = attrs["POSITION"].astype(float)
        weights = unpack_weights(attrs["JOINTS_0"], attrs["WEIGHTS_0"], len(sk.names))
        poses = dict(load_npz_clip_transforms(folder / "clips/jump.npz", sk, max_frames=64))
        for frame in ("jump:f3", "jump:f4"):
            pose = poses[frame]
            result = audit_shoulder_armpit_deformation(
                rest,
                skin_vertices(rest, weights, pose),
                faces,
                joint_positions=dict(zip(sk.names, sk.rest[:, :3, 3], strict=True)),
                skin_weights=weights,
                bone_transforms=pose,
                bone_names=sk.names,
                pose_name=frame,
                max_crater_depth_m=0.005,
            )
            assert result["ok"] and result["max_crater_depth_m"] < 0.005, (base, result["failures"])


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("tier", TIERS)
def test_tuck_lengths_and_both_temples(synced, base, tier):
    directory = LIBRARY / "wearables/protagonist-hair"
    hair = json.loads((directory / "manifest.json").read_text())
    assert hair == json.loads((LIBRARY / "catalog.json").read_text())["assets"]["protagonist-hair"]
    name = f"hair_feathered_layers_{tier}.glb"
    item = next(f for f in hair["files"] if Path(f["path"]).name == name)
    assert item["sha256"] == hashlib.sha256((directory / name).read_bytes()).hexdigest()
    bind = read_glb(LIBRARY / "bases" / base / (base.replace("-", "_") + f"_{tier}.glb"))
    groom = bind_hair(read_glb(directory / name), Skeleton.from_gltf(bind), base)
    p = groom.attributes["POSITION"] - groom.origin
    hat = (p + groom.morphs["hatTuck"]) / groom.scale
    assert hat[:, 1].min() > 0.04
    delta = groom.morphs["goggleTuck"] / groom.scale
    x, y, z = (p / groom.scale + delta - GOGGLE_OFFSET).T
    for side in (-1, 1):
        at_band = (np.abs(y - (BAND_Y + BAND_SLOPE * z)) < 0.013) & (z > -0.015) & (side * x > 0.039)
        assert np.count_nonzero(at_band) > 100
        assert np.hypot(x[at_band], z[at_band]).max() < 0.111
        assert np.linalg.norm(delta[at_band], axis=1).max() > 0.02


@pytest.mark.parametrize("tier", TIERS)
def test_long_hair_clears_the_complete_ceramic_collar(synced, tier, monkeypatch):
    """Catch tips that cut through the rear bevel and emerge below the plate."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/wardrobe"))
    from hair_clearance import collar_plates
    from motion import motion_poses
    from patterns import Form

    wearables = LIBRARY / "wearables"
    for base in BASES:
        b = Form(base.removeprefix("protagonist-"), tier)
        points, weights, faces = collar_plates(b, wearables)
        poses = dict(motion_poses(b))
        for style, tuck, frame in (
            ("hair_feathered_layers", "goggleTuck", "idle:f0"),
            ("hair_feathered_layers", "goggleTuck", "idle_happy:f52"),
            ("hair_coily_locs", "hatTuck", "idle_happy:f32"),
        ):
            hair = read_glb(wearables / "protagonist-hair" / f"{style}_{tier}.glb")
            groom = bind_hair(hair, b.sk, base)
            pose = poses[frame]
            local = np.linalg.inv(pose[b.j["head"]]) @ pose
            plates = skin_vertices(points, weights, local)
            strands = groom.attributes["POSITION"] + groom.morphs[tuck]
            assert check_bvh_intersections(plates, faces, strands, groom.faces) == 0, (base, frame, style)


@pytest.mark.parametrize("tier", TIERS)
def test_long_hair_clears_fitted_shoulder_and_back_plates(synced, tier, monkeypatch):
    """Cover the shoulder fasteners and the upper edge of the dorsal scales."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/wardrobe"))
    from hair_clearance import fitted_plates
    from motion import motion_poses
    from patterns import Form

    wearables = LIBRARY / "wearables"
    for base in BASES:
        b = Form(base.removeprefix("protagonist-"), tier)
        fits, weights, faces = fitted_plates(b, wearables)
        assert set(fits) == {"default", "Slim", "Broad"}
        poses = dict(motion_poses(b))
        for style, tuck, frame in (
            ("hair_feathered_layers", None, "idle:f0"),
            ("hair_feathered_layers", "goggleTuck", "walk:f13"),
            ("hair_coily_locs", "hatTuck", "run:f15"),
            ("hair_coily_locs", None, "idle_happy:f77"),
        ):
            hair = read_glb(wearables / "protagonist-hair" / f"{style}_{tier}.glb")
            groom = bind_hair(hair, b.sk, base)
            pose = poses[frame]
            local = np.linalg.inv(pose[b.j["head"]]) @ pose
            strands = groom.attributes["POSITION"] + (groom.morphs[tuck] if tuck else 0)
            for build, points in fits.items():
                plates = skin_vertices(points, weights, local)
                assert check_bvh_intersections(plates, faces, strands, groom.faces) == 0, (
                    base,
                    build,
                    frame,
                    style,
                )


def test_standalone_belt_quad_topology_and_tint(synced, tmp_path):
    src = ROOT / "assets-sources/wearables/explorer_field_belt.blend"
    if not shutil.which("blender") or not src.exists():
        pytest.skip("Editable source and local Blender required. Mandatory in the offline sweep.")
    target = tmp_path / "field_belt.json"
    run_blender_script(
        ROOT / "scripts/wardrobe/build_field_belt.py", ["--check", target], threads=3, offline=True
    )
    fits = json.loads(target.read_text())
    assert set(fits) == {"masculine", "feminine"}
    assert fits["masculine"]["waistLengthMm"] > fits["feminine"]["waistLengthMm"]
    for fit in fits.values():
        assert fit["canisters"] == 2 and fit["eyelets"] == 6 and fit["pouches"] == 1
        assert sum(fit["tintQuads"].values()) == fit["quads"]
        assert set(fit["tintQuads"]) == set("RGBA")
        assert all(
            fit[key] == 0
            for key in (
                "nonQuads",
                "nonManifoldEdges",
                "invalidTintUVs",
                "collapsedFaces",
                "bodyIntersections",
                "internalFolds",
            )
        )


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("item", ["explorer-field-pants", "explorer-boots"])
def test_field_pbr_tint_and_source_identity(synced, item, tier, monkeypatch):
    """Inspect delivered layers, including the fourth weight at zero RGB."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/wardrobe"))
    from tripo_cut import RECTS

    meta = synced[item]["metadata"]
    expected = (
        ("242731", "463c38", "c59b51", "969997")
        if item == "explorer-boots"
        else ("383b41", "845337", "d7b470", "879096")
    )
    assert [meta["defaultTints"][k] for k in CHANNELS.values()] == ["#" + h for h in expected]
    source = meta["construction"]["surface"]
    approved = ROOT / "assets-sources/wearables/tripo" / source["source"]
    assert source["source"] == item.replace("-", "_") + "_pbr_source.glb"
    if approved.exists():
        assert hashlib.sha256(approved.read_bytes()).hexdigest() == source["sha256"]
    left, right = [meta["fitFiles"][base][tier] for base in BASES]
    documents = [read_glb(LIBRARY / fit["glb"]) for fit in (left, right)]
    assert left["tintMask"] == right["tintMask"]
    assert all(len(g.data["meshes"]) == len(g.data["materials"]) == 1 for g in documents)
    assert all(len(g.data["meshes"][0]["primitives"]) == 1 for g in documents)
    size = 1024 if tier == "desktop" else 512
    mask = _ktx_rgba8((LIBRARY / left["tintMask"]).read_bytes())
    assert mask.shape == (size, size, 4)
    assert ((mask > 210).sum(axis=(0, 1)) >= 16).all()
    assert (mask.max(axis=(0, 1)) == 255).all()
    for i in range(3):
        layer = image_bytes(documents[0], i)
        assert layer == image_bytes(documents[1], i)
        assert int.from_bytes(layer[20:24], "little") == int.from_bytes(layer[24:28], "little") == size
    normal, orm = [_ktx_rgba8(image_bytes(documents[0], i))[:, :, :3] for i in (1, 2)]
    assert normal[:, :, 2].min() > 127 and np.all(normal[:, :, :2].std((0, 1)) > 8)
    ao, rough, metal = orm.transpose(2, 0, 1).astype(float)
    assert np.percentile(ao, 5) + 20 < np.percentile(ao, 95)
    steel, fabric = mask[:, :, 3] > 215, mask[:, :, 0] > 215
    assert np.median(rough[steel]) < np.median(rough[fabric])
    assert np.median(metal[steel]) > 120 and np.median(metal[fabric]) < 20

    def coverage(tile):
        x, y, r, b = np.rint(np.array(RECTS[tile]) * size / 1024).astype(int)
        return (mask[y:b, x:r] > 180).mean((0, 1))

    if item == "explorer-field-pants":
        belt = meta["construction"]["harness"]
        for name, key in (
            (belt["source"], "sha256"),
            ("explorer-field-pants/belt_mounts.json", "mountsSHA256"),
        ):
            source_file = ROOT / "assets-sources/wearables" / name
            if source_file.exists():
                assert hashlib.sha256(source_file.read_bytes()).hexdigest() == belt[key]
        assert coverage("leg")[0] > 0.99
        for tile in ("band", "sling", "case", "stabilizer"):
            assert coverage(tile)[1] > 0.80
        assert coverage("dial")[[0, 2, 3]].min() > 0.08
        assert coverage("vial")[[2, 3]].min() > 0.12
        assert coverage("lid")[3] > 0.60
    else:
        assert coverage("sole")[0] > 0.99
        assert coverage("upper")[1] > 0.12
        # Test the location of both steel frames on each boot. Sampling
        # triangle centres alone misses the narrow frame on the mobile LOD.
        bary = np.array([[a, b, 10 - a - b] for a in range(1, 9) for b in range(1, 10 - a)]) / 10
        for doc in documents:
            attrs, faces, _ = read_primitive(doc, meta["cageMesh"])
            uv = bary @ attrs["TEXCOORD_0"][faces]
            i, j = (uv.reshape(-1, 2) * size).astype(int).T
            points = (bary @ attrs["POSITION"][faces]).reshape(-1, 3)
            frames = points[mask[j, i, 3] > 180]
            assert np.min(np.abs(frames[:, 0])) > 0.17
            for sign in (1, -1):
                h = frames[sign * frames[:, 0] > 0, 1]
                assert np.any((0.18 < h) & (h < 0.265))
                assert np.any((0.28 < h) & (h < 0.36))


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("tier", TIERS)
def test_paired_boot_winding_and_planted_contact(synced, base, tier, monkeypatch):
    """Test each side with recorded pelvis travel and actual stance flags."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/wardrobe"))
    monkeypatch.syspath_prepend(str(ROOT / "python/avatar_motion_rig"))
    from avatar_motion_rig.anim_rig_qa import compute_sole_clearances
    from avatar_motion_rig.clip_npz import load_clip_npz, resample_clip
    from sweep import topology

    m = synced["explorer-boots"]["metadata"]
    doc = read_glb(LIBRARY / m["fitFiles"][base][tier]["glb"])
    a, faces, _ = read_primitive(doc, m["cageMesh"])
    v = a["POSITION"].astype(float)
    n = a["NORMAL"]
    topology(v, faces)
    x, y, z = v[faces].transpose(1, 0, 2)
    oriented = np.cross(y - x, z - x)
    assert (np.einsum("ij,ikj->ik", oriented, n[faces]) > 0).all()
    mirror = [-1, 1, 1]
    keys = {tuple(row): i for i, row in enumerate(np.c_[v, a["TEXCOORD_0"]])}
    other = [keys[tuple(row)] for row in np.c_[v * mirror, a["TEXCOORD_0"]]]
    assert np.min((n[other] * n * mirror).sum(1)) > 0.99
    sk = Skeleton.from_gltf(doc)
    w = unpack_weights(a["JOINTS_0"], a["WEIGHTS_0"], len(sk.names))
    for side, direction in (("left", 1), ("right", -1)):
        pick = v[:, 0] * direction > 0
        assert 0 <= v[pick, 1].min() <= 0.001
        bones = {sk.names[i] for i in np.flatnonzero(w[pick].max(0) > 0)}
        assert {side + part for part in ("LowerLeg", "Foot", "Toes")} <= bones
        assert all(name.startswith(side) for name in bones)
    hip = sk.rest[sk.names.index("hips"), 1, 3]
    sole = v[:, 1] < 0.10
    for clip in ("idle", "walk", "run", "jump"):
        path = LIBRARY / "bases" / base / "clips" / (clip + ".npz")
        poses = load_npz_clip_transforms(path, sk, max_frames=10000)
        with np.load(path) as capture:
            travel = capture["hips_pos"][:, 1].astype(float) - hip
            contacts = capture["foot_contacts"]
        assert contacts.any() and len(poses) == len(contacts)
        for i, j in zip(*np.nonzero(contacts), strict=True):
            side = sole & (v[:, 0] * (1 if j == 0 else -1) > 0)
            height = skin_vertices(v[side], w[side], poses[i][1])[:, 1].min() + travel[i]
            assert 0 <= height < 0.002, (base, tier, clip, i, j, height)
        if clip in ("walk", "run"):
            # Toe-off and heel strike can bottom out between planted keys.
            dense = resample_clip(load_clip_npz(path), 8)
            gaps = compute_sole_clearances(dense, sk, v, w)
            planted = gaps[dense.foot_contacts]
            assert gaps.min() >= 0, (base, tier, clip, gaps.min())
            assert planted.max() < 0.002, (base, tier, clip, planted.max())


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("tier", TIERS)
def test_field_harness_bind_and_cuff_clearance(synced, base, tier, monkeypatch):
    """Recheck decoded hardware and the tightest part of the forward stride."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/wardrobe"))
    from sweep import topology
    from tripo_cut import RECTS

    def garment(item):
        m = synced["explorer-" + item]["metadata"]
        fit = m["fitFiles"][base][tier]
        doc = read_glb(LIBRARY / fit["glb"])
        attrs, f, _ = read_primitive(doc, m["cageMesh"])
        w = unpack_weights(attrs["JOINTS_0"], attrs["WEIGHTS_0"], 64)
        return attrs["POSITION"].astype(float), w, f, attrs["TEXCOORD_0"][f].mean(1) * 1024, fit

    p, pw, pf, uv, fit = garment("field-pants")
    boots, bw, bf, _, _ = garment("boots")
    topology(p, pf)
    folder = LIBRARY / "bases" / base
    sk = Skeleton.from_gltf(read_glb(folder / f"{base.replace('-', '_')}_{tier}.glb"))
    hips, thigh = [sk.names.index(b) for b in ("hips", "leftUpperLeg")]

    def chart(name):
        x, y, x1, y1 = RECTS[name]
        return np.all((uv > [x, y]) & (uv < [x1, y1]), axis=1)

    garment_faces = chart("leg") | chart("seat")
    assert (~garment_faces).sum() == fit["harnessTriangles"]
    low, high = (1200, 1800) if tier == "desktop" else (500, 700)
    assert low <= fit["harnessTriangles"] <= high
    strap = chart("sling") | chart("stabilizer") | chart("strap-edge")
    rigid = np.unique(pf[~(garment_faces | strap)])
    assert np.all(pw[rigid, hips] == 1)
    weights = pw[np.unique(pf[strap])]
    np.testing.assert_allclose(weights[:, [hips, thigh]].sum(1), 1.0, atol=1e-6)
    assert weights[:, thigh].max() > 0.3
    # Sweep the whole run. The peaks of lift, strap return and ankle
    # flexion occur at different phases and the native sample rate varies.
    probes = load_npz_clip_transforms(folder / "clips/run.npz", sk, max_frames=10000)
    for clip, frame in (("walk", 13), ("jump", 6), ("land", 6)):
        probes.append(
            load_npz_clip_transforms(folder / "clips" / (clip + ".npz"), sk, max_frames=10000)[frame]
        )
    for label, pose in probes:
        trousers = skin_vertices(p, pw, pose)
        feet = skin_vertices(boots, bw, pose)
        assert check_bvh_intersections(trousers, pf, feet, bf) == 0, (base, tier, label)
        assert check_bvh_intersections(trousers, pf[garment_faces], trousers, pf[~garment_faces]) == 0
        for rest, live, weights, faces in ((boots, feet, bw, bf), (p, trousers, pw, pf)):
            a, b, c = rest[faces].transpose(1, 0, 2)
            x, y, z = live[faces].transpose(1, 0, 2)
            joints = np.flatnonzero(weights.max(0) > 0)
            blend = weights[:, joints][faces].mean(1)
            matrix = (blend @ pose[joints, :3, :3].reshape(-1, 9)).reshape(-1, 3, 3)
            expected = np.einsum("nij,nj->ni", matrix, np.cross(b - a, c - a))
            assert np.all((expected * np.cross(y - x, z - x)).sum(1) > 0), (base, tier, label)


@pytest.fixture(scope="module", params=[(base, tier) for base in BASES for tier in TIERS], ids="-".join)
def field_fit(synced, request):
    """Decode exactly the streams used by the runtime, including split UV seams."""
    base, tier = request.param
    folder = LIBRARY / "bases" / base
    stem = base.replace("-", "_")
    rig = read_glb(folder / f"{stem}_{tier}.glb")
    sk = Skeleton.from_gltf(rig)

    def surface(doc, name):
        attrs, faces, _ = read_primitive(doc, name)
        w = unpack_weights(attrs["JOINTS_0"], attrs["WEIGHTS_0"], len(sk.names))
        return attrs["POSITION"].astype(float), faces, w

    garments = {}
    for item in ("field-pants", "boots"):
        m = synced["explorer-" + item]["metadata"]
        fit = m["fitFiles"][base][tier]
        garments[item] = (*surface(read_glb(LIBRARY / fit["glb"]), m["cageMesh"]), fit)
    return base, tier, sk, surface(rig, "Body"), garments


@pytest.fixture(scope="module")
def field_builds(field_fit):
    """Project the complete Body first, then use each garment's own cut for visibility."""
    base, tier, sk, (bind, faces, weights), garments = field_fit
    folder = LIBRARY / "bases" / base
    basis = read_trait_basis(folder / f"{base.replace('-', '_')}_traits_{tier}.bin")
    counts = {"protagonist-masculine": (9525, 5217), "protagonist-feminine": (9488, 5183)}
    builds = {
        build: {"Body": (basis.apply("Body", bind, {"build": build}), faces, weights)} for build in (-1, 0, 1)
    }
    visible = {}
    for item, (v, f, w, fit) in garments.items():
        cut = json.loads((LIBRARY / fit["deleteGroup"]).read_text())
        assert cut["source_vertices"] == len(bind) == counts[base][TIERS.index(tier)]
        assert cut["source_triangles"] == len(faces)
        visible[item] = np.delete(faces, cut["triangle_indices"], axis=0)
        projector = CageProjector(read_cage_bin(LIBRARY / fit["cage"]), bind, faces, v)
        # UV splits must follow the same bones and cage or the seam opens under load.
        _, first, inverse = np.unique(v, axis=0, return_index=True, return_inverse=True)
        seam = first[inverse]
        np.testing.assert_array_equal(w, w[seam])
        for surfaces in builds.values():
            projected = projector.project(surfaces["Body"][0])
            np.testing.assert_allclose(projected, projected[seam], atol=1e-6, rtol=0)
            surfaces[item] = (projected, f, w)
        np.testing.assert_allclose(builds[0][item][0], v, atol=1e-6)
    return base, tier, sk, builds, visible


def _field_stride(sk, side, hip, knee):
    from avatar_rig_kit._weights import _rotation

    rotations = np.tile(np.eye(3), (len(sk.names), 1, 1))
    for leg in ("left", "right"):
        rotations[sk.names.index(leg + "UpperLeg")] = _rotation("X", -hip if leg == side else 15)
        rotations[sk.names.index(leg + "LowerLeg")] = _rotation("X", knee if leg == side else 15)
    return sk.transforms(rotations)


def _front_hip_mean(pants, faces, hips, sign):
    """Integrate the linear hip field over the actual cloth in the 50 mm band."""
    # A coarse panel can have just one row in the band. Clip the crossing
    # triangles as well, carrying the skin weight along each cut edge.
    x, y, z = pants[faces].transpose(2, 0, 1)
    use = (sign * x > 0).all(1) & (y.min(1) < 0.70) & (y.max(1) > 0.65) & (z.max(1) > 0.01)
    weighted = area = 0.0
    for points in np.column_stack((pants, hips))[faces[use]]:
        polygon = list(points)
        for axis, bound, direction in ((1, 0.65, 1), (1, 0.70, -1), (2, 0.01, 1)):
            clipped = []
            for i, end in enumerate(polygon):
                start = polygon[i - 1]
                a = direction * (start[axis] - bound)
                b = direction * (end[axis] - bound)
                if (a >= 0) != (b >= 0):
                    clipped.append(start + (end - start) * (a / (a - b)))
                if b >= 0:
                    clipped.append(end)
            polygon = clipped
        for i in range(2, len(polygon)):
            p, q, r = polygon[0], polygon[i - 1], polygon[i]
            size = np.linalg.norm(np.cross((q - p)[:3], (r - p)[:3])) / 2
            area += size
            weighted += size * (p[3] + q[3] + r[3]) / 3
    assert area > 0
    return weighted / area


def _field_edges(faces):
    return np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])


def test_field_leg_weights(field_fit):
    base, tier, sk, _, garments = field_fit
    pants, faces, pw, _ = garments["field-pants"]
    x, y, z = pants.T
    hips = pw[:, sk.names.index("hips")]
    assert not hips[y < 0.63].any()
    assert hips[y <= 0.67].max() <= 0.03
    edges = _field_edges(faces)
    for height, limit in ((0.63, 0.0), (0.67, 0.03)):
        i, j = edges[(y[edges].min(1) <= height) & (y[edges].max(1) > height)].T
        t = (height - y[i]) / (y[j] - y[i])
        assert (hips[i] + t * (hips[j] - hips[i])).max() <= limit, (base, tier, height)
    for side, sign in (("left", 1), ("right", -1)):
        tag = (base, tier, side)
        upper, lower = (sk.names.index(side + joint) for joint in ("UpperLeg", "LowerLeg"))
        leg = sign * x > 0
        front = leg & (z > 0.01) & (y >= 0.65) & (y < 0.70)
        assert front.any() and hips[front].mean() <= 0.05, tag
        assert _front_hip_mean(pants, faces, hips, sign) <= 0.05, tag
        knee = sk.rest[lower, 1, 3]
        rear = leg & (z < -0.01)
        assert pw[rear & (y > knee + 0.1001), lower].max() == 0, tag
        assert pw[rear & (y < knee - 0.1001), upper].max() == 0, tag


def test_field_boot_shaft_weights(field_fit):
    base, tier, sk, _, garments = field_fit
    boots, _, bw, _ = garments["boots"]
    x, y, z = boots.T
    for side, sign in (("left", 1), ("right", -1)):
        tag = (base, tier, side)
        upper, lower = (sk.names.index(side + joint) for joint in ("UpperLeg", "LowerLeg"))
        shaft = (sign * x > 0) & (y >= 0.30) & (y < 0.45)
        rear = shaft & (z < -0.01)
        assert rear.any() and bw[rear, upper].mean() <= 0.03, tag
        assert bw[shaft, lower].min() >= 0.97, tag
        assert bw[(sign * x > 0) & (y <= 0.45), upper].max() <= 0.03, tag


def _thigh_profile(surface, pose, upper, sign):
    """Intersect posed edges at fixed material heights to avoid LOD and seam bias."""
    rest, faces, w = surface
    live = skin_vertices(rest, w, pose)
    # Measure depth normal to the rotated femur. World Z foreshortens even a rigid leg.
    femur = pose[upper]
    local = (live - femur[:3, 3]) @ femur[:3, :3]
    edges = _field_edges(faces)
    edges = edges[(sign * rest[edges, 0] > 0).all(axis=1)]
    low, high = rest[edges, 1].min(1), rest[edges, 1].max(1)
    # Isolate the thigh before cutting the live surface so a bent limb
    # elsewhere in the same plane cannot inflate the measured thickness.
    thigh = edges[(low < 0.77) & (high > 0.57)]
    live_low, live_high = local[thigh, 1].min(1), local[thigh, 1].max(1)
    stations = np.arange(540, 721, 5)
    front, lags, thickness = [], [], []
    for mm in np.union1d(stations, np.arange(650, 701)):
        height = mm / 1000
        i, j = edges[(low <= height) & (height < high)].T
        t = ((height - rest[i, 1]) / (rest[j, 1] - rest[i, 1]))[:, None]
        section = local[i] + t * (local[j] - local[i])
        outer = section[section[:, 2].argmax()]
        if mm % 5 == 0:
            front.append(femur[:3, :3] @ outer + femur[:3, 3])
        if 650 <= mm <= 700:
            bind = rest[i] + t * (rest[j] - rest[i])
            # A neighbouring face can replace the original silhouette in motion.
            # Check both the visible outline and the original material point.
            tip = bind[:, 2].argmax()
            for point in (outer, section[tip]):
                lags.append(np.linalg.norm(point[1:] - bind[tip, 1:]))
            # Track the same fabric and also slice the deformed mesh
            # perpendicular to the femur. Fabric can slide along the leg.
            a, b = local[thigh[(live_low <= height) & (height < live_high)]].transpose(1, 0, 2)
            u = (height - a[:, 1]) / (b[:, 1] - a[:, 1])
            depth = a[:, 2] + u * (b[:, 2] - a[:, 2])
            lags.append(abs(depth.max() - bind[tip, 2]))
            thickness.append(min(np.ptp(section[:, 2]), np.ptp(depth)) / np.ptp(bind[:, 2]))
    # Check both the least-squares slope of all 37 slices and the end-to-end chord.
    slope = (stations - stations.mean()) @ np.array(front)
    chord = front[-1] - front[0]
    _, dy, dz = np.stack((slope, chord)).T
    return np.degrees(np.arctan2(-dz, dy)), max(lags), min(thickness)


@pytest.mark.parametrize("hip,knee", [(30, 15), (45, 60)])
def test_field_thigh_silhouette(field_builds, hip, knee):
    base, tier, sk, builds, _ = field_builds
    for side, sign in (("left", 1), ("right", -1)):
        pose = _field_stride(sk, side, hip, knee)
        upper = sk.names.index(side + "UpperLeg")
        for build, surfaces in builds.items():
            reference, _, _ = _thigh_profile(surfaces["Body"], pose, upper, sign)
            angle, lag, thickness = _thigh_profile(surfaces["field-pants"], pose, upper, sign)
            tag = (base, tier, build, side, hip, knee, reference, angle, lag, thickness)
            assert np.max(abs(angle - reference)) <= 6, tag
            assert lag < 0.018, tag
            assert thickness >= 0.88, tag


def test_field_visible_body_clearance(field_builds):
    base, tier, sk, builds, visible = field_builds
    folder = LIBRARY / "bases" / base
    poses = {"rest": np.tile(np.eye(4), (len(sk.names), 1, 1))}
    for side in ("left", "right"):
        for hip, knee in ((30, 15), (45, 60), (55, 95)):
            poses[side, hip, knee] = _field_stride(sk, side, hip, knee)
    for clip in ("walk", "run", "jump"):
        poses.update(load_npz_clip_transforms(folder / "clips" / (clip + ".npz"), sk, max_frames=10000))
    for build, surfaces in builds.items():
        body, _, weights = surfaces["Body"]
        for label, pose in poses.items():
            q = skin_vertices(body, weights, pose)
            live = {}
            for item, skin in visible.items():
                v, f, w = surfaces[item]
                p = skin_vertices(v, w, pose)
                assert check_bvh_intersections(p, f, q, skin) == 0, (item, base, tier, build, label)
                live[item] = (p, f)
            hits = check_bvh_intersections(*live["field-pants"], *live["boots"])
            assert hits == 0, (base, tier, build, label, hits)
