"""Local-only, reproducible GNM v4 portrait baker for the realistic tutor bust.

Run from the repository root with the isolated Python, never the shared env.

    uv venv --python 3.12 .local/gnm-venv
    uv pip install --python .local/gnm-venv/bin/python \
      'google-gnm[predict] @ git+https://github.com/google/GNM.git@69a73d4e70c0daacdb2af9e71cc8e52260868781' \
      pillow scipy trimesh rtree opencv-python jsonschema huggingface_hub
    .local/gnm-venv/bin/python python/avatar_portrait_gnm/avatar_portrait_gnm/gnm_head_bust_baker.py all

Cache the public files from CHECKPOINTS at models/v4_0 under that prefix
first. Use the same relative file names on google/gnm-v4, google/glr-v4 and
google/gmr-v4. Blender, toktx, ktx and Node 26 must be on PATH. Install the
workspace Node dependencies before running. The independent validator uses
the gltf-validator npm archive extracted to .local/gnm-venv/validator/package.
Photo comparisons stay in the local reference folder. Only synthetic plates
go into assets-sources. The runtime receives the GLB and validated manifest.
No network clients, remote model loaders or image services are used by this file.

Geometry uses meters in the GNM bind frame (+X subject left, +Y up, +Z forward).
Image coordinates and glTF UVs are top-left. Convert the original UVs once.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

# The CLI also runs as a file in Blender's isolated Python.
if not __package__:
    _repo = Path(__file__).resolve().parents[3]
    for _pkg in ("avatar_portrait_gnm", "avatar_rig_kit", "avatar_motion_rig"):
        _pkg_dir = str(_repo / "python" / _pkg)
        if _pkg_dir not in sys.path:
            sys.path.insert(0, _pkg_dir)

from avatar_rig_kit._face3d import ARKIT_NAMES as CHANNELS
from avatar_rig_kit._portrait import (
    Camera,
    OrthographicCamera,
    anchors,
    boundaries,
    pixels,
    polar,
    require,
    unit,
)
from avatar_rig_kit._tooling import run_blender_script
from avatar_rig_kit.hair_card_gen import atlas_baker, curves_groom

from avatar_portrait_gnm import portrait_face, portrait_skin
from avatar_portrait_gnm._gnm_export import (
    build_raw,
    encode,
    load_glb,
    manifest_for,
    portrait_appearance,
    unpacked_parts,
)
from avatar_portrait_gnm._gnm_fit import fit, outlines, predict_landmarks, project_identity, regress
from avatar_portrait_gnm._gnm_hair import (
    Sweep,
    fitted_guides,
    hair_palette,
    hair_parts,
    hair_samples,
    micro_guides,
    skull_field,
)
from avatar_portrait_gnm._gnm_io import (
    CHECKPOINTS,
    ENV,
    EYE_ANCHOR,
    GLB,
    OUTPUT,
    PACKED,
    QA_PLATES,
    RAW_GLB,
    ROOT,
    ROUNDTRIP,
    SUBJECT_CONFIG,
    WORK,
    Frame,
    Head,
    cache,
    cameras,
    check_reference,
    check_style,
    crops,
    dump,
    read_part,
    read_parts,
    record,
    reference_path,
    save,
    sha,
    style_path,
    write_parts,
    write_texture,
)
from avatar_portrait_gnm._gnm_plates import (
    expression_sheet,
    expressions,
    likeness,
    portrait_sheet,
    portraits,
    viseme_sheet,
    visemes,
)
from avatar_portrait_gnm._gnm_qa import (
    ORAL,
    anatomy,
    contact_scan,
    eye_sightlines,
    face_checks,
    gaze_clearance,
    khronos_check,
    lid_combinations,
    lining_check,
    mouth_probe,
    mouth_sightlines,
    oral_clearance,
    release_report,
    roundtrip_check,
    study_check,
)
from avatar_portrait_gnm._gnm_rig import motion
from avatar_portrait_gnm.portrait_face import (
    deform,
    feature_loops,
    gaze_rotation,
    lip_faces,
    surface_clearance,
    triangle_distance_squared,
)
from avatar_portrait_gnm.subject_config import load_subject_config

__all__ = [
    "CHANNELS",
    "CHECKPOINTS",
    "EYE_ANCHOR",
    "GLB",
    "ORAL",
    "OUTPUT",
    "PACKED",
    "ROUNDTRIP",
    "SUBJECT_CONFIG",
    "WORK",
    "Camera",
    "Frame",
    "Head",
    "OrthographicCamera",
    "Sweep",
    "anchors",
    "baker_sources",
    "boundaries",
    "cache",
    "cameras",
    "check_reference",
    "check_style",
    "crops",
    "deform",
    "dump",
    "environment",
    "feature_loops",
    "gaze_rotation",
    "hair_samples",
    "lid_combinations",
    "lip_faces",
    "load_glb",
    "load_subject_config",
    "main",
    "manifest_for",
    "mouth_sightlines",
    "offline",
    "outlines",
    "pixels",
    "polar",
    "portrait_appearance",
    "proof",
    "record",
    "reference_path",
    "roundtrip_check",
    "sha",
    "style_path",
    "surface_clearance",
    "triangle_distance_squared",
    "unit",
    "unpacked_parts",
]


def offline(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname"}:
        raise PermissionError("Network access disabled during offline portrait bake")


def environment():
    """Keep private material and generated caches under one ignored prefix."""
    WORK.mkdir(parents=True, exist_ok=True)
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        os.environ.pop(key, None)
    os.environ.update(
        TMPDIR=str(WORK),
        HF_HOME=str(WORK / "hf"),
        HF_HUB_OFFLINE="1",
        GNM_CACHE_DIR=str(ENV / "models"),
        XDG_CACHE_HOME=str(WORK / "cache"),
        MPLCONFIGDIR=str(WORK / "cache/matplotlib"),
        PYTHONDONTWRITEBYTECODE="1",
        TF_NUM_INTRAOP_THREADS="4",
        TF_NUM_INTEROP_THREADS="1",
        VECLIB_MAXIMUM_THREADS="4",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
        JAX_PLATFORMS="cpu",
        TF_CPP_MIN_LOG_LEVEL="2",
    )
    sys.dont_write_bytecode = True
    sys.path[:0] = [
        str(ROOT / "python" / p) for p in ("avatar_portrait_gnm", "avatar_rig_kit", "avatar_motion_rig")
    ]
    sys.addaudithook(offline)


def blender(task):
    run_blender_script(Path(__file__).resolve(), [task], cwd=WORK, threads=4, offline=True)


def geometry():
    parts, bindings = portrait_face.build_head(Head(), cache("neutral"), Frame(), cameras())
    write_parts("head", parts)
    for name, arrays in bindings.items():
        save("bind_" + name, **arrays)


def skin_projection():
    h = Head()
    p = portrait_face.neutral_surface(h, cache("neutral")["xyz"], Frame())
    fields, stats = portrait_skin.project_skin(h, p, read_part("Head"), cameras(), crops())
    save("skin_fields", **fields)
    dump(WORK / "projection.json", stats)


def skin_maps():
    maps = portrait_skin.skin_maps(
        Head(), read_part("Head"), cache("skin_fields"), neck=read_part("Neck"), frame=Frame()
    )
    for name, master in maps.items():
        write_texture("master_" + name, master)
        height = 512 if name == "skin_orm_sss" else 1536
        write_texture(name, portrait_skin.runtime_skin(master, height))
    # Extras-only maps share the same self-contained GLB as the skin.
    write_texture("skin_micro_pores", portrait_skin.micro_pore_tile())
    write_texture("skin_wrinkles", portrait_skin.wrinkle_tile())


def secondary_maps():
    h, front, glr = Head(), crops()[0], cache("glr")
    for side in "LR":
        eye = read_part("Eye_Interior_" + side)
        write_texture("eye_" + side, portrait_face.eye_map(h, front, side, eye, glr))
    for name, image in portrait_face.mouth_maps().items():
        write_texture(name, image)
    for name, image in portrait_face.fiber_masks():
        write_texture(name, image)


def shoulders():
    parts = portrait_face.build_bust(read_part("Head"), Frame())
    write_parts("body", parts)
    for name, image in portrait_face.crepe_maps().items():
        write_texture(name, image, 128 if name == "studio_crepe" else None)


def strand_atlas():
    palette = record("palette")
    require(palette["referenceSha256"] == check_reference(), "Stale hair samples")
    atlas_baker.bake_strand_atlas(WORK, palette["ashBlondeRgb"])


def hair_maps():
    for suffix, master, runtime in atlas_baker.strand_maps(WORK):
        write_texture("master_hair_blonde_" + suffix, master)
        write_texture("hair_blonde_" + suffix, runtime)


def groom():
    """Evaluate Blender's native curves once for the cards and live strand guides."""
    from collections import Counter

    import bpy

    sweep, frame = Sweep(), Frame()
    obj = curves_groom.create_hair_curves(
        "Portrait", fitted_guides(sweep), node_groups=("Set Hair Curve Profile",)
    )
    guides = curves_groom.read_hair_curves(obj)
    # Both runtime tiers share the lower-density card mesh. The independent
    # strand records supply close-up detail without another skinned vertex.
    meshes = curves_groom.build_groom_cards(guides, sweep.scalp, columns=atlas_baker.ATLAS_LANES, mobile=True)
    parts = read_parts("head")
    head = next(p for p in parts if p.name == "Head")
    blockers = [head, *read_parts("body")]
    write_parts("hair", list(hair_parts(meshes, frame, blockers)))
    strands = micro_guides(guides, frame, parts)
    encoded = curves_groom.encode_micro_strands(strands, frame.world(head.xyz), head.faces)
    poses = [{}, *({name: 1.0} for name in CHANNELS), *lid_combinations().values()]
    poses += [
        {key + side: weight for side in ("Left", "Right")}
        for key in ("eyeBlink", "browDown", "mouthSmile", "cheekSquint")
        for weight in (0.5, 0.86, 1)
    ]
    encoded, audit = curves_groom.clear_micro_strands(
        encoded, head.faces, (frame.world(deform(head, pose)) for pose in poses)
    )
    asset = Path(bpy.utils.resource_path("LOCAL")) / curves_groom.HAIR_NODE_ASSETS
    audit["groom"] = {
        "blender": bpy.app.version_string,
        "nativeType": obj.type,
        "asset": asset.name,
        "assetSha256": sha(asset),
        "modifiers": [m.node_group.name for m in obj.modifiers],
        "guidesByRegion": dict(Counter(g.region for g in guides)),
    }
    dump(WORK / "fibers.json", audit)
    save(
        "micro_strands",
        attachments=np.frombuffer(encoded.attachments, np.uint8),
        points=np.frombuffer(encoded.points, np.uint8),
    )


PACK_MODULE = r"""
import {readFile, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {packGlb} from './packages/gltf-asset-pack/src/pack.ts';
import {getNodeIO} from './packages/gltf-asset-pack/src/io.ts';
import {verifyGlbBytes} from './packages/gltf-asset-pack/src/verify.ts';

const [work, input, output, roundtrip] = process.argv.slice(1);
if (!process.permission || process.permission.has('net') || process.permission.has('child')) {
  throw Error('The portrait packer requires offline Node permissions');
}
const options = {
  input, output, preset: 'game-etc1s-uastc', maxSize: 2048, tempDir: work,
  dropOrm: false, preserveVrmExtensions: true, pruneStaticAnim: false
};
const packed = await packGlb(options);

// glTF-Transform tracks references in material slots and accessors. It
// cannot remap a texture or a raw view referenced only by scene extras.
function parse(bytes) {
  const data = Buffer.from(bytes);
  const end = 20 + data.readUInt32LE(12);
  const json = JSON.parse(data.subarray(20, end).toString('utf8'));
  return {json, bin: data.subarray(end + 8, end + 8 + json.buffers[0].byteLength)};
}
const raw = parse(await readFile(input));
function restoreExtras(glb) {
  const {json, bin} = parse(glb);
  const src = raw.json.scenes[0].extras.foundryTutorBust;
  const target = json.scenes[0].extras.foundryTutorBust;
  const fragments = [bin];
  let size = bin.length;
  function align() {
    const pad = (-size) & 3;
    if (pad) fragments.push(Buffer.alloc(pad));
    size += pad;
  }
  function restoreView(view) {
    const {buffer, byteOffset = 0, byteLength} = raw.json.bufferViews[view];
    if (buffer !== 0 || byteOffset + byteLength > raw.bin.length) throw Error('Invalid raw view');
    align();
    const i = json.bufferViews.push({buffer: 0, byteOffset: size, byteLength}) - 1;
    fragments.push(raw.bin.subarray(byteOffset, byteOffset + byteLength));
    size += byteLength;
    return i;
  }
  for (const field of ['wrinkleTextureIndex', 'microPoreTextureIndex']) {
    const tex = raw.json.textures[src.skin[field]];
    const image = raw.json.images[tex.extensions.KHR_texture_basisu.source];
    let source = json.images.findIndex(i => i.name === image.name);
    if (source < 0) {
      source = json.images.push({...image, bufferView: restoreView(image.bufferView)}) - 1;
    }
    const samplerDef = raw.json.samplers[tex.sampler];
    let sampler = json.samplers.findIndex(s => Object.entries(samplerDef).every(
      ([k, v]) => (s[k] ?? (k.startsWith('wrap') ? 10497 : undefined)) === v));
    if (sampler < 0) sampler = json.samplers.push(samplerDef) - 1;
    let id = json.textures.findIndex(t => t.extensions?.KHR_texture_basisu?.source === source);
    if (id < 0) id = json.textures.length;
    json.textures[id] = {name: tex.name, sampler, extensions: {KHR_texture_basisu: {source}}};
    target.skin[field] = id;
  }
  target.microStrands = {...src.microStrands};
  for (const key of ['attachmentsBufferView', 'pointsBufferView']) {
    target.microStrands[key] = restoreView(src.microStrands[key]);
  }
  if (raw.json.extras?.portraitAppearance) {
    json.extras = {...(json.extras ?? {}), portraitAppearance: raw.json.extras.portraitAppearance};
  }
  if (raw.json.scenes[0]?.extras?.portraitAppearance) {
    json.scenes[0].extras = {
      ...(json.scenes[0].extras ?? {}),
      portraitAppearance: raw.json.scenes[0].extras.portraitAppearance,
    };
  }
  // glTF permits omitted identity rotations. The rig audit needs them explicit.
  for (const skin of json.skins) for (const id of skin.joints) {
    json.nodes[id].rotation ??= [0, 0, 0, 1];
  }
  align();
  json.buffers[0].byteLength = size;
  const payload = Buffer.from(JSON.stringify(json), 'utf8');
  const chunk = Buffer.alloc((payload.length + 3) & ~3, 32);
  payload.copy(chunk);
  const header = Buffer.alloc(20);
  header.write('glTF');
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(28 + chunk.length + size, 8);
  header.writeUInt32LE(chunk.length, 12);
  header.write('JSON', 16);
  const binary = Buffer.alloc(8);
  binary.writeUInt32LE(size);
  binary.write('BIN', 4);
  return Buffer.concat([header, chunk, binary, ...fragments]);
}
const bytes = restoreExtras(await readFile(output));
await writeFile(output, bytes);
const checked = await verifyGlbBytes(bytes, {
  requireMeshopt: true, expectedTextureFormat: 'ktx2', expectedPreset: options.preset,
  expectedMaxTextureSize: 2048, maxSplitHeadVertices: 7000, maxSplitHeadMorphVramMiB: 5.8
});
if (!checked.ok) throw Error(checked.errors.join('\n'));
await writeFile(join(work, 'packing.json'), JSON.stringify({...packed, bytes: undefined,
    outputBytes: bytes.length, bytesSaved: packed.inputBytes - bytes.length, verification: checked}, null, 2));
const io = await getNodeIO();
const scene = await io.readBinary(bytes);
for (const ext of scene.getRoot().listExtensionsUsed()) {
  if (ext.extensionName === 'EXT_meshopt_compression') ext.dispose();
}
await writeFile(roundtrip, restoreExtras(await io.writeBinary(scene)));
"""


def pack():
    # sharp is a local native dependency. The packer has no network or
    # child-process permissions and cannot read the original photograph.
    options = [
        "--permission",
        "--allow-addons",
        f"--allow-fs-read={WORK}/studio.*",
        f"--allow-fs-write={WORK}/*",
        *(
            f"--allow-fs-read={ROOT / rel}"
            for rel in ("packages/gltf-asset-pack/*", "node_modules/*", "package.json")
        ),
    ]
    subprocess.run(
        [
            "node",
            *options,
            "--input-type=module",
            "-e",
            PACK_MODULE,
            str(WORK),
            str(RAW_GLB),
            str(PACKED),
            str(ROUNDTRIP),
        ],
        check=True,
        cwd=ROOT,
    )
    print("Packed glTF bytes", PACKED.stat().st_size, sha(PACKED))


def publish():
    """Install the public pair and local QA report. GNM_SKIP_CATALOG=1 leaves pinning to the coordinator."""
    from datetime import UTC, datetime

    from avatar_rig_kit.asset_library import load_catalog

    digest = sha(PACKED)
    for task in PROOFS:
        require(
            record("proof_" + task.__name__) == proof(task, digest),
            f"Stale {task.__name__} results. Regenerate diagnostics for this GLB.",
        )
    doc, _ = load_glb(PACKED)
    manifest = manifest_for(doc, record("packing")["verification"], record("roundtrip")["memory"], digest)
    report = release_report(doc, digest, manifest)
    dump(WORK / "release.json", manifest)
    dump(WORK / "report.json", report)
    library = OUTPUT.parents[1]
    catalog_path = library / "catalog.json"
    original = sha(catalog_path)
    catalog = load_catalog(library)
    files = catalog["assets"][OUTPUT.name]["files"]
    public_payloads = {
        GLB: PACKED,
        OUTPUT / "manifest.json": WORK / "release.json",
    }
    private = OUTPUT / "reference"
    private.mkdir(parents=True, exist_ok=True)
    payloads = {**public_payloads, private / "qa_report.json": WORK / "report.json"}
    catalog_paths = {library / f["path"] for f in files}
    require(
        public_payloads.keys() == catalog_paths,
        "Tutor catalog and release paths differ",
    )
    require(not any(p.suffix in (".ktx2", ".npz") for p in OUTPUT.iterdir()), "Loose tutor buffers")
    if os.environ.get("GNM_SKIP_CATALOG") != "1":
        for entry in files:
            src = payloads[library / entry["path"]]
            entry.update(sha256=sha(src), sizeBytes=src.stat().st_size)
        if catalog != load_catalog(library):
            catalog["updatedAt"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        dump(WORK / "catalog.json", catalog)
        require(load_catalog(WORK) == catalog, "Staged catalog validation failed")
        payloads[catalog_path] = WORK / "catalog.json"
    # Prepare every destination before replacing the live files. Replace
    # the catalog last and roll back our own writes if a local copy fails.
    staged, backups = {}, {}
    for dest, src in payloads.items():
        stage = WORK / ("ready_" + dest.name)
        stage.write_bytes(src.read_bytes())
        require(sha(stage) == sha(src), "Staged copy mismatch")
        staged[dest] = stage
        if dest.exists():
            backups[dest] = dest.read_bytes()
    replaced = []
    try:
        for dest, stage in staged.items():
            if dest == catalog_path:
                require(sha(dest) == original, "Catalog changed while staging")
            stage.replace(dest)
            replaced.append(dest)
            require(sha(dest) == sha(payloads[dest]), "Published file mismatch")
        if catalog_path in payloads:
            require(load_catalog(library) == catalog, "Published catalog mismatch")
    except BaseException:
        for dest in reversed(replaced):
            if dest in backups:
                dest.write_bytes(backups[dest])
            else:
                dest.unlink(missing_ok=True)
        raise
    check_reference()
    print(f"{GLB.name}  {GLB.stat().st_size} bytes  {digest}", flush=True)


PREDICTION = (predict_landmarks, regress, fit)
MODELING = (
    project_identity,
    geometry,
    shoulders,
    skin_projection,
    skin_maps,
    secondary_maps,
    hair_palette,
    strand_atlas,
    skull_field,
    hair_maps,
    groom,
    motion,
    encode,
    build_raw,
)
CHECK_REPORTS = {
    roundtrip_check: (
        "roundtrip.json",
        "packing.json",
        "rig.json",
        "runtime.json",
        "spring_studies.npz",
        "fibers.json",
        "palette.json",
    ),
    khronos_check: ("validator.json",),
    likeness: ("likeness.json", "fit.json", "projection.json", "qa_likeness_overlay.png"),
    face_checks: ("face.json",),
    mouth_probe: ("probe.json",),
    contact_scan: ("contact.json",),
    anatomy: ("anatomy.json",),
    gaze_clearance: ("gaze.json", "pupil.json", "pitch_lag.json"),
    eye_sightlines: ("visibility.json",),
    lining_check: ("lining.json",),
    oral_clearance: ("oral.json",),
    study_check: ("studies.json",),
}
CHECKS = tuple(CHECK_REPORTS)
PROOFS = {
    **CHECK_REPORTS,
    portrait_sheet: ("portraits.json", "qa_portrait_sheet.png"),
    expression_sheet: ("expressions.json", "qa_arkit52_sheet.png"),
    viseme_sheet: ("visemes.json", "qa_viseme_syllables_sheet.png"),
}
PLATES = (portraits, expressions, visemes, portrait_sheet, expression_sheet, viseme_sheet)
BAKE = (*MODELING, pack, *CHECKS, *PLATES, publish)
BLENDER_TASKS = (strand_atlas, groom, motion, face_checks, portraits, expressions, visemes)


def baker_sources():
    """Source files covered by the offline privacy checks and cached QA proofs."""
    portrait_root = Path(__file__).resolve().parent
    rig_root = ROOT / "python" / "avatar_rig_kit" / "avatar_rig_kit"
    return sorted(
        [
            Path(__file__).resolve(),
            portrait_root / "portrait_face.py",
            portrait_root / "portrait_skin.py",
            portrait_root / "subject_config.py",
            *portrait_root.glob("_gnm_*.py"),
            rig_root / "_portrait.py",
            rig_root / "_tooling.py",
            rig_root / "asset_library.py",
            rig_root / "normalize_humanoid_rig.py",
            rig_root / "study_motion.py",
            *rig_root.glob("hair_card_gen/*.py"),
        ]
    )


def baker_digest():
    """Invalidate cached QA when a stage changes, including the reusable builders."""
    digest = hashlib.sha256()
    for path in baker_sources():
        digest.update(f"{path.relative_to(ROOT)} {sha(path)}\n".encode("ascii"))
    return digest.hexdigest()


def proof(task, digest):
    """Bind each offline check and plate to this exact decode, baker and GLB."""
    files = ("studio.unpacked.glb", *PROOFS[task])
    return {
        "glb": digest,
        "baker": baker_digest(),
        "results": {name: sha(QA_PLATES.get(name, WORK / name)) for name in files},
    }


def main(argv=None):
    """Run each step in its own process to release TFLite and JAX allocations."""
    parser = argparse.ArgumentParser(description="Offline GNM tutor portrait baker")
    tasks = {fn.__name__: fn for fn in (*PREDICTION, *BAKE)}
    groups = {"all": (*PREDICTION, *BAKE), "bake": BAKE, "audit": CHECKS}
    parser.add_argument(
        "step",
        choices=[*groups, *tasks],
        help=(
            "all runs inference through export, bake reuses the local first-order fit, "
            "audit checks an existing packed candidate. A single step uses cached inputs."
        ),
    )
    parser.add_argument(
        "--reference-image",
        type=Path,
        help="Path to a local 1536x1024 front/profile reference image (or set GNM_REFERENCE_IMAGE).",
    )
    parser.add_argument(
        "--style-image",
        type=Path,
        help="Path to a local hairstyle reference image (or set GNM_STYLE_IMAGE).",
    )
    parser.add_argument(
        "--subject-config",
        type=Path,
        help="Path to a declarative subject.toml manifest (or set GNM_SUBJECT_CONFIG).",
    )
    inside = "bpy" in sys.modules
    if argv is None and inside:
        argv = sys.argv[sys.argv.index("--") + 1 :]
    args = parser.parse_args(argv)
    if args.reference_image is not None:
        os.environ["GNM_REFERENCE_IMAGE"] = str(args.reference_image.expanduser().resolve())
    if args.style_image is not None:
        os.environ["GNM_STYLE_IMAGE"] = str(args.style_image.expanduser().resolve())
    if args.subject_config is not None:
        os.environ["GNM_SUBJECT_CONFIG"] = str(args.subject_config.expanduser().resolve())
        load_subject_config(args.subject_config)
    environment()
    initial_ref_sha = check_reference()
    if not inside and Path(sys.prefix).resolve() != ENV.resolve():
        parser.error("Run the baker with .local/gnm-venv/bin/python")
    if args.step in groups:
        for step in groups[args.step]:
            if step is publish and os.environ.get("GNM_REVIEW_BEFORE_PUBLISH") == "1":
                print("Ready for local plate review. Run publish after review.", flush=True)
                break
            print("Running", step.__name__, flush=True)
            if step in BLENDER_TASKS:
                blender(step.__name__)
            else:
                subprocess.run(
                    [str(ENV / "bin/python"), "-B", "-u", str(Path(__file__).resolve()), step.__name__],
                    cwd=ROOT,
                    check=True,
                )
    elif tasks[args.step] in BLENDER_TASKS and not inside:
        blender(args.step)
    else:
        task = tasks[args.step]
        digest = sha(PACKED) if task in PROOFS else None
        task()
        if digest is not None:
            require(sha(PACKED) == digest, "Packed GLB changed during an offline check")
            dump(WORK / ("proof_" + task.__name__ + ".json"), proof(task, digest))
    check_reference(expected_sha256=initial_ref_sha)


if __name__ == "__main__":
    main()
