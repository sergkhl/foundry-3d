"""KTX2 texture encoding, VRM/glTF assembly, decoded streams and manifest validation."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from avatar_rig_kit._face3d import ARKIT_NAMES as CHANNELS
from avatar_rig_kit._gltf import read_glb_chunks
from avatar_rig_kit._portrait import area_resize, linear_to_srgb, require, rgb8, srgb_to_linear, tangents
from avatar_rig_kit._tooling import ktx_extract_rgba8_file, ktx_validate, run_toktx
from avatar_rig_kit.cage_baker import verify_linear_uastc_tint_mask
from avatar_rig_kit.hair_card_gen import atlas_baker

from avatar_portrait_gnm._gnm_hair import HAIR_PARTS, SCALP_MATERIAL, SPRINGS
from avatar_portrait_gnm._gnm_io import (
    CLIPS,
    DECODED,
    EYE_ANCHOR,
    KTX_DIR,
    RAW_GLB,
    ROOT,
    ROUNDTRIP,
    SUBJECT_CONFIG,
    WORK,
    Frame,
    cache,
    dump,
    read_part,
    read_parts,
    sha,
)
from avatar_portrait_gnm._gnm_rig import pivots_for_sockets, skeleton
from avatar_portrait_gnm.portrait_face import (
    CONJUNCTIVA_COLOR,
    CONJUNCTIVA_ROUGHNESS,
    CREPE_NORMAL_SCALE,
    CREPE_ROUGHNESS,
    FIBER_ROUGHNESS,
    IRIS_UV_CENTER,
    IRIS_UV_RADIUS,
    oral_material,
    spring_colliders,
)
from avatar_portrait_gnm.portrait_skin import roughness_variance_mipmaps, runtime_uv

DETAIL_TEXTURES = {"wrinkleTextureIndex": "skin_wrinkles", "microPoreTextureIndex": "skin_micro_pores"}
STRAND_COUNTS = {"standardCount": 256, "ultraCount": 1024, "pointCountPerStrand": 9}
STRAND_BYTES = {"attachments": 1024 * 16, "points": 1024 * 9 * 8}
KTX_LINEAR = {
    "skin_normal": 0.74,
    "skin_orm_sss": 1.0,
    "hair_blonde_flow": 0.65,
    "hair_blonde_depth": 1.9,
    "studio_crepe_normal": 1.55,
    "skin_micro_pores": 0.12,
    "skin_wrinkles": 0.10,
}
KTX_SRGB = {
    "skin_albedo": 250,
    "eye_L": 245,
    "eye_R": 245,
    "teeth_gums": 198,
    "tongue": 183,
    "Eyelash_Upper": 238,
    "Eyelash_Lower": 238,
    "Eyebrow": 230,
    "hair_blonde_albedo": 255,
    "studio_crepe": 193,
}


def texture_mips(source):
    """Supply authored mip levels to toktx in largest-to-smallest order."""
    from PIL import Image

    if source.stem not in ("skin_orm_sss", "hair_blonde_albedo", *DETAIL_TEXTURES.values()):
        return ()
    with Image.open(source) as image:
        if image.mode != "RGBA":
            raise ValueError(f"Expected four straight channels in {source.name}")
        rgba = np.array(image)
    if source.stem == "skin_orm_sss":
        with Image.open(source.with_name("skin_normal.png")) as image:
            return roughness_variance_mipmaps(rgba, np.array(image))[1:]
    if source.stem in DETAIL_TEXTURES.values():
        # Alpha is independent data. Never filter these in premultiplied space.
        values = rgba.astype(np.float32)
        levels = []
        while max(values.shape[:2]) > 1:
            values = area_resize(values, *(max(1, n // 2) for n in values.shape[:2]))
            levels.append(rgb8(values))
        return tuple(levels)
    linear = rgba.astype(np.float32) / 255
    linear[..., :3] = srgb_to_linear(rgba[..., :3])
    chain = atlas_baker.coverage_preserving_mipmaps(
        linear, lanes=atlas_baker.ATLAS_LANES, levels=None, etc1s=True
    )
    return tuple(rgb8(np.dstack((linear_to_srgb(m[..., :3]), m[..., 3] * 255))) for m in chain[1:])


def encode_texture(name):
    from PIL import Image

    source = WORK / (name + ".png")
    mips = texture_mips(source)
    dst = KTX_DIR / (name + ".ktx2")
    stamp = KTX_DIR / (name + ".json")
    linear = name in KTX_LINEAR
    # Fingerprint the same settings passed to the shared encoder. Its
    # single-thread default keeps RDO and the texture cache deterministic.
    settings = (
        {
            "codec": "uastc",
            "primaries": "none",
            "zcmp": 19,
            "extra_args": ["--uastc_rdo_l", str(KTX_LINEAR[name]), "--uastc_rdo_m"],
        }
        if linear
        else {"codec": "etc1s", "oetf": "srgb", "clevel": 2, "qlevel": KTX_SRGB[name]}
    )
    settings.update(mipmap=bool(mips), genmipmap=not mips)
    request = {"settings": settings, "input": sha(source)}
    if mips:
        # Include changes in normal variance, cutoff and filter implementations.
        request["mips"] = [hashlib.sha256(m.tobytes()).hexdigest() for m in mips]
    decoded = DECODED / (name + ".png")
    if not (
        stamp.exists()
        and dst.exists()
        and decoded.exists()
        and json.loads(stamp.read_text()) == {**request, "output": sha(dst), "preview": sha(decoded)}
    ):
        with TemporaryDirectory(dir=KTX_DIR) as folder:
            inputs = [source]
            for i, mip in enumerate(mips, 1):
                path = Path(folder) / f"{name}_{i}.png"
                Image.fromarray(mip).save(path, compress_level=1)
                inputs.append(path)
            run_toktx(dst, inputs, cwd=WORK, **settings)
        ktx_validate(dst, cwd=WORK)
        ktx_extract_rgba8_file(dst, decoded, cwd=WORK)
        dump(stamp, {**request, "output": sha(dst), "preview": sha(decoded)})
    if name == "skin_orm_sss" or name in DETAIL_TEXTURES.values():
        verify_linear_uastc_tint_mask(dst, gltf_data=True)
    print(name, dst.stat().st_size, flush=True)
    return dst.stat().st_size


def encode():
    KTX_DIR.mkdir(exist_ok=True)
    DECODED.mkdir(exist_ok=True)
    print("Total KTX2 bytes", sum(encode_texture(name) for name in (*KTX_SRGB, *KTX_LINEAR)))


MATERIALS = SUBJECT_CONFIG.materials.to_manifest_dict()
_GAZE_JOINTS = ("leftEye", "rightEye")
FRAMING = {
    "eyeHeightM": float(EYE_ANCHOR[1]),
    "bustCenterY": SUBJECT_CONFIG.framing.bust_center_y,
    # Preserve the old vertical span at the target with a longer lens.
    "defaultCameraDistM": SUBJECT_CONFIG.framing.default_camera_dist_m,
    "cameraFovDeg": SUBJECT_CONFIG.framing.camera_fov_deg,
    "supportsCatExtras": SUBJECT_CONFIG.framing.supports_cat_extras,
}


def portrait_appearance(subject=None):
    """Return runtime appearance overrides embedded into GLB root and scene extras."""
    cfg = SUBJECT_CONFIG if subject is None else subject
    return cfg.appearance.to_runtime_dict()


def _framing(doc=None):
    """Frame the fitted optical centers and, when supported, the bind-pose crown."""
    framing = FRAMING.copy()
    # EYE_ANCHOR is the socket reference for the bust. The fitted gaze
    # pivots move independently when the corneal axis is straightened.
    # Measure them again from the packed hierarchy for the manifest.
    if doc is not None and "nodes" in doc:
        from avatar_rig_kit._gltf import hierarchy

        bones = doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
        _, bind = hierarchy(doc["nodes"])
        eyes = [bones[name]["node"] for name in _GAZE_JOINTS]
        framing["eyeHeightM"] = round(float(bind[eyes, 1, 3].mean()), 7)
    elif doc is None and (WORK / "neutral.npz").is_file() and (WORK / "first_order.npz").is_file():
        _, pivots = skeleton()
        framing["eyeHeightM"] = round(float(np.mean([pivots[name][1] for name in _GAZE_JOINTS])), 7)

    schema = json.loads((ROOT / "contracts/tutor-bust.schema.json").read_text())
    if "crownHeightM" not in schema["properties"]["framing"]["properties"]:
        return framing
    if doc is None:
        # Scene extras are installed before the first POSITION accessor.
        # Material-only callers can request hints without a fitted bust.
        groups = ("head", "body", "hair")
        if not all((WORK / (group + ".json")).is_file() for group in groups):
            return framing
        frame = Frame()
        crown = max(
            frame.world(part.xyz)[:, 1].astype(np.float32).max()
            for group in groups
            for part in read_parts(group)
        )
    else:
        # Independently check the extrema of the packed float32 streams.
        crown = max(
            doc["accessors"][prim["attributes"]["POSITION"]]["max"][1]
            for mesh in doc["meshes"]
            for prim in mesh["primitives"]
        )
    return {**framing, "crownHeightM": round(float(crown), 4)}


def studio_hints(subject=None):
    # The manifest schema closes every object. Keep the shader binding
    # contract alongside the glTF primitives that actually consume it.
    cfg = SUBJECT_CONFIG if subject is None else subject
    return {
        "id": cfg.id,
        "units": "m",
        "up": "+Y",
        "forward": "+Z",
        "materials": cfg.materials.to_manifest_dict(),
        "framing": _framing(),
        "headMesh": "Head",
        "bodyMesh": "Body_Bust",
        "hairMesh": "Hair",
        "morphDictionary": "arkit52",
        "eyeJoints": list(_GAZE_JOINTS),
        "skin": {
            "material": "Skin",
            "albedo": "skin_albedo",
            "normal": "skin_normal",
            "ormSss": "skin_orm_sss",
            "channels": ["ao", "roughness", "thickness", "oil"],
            "oralLiningUvRect": list(cfg.oral_uv.lining_rect),
        },
        "eyes": {
            "irisUvCenter": list(cfg.eye_calibration.iris_uv_center),
            "irisUvRadius": cfg.eye_calibration.iris_uv_radius,
            "irisUvLinear": True,
            "bakedLidShadow": False,
            "interior": ["Eye_Interior_L", "Eye_Interior_R"],
            "cornea": ["Eye_Cornea_L", "Eye_Cornea_R"],
            "tearLine": "Eye_TearLine",
            "caruncle": "Eye_Caruncle",
            "lining": "Eye_Conjunctiva",
        },
        "hair": {
            "materials": [role for _, role in HAIR_PARTS.values()],
            "proxyNormal": "_PROXY_NORMAL",
            "threeAttribute": "_proxy_normal",
            "bindAs": "proxyNormal",
            "vertexAlpha": {SCALP_MATERIAL: "COLOR_0.a"},
            "copyVertexColors": True,
            "shadowCasters": ["HairCombed", "HairFlyaways"],
            "flow": "hair_blonde_flow",
            "depth": "hair_blonde_depth",
            "flowRG": "signed root-to-tip UV",
            "flowB": "strand normal Z",
            "depthRGB": ["relief", "ao", "strandId"],
            "rootDirection": "+V",
            "alphaMode": cfg.materials.default_hair_alpha_mode,
        },
    }


def install_rig(doc, *, subject=None):
    from avatar_rig_kit import normalize_humanoid_rig as vrm

    cfg = SUBJECT_CONFIG if subject is None else subject
    appearance = portrait_appearance(cfg)
    data = doc.data
    nodes = data["nodes"]
    parents, pos = skeleton()
    ids = {name: i for i, name in enumerate(parents)}
    data.setdefault("extras", {})["portraitAppearance"] = appearance
    data["scenes"][0].update(
        name="Studio tutor",
        extras={"foundryTutorBust": studio_hints(cfg), "portraitAppearance": appearance},
    )
    data["scenes"][0]["nodes"].append(ids["root"])
    for name, parent in parents.items():
        offset = pos[name] - pos[parent] if parent else pos[name]
        nodes.append({"name": name, "translation": offset.tolist(), "rotation": [0, 0, 0, 1]})
    for name, parent in parents.items():
        if parent:
            nodes[ids[parent]].setdefault("children", []).append(ids[name])
    # VRM humanoid references are node indices. The six mandatory leg
    # nodes carry no geometry, animation channels or inverse binds.
    humanoid = ids.copy()
    for name in vrm.VRM_LEG_NODES:
        parent = vrm.PARENTS[name]
        humanoid[name] = len(nodes)
        nodes[humanoid[parent]].setdefault("children", []).append(len(nodes))
        nodes.append({"name": name, "translation": (pos[name] - pos[parent]).tolist()})
    for name, world in pivots_for_sockets(pos).items():
        parent = vrm.SOCKET_PARENTS[name]
        nodes[ids[parent]].setdefault("children", []).append(len(nodes))
        nodes.append({"name": name, "translation": (world - pos[parent]).tolist()})
    ibm = np.tile(np.eye(4), (len(parents), 1, 1))
    ibm[:, :3, 3] = -np.stack([pos[name] for name in parents])
    data["skins"].append(
        {
            "name": "humanoid-rig-v1-bust",
            "skeleton": ids["root"],
            "joints": list(ids.values()),
            "inverseBindMatrices": doc.add(ibm, "MAT4"),
        }
    )
    colliders = spring_colliders()
    vrm._extensions(data, humanoid, {"name": cfg.display_name, "version": "1.0.0"}, SPRINGS, colliders)
    return ids


def animation_channels(doc, ids):
    tracks = cache("clips")
    animations = doc.data.setdefault("animations", [])
    for name in CLIPS:
        q = tracks[name]
        t = doc.add(np.arange(len(q), dtype=float) / 30.0, "SCALAR", bounds=True)
        samplers, channels = [], []
        for bone, values in zip(tracks["names"], q.transpose(1, 0, 2), strict=True):
            if np.abs(values[:, :3]).max() < 2e-6:
                continue
            channels.append({"sampler": len(samplers), "target": {"path": "rotation", "node": ids[bone]}})
            samplers.append({"input": t, "output": doc.add(values, "VEC4"), "interpolation": "LINEAR"})
        animations.append({"name": name, "samplers": samplers, "channels": channels})


def weights_for(part, ids):
    # Sort by joint index first so that duplicated vertices on either side
    # of a UV, garment or neck split always round in the same direction.
    n = len(part.xyz)
    matrix = np.zeros((n, len(ids)))
    for k, w in part.weights.items():
        matrix[:, ids[k]] = w
    if (matrix < -1.0e-7).any() or not np.allclose(matrix.sum(1), 1.0):
        raise ValueError("Invalid skin weights on " + part.name)
    joints = np.argsort(-matrix, axis=1, kind="stable")[:, :4]
    w = np.take_along_axis(matrix, joints, axis=1).clip(0, 1)
    w *= 255 / w.sum(1, keepdims=True)
    # Quantize cumulative boundaries to preserve an exact UNORM8 sum of 255.
    values = np.diff(np.rint(np.cumsum(w, axis=1)), prepend=0.0, axis=1).astype(np.uint8)
    joints[values == 0] = 0
    return joints.astype(np.uint8), values


def texture_slots(doc):
    data = doc.data
    data["samplers"] = [
        {"magFilter": 9729, "minFilter": 9987, "wrapS": s, "wrapT": s} for s in (33071, 10497)
    ]
    data["images"], data["textures"], data["materials"] = [], [], []
    data.setdefault("extensionsUsed", []).extend(["KHR_texture_basisu", "KHR_materials_specular"])
    data["extensionsRequired"] = ["KHR_texture_basisu"]
    files = {}
    for i, key in enumerate((*KTX_SRGB, *KTX_LINEAR)):
        view = doc.view((KTX_DIR / (key + ".ktx2")).read_bytes())
        # Extras-only images have no conventional material slot. The data
        # suffix tells the standard packer these are linear UASTC payloads.
        image = key + "_data" if key in DETAIL_TEXTURES.values() else key
        data["images"].append({"name": image, "mimeType": "image/ktx2", "bufferView": view})
        data["textures"].append(
            {
                "name": key,
                "sampler": int(key in ("studio_crepe", "studio_crepe_normal", "skin_micro_pores")),
                "extensions": {"KHR_texture_basisu": {"source": i}},
            }
        )
        files[key] = i
    return files


def gltf_material(part, files):
    key = part.material
    name = part.name if key.startswith(("Eyelash", "Eyebrow", "Oral")) else key
    pbr = {"metallicFactor": 0.0, "roughnessFactor": 0.54}
    extra = {"role": key}
    mat = {"name": name, "pbrMetallicRoughness": pbr, "extras": extra}
    tex = texture_for(key)
    if tex:
        pbr["baseColorTexture"] = {"index": files[tex]}
    if key == "Skin":
        extra.update(shader="realistic-skin", udim=1001, **studio_hints()["skin"])
        mat.update(
            normalTexture={"index": files["skin_normal"], "scale": 0.87},
            occlusionTexture={"index": files["skin_orm_sss"], "strength": 0.87},
        )
        pbr.update(roughnessFactor=1.0, metallicRoughnessTexture={"index": files["skin_orm_sss"]})
    elif key.startswith("Eye_Interior"):
        extra.update(
            shader="realistic-eye",
            irisUvCenter=IRIS_UV_CENTER,
            irisUvRadius=IRIS_UV_RADIUS,
            irisUvLinear=True,
            bakedLidShadow=False,
            gazeBone="leftEye" if key.endswith("L") else "rightEye",
            udim=1002 if key.endswith("L") else 1004,
        )
        pbr["roughnessFactor"] = 0.18
    elif key.startswith("Eye_Cornea"):
        extra.update(
            shader="createRealisticCorneaMaterial",
            udim=1003 if key.endswith("L") else 1005,
            ior=1.376,
            clearcoat=1.0,
            clearcoatRoughness=0.015,
        )
        mat["alphaMode"] = "BLEND"
        pbr.update(roughnessFactor=0.02, baseColorFactor=[0.0024, 0.0037, 0.0052, 0.055])
    elif key == "Eye_Conjunctiva":
        mat.update(doubleSided=True)
        pbr.update(roughnessFactor=CONJUNCTIVA_ROUGHNESS, baseColorFactor=list(CONJUNCTIVA_COLOR))
        extra.update(binding="lid margins", follows="Head")
    elif key == "Eye_Caruncle":
        mat.update(doubleSided=True)
        pbr.update(roughnessFactor=0.24, baseColorFactor=[0.455, 0.247, 0.232, 1.0])
        extra.update(binding="lid margins")
    elif key == "Eye_TearLine":
        mat.update(alphaMode="BLEND", doubleSided=True)
        extra.update(shader="createRealisticTearLineMaterial", ior=1.336, clearcoat=1.0)
        pbr.update(roughnessFactor=0.085, baseColorFactor=[0.674, 0.395, 0.350, 0.10])
    elif key.startswith(("Eyelash", "Eyebrow")):
        mat.update(alphaMode="BLEND", doubleSided=True)
        pbr["roughnessFactor"] = FIBER_ROUGHNESS[key]
        if key.startswith("Eyelash"):
            mat["extensions"] = {"KHR_materials_specular": {"specularFactor": 0.24}}
        extra.update(follows="Head", binding="barycentric")
    elif key.startswith("Hair"):
        # The two data slots carry custom fields. Suppress the ordinary
        # glTF normal interpretation of the flow map on generic viewers.
        mat.update(
            alphaMode="MASK",
            alphaCutoff=atlas_baker.HAIR_CUTOFF,
            doubleSided=True,
            normalTexture={"index": files["hair_blonde_flow"], "scale": 0.0},
            occlusionTexture={"index": files["hair_blonde_depth"], "strength": 0.14},
        )
        extra.update(
            shader="avatar-hair",
            alphaMode="mask",
            vertexColors=part.color is not None,
            castShadow=key in studio_hints()["hair"]["shadowCasters"],
            proxyNormal="_PROXY_NORMAL",
            flowMap="hair_blonde_flow",
            depthMap="hair_blonde_depth",
            rootDirection="+V",
        )
        pbr["roughnessFactor"] = 0.48
    elif key.startswith("Oral"):
        oral = oral_material(key, upper=name.endswith("Upper"))
        extra["udim"] = oral.udim
        mat["extensions"] = {"KHR_materials_specular": {"specularFactor": oral.specular}}
        pbr["roughnessFactor"] = oral.roughness
        if oral.brightness != 1.0:
            pbr["baseColorFactor"] = [oral.brightness] * 3 + [1.0]
    elif key.startswith("Studio"):
        pbr["roughnessFactor"] = CREPE_ROUGHNESS
        mat["normalTexture"] = {"index": files["studio_crepe_normal"], "scale": CREPE_NORMAL_SCALE}
    return mat


def primitive(doc, part, morphing, frame, ids, files, zeros):
    material = gltf_material(part, files)
    materials = doc.data["materials"]
    if material not in materials:
        materials.append(material)
    joints, weights = weights_for(part, ids)
    attrs = {}

    def add(sem, value, kind, component=5126, normalized=False):
        i = doc.add(value, kind, component, target=34962, bounds=sem == "POSITION")
        if normalized:
            doc.accessors[i]["normalized"] = True
        attrs[sem] = i

    add("POSITION", frame.world(part.xyz), "VEC3")
    add("NORMAL", part.normal @ frame.rotation.T, "VEC3")
    add("TEXCOORD_0", runtime_uv(part), "VEC2")
    add("JOINTS_0", joints, "VEC4", 5121)
    add("WEIGHTS_0", weights, "VEC4", 5121, True)
    if part.material.startswith(("Skin", "Hair", "Eye_Interior", "Studio")):
        t = part.tangent if part.tangent is not None else tangents(part)
        add("TANGENT", np.c_[t[:, :3] @ frame.rotation.T, t[:, 3]], "VEC4")
    if part.proxy is not None:
        add("_PROXY_NORMAL", part.proxy @ frame.rotation.T, "VEC3")
    if part.color is not None:
        add("COLOR_0", rgb8(255 * part.color), "VEC4", 5121, True)
    prim = {
        "attributes": attrs,
        "material": materials.index(material),
        "indices": doc.add(part.faces.ravel(), "SCALAR", 5123, target=34963),
        "mode": 4,
        "extras": {"name": part.name, "materialRole": part.material},
    }
    if morphing:
        targets = []
        for i, name in enumerate(CHANNELS):
            n = len(part.xyz)
            if part.morph is not None and np.any(part.morph[i]):
                delta = part.morph[i].astype(float) @ frame.rotation.T
                idx = doc.add(delta, "VEC3", bounds=True, sparse=True)
            else:
                # A rigid globe or static accessory still needs the same
                # dictionary length. glTF 2.0 defines an implicit zero base.
                if n not in zeros:
                    zeros[n] = len(doc.accessors)
                    doc.accessors.append(
                        {
                            "type": "VEC3",
                            "componentType": 5126,
                            "count": n,
                            "min": [0.0] * 3,
                            "max": [0.0] * 3,
                        }
                    )
                idx = zeros[n]
            targets.append({"POSITION": idx})
        prim["targets"] = targets
    return prim


def build_raw():
    from avatar_rig_kit._gltf import Document, hierarchy
    from avatar_rig_kit.normalize_humanoid_rig import _audit_rig

    doc, frame = Document(), Frame()
    data = doc.data
    data["asset"]["generator"] = "Foundry 3D / Studio bust / GNM v4"
    ids = install_rig(doc)
    files, zeros = texture_slots(doc), {}
    hints = data["scenes"][0]["extras"]["foundryTutorBust"]
    hints["skin"].update({field: files[key] for field, key in DETAIL_TEXTURES.items()})
    hints["microStrands"] = STRAND_COUNTS.copy()
    strands = cache("micro_strands")
    for stream, length in STRAND_BYTES.items():
        payload = strands[stream].tobytes()
        require(len(payload) == length, "Invalid micro-strand " + stream)
        hints["microStrands"][stream + "BufferView"] = doc.view(payload)
    for name, group in (("Head", "head"), ("Body_Bust", "body"), ("Hair", "hair")):
        parts = read_parts(group)
        morphing = group == "head"
        prims = [primitive(doc, p, morphing, frame, ids, files, zeros) for p in parts]
        extra = {"parts": [p.name for p in parts]}
        mesh = {"name": name, "primitives": prims, "extras": extra}
        if morphing:
            mesh["weights"] = [0.0] * 52
            extra.update(targetNames=list(CHANNELS), **studio_hints()["eyes"])
        data["scenes"][0]["nodes"].append(len(data["nodes"]))
        data["nodes"].append({"name": name, "mesh": len(data["meshes"]), "skin": 0})
        data["meshes"].append(mesh)
    animation_channels(doc, ids)
    errors = []
    audit = _audit_rig(data, *hierarchy(data["nodes"]), errors, bust=True)
    if errors:
        raise ValueError(errors)
    dump(WORK / "rig.json", audit)
    doc.write(RAW_GLB)
    print("Raw glTF bytes", RAW_GLB.stat().st_size)


def texture_for(key):
    if key.startswith("Eye_Interior"):
        return "eye_" + key[-1]
    if key.startswith(("Eyelash", "Eyebrow")):
        return key
    if key.startswith("Hair"):
        return "hair_blonde_albedo"
    if key.startswith("Oral"):
        return oral_material(key).texture
    return {
        "Skin": "skin_albedo",
        "StudioCrepe": "studio_crepe",
        "StudioHem": "studio_crepe",
    }.get(key)


def load_glb(path):
    """Read container metadata without assuming decompressed bufferViews."""
    data, binary = read_glb_chunks(path)
    return data, memoryview(binary)


def embedded_strands(path):
    """Read the actual runtime records through their scene indices."""
    from avatar_rig_kit.hair_card_gen.curves_groom import EncodedStrands

    doc, binary = load_glb(path)
    batch = doc["scenes"][0]["extras"]["foundryTutorBust"]["microStrands"]
    streams = {}
    for key, length in STRAND_BYTES.items():
        view = doc["bufferViews"][batch[key + "BufferView"]]
        start = view.get("byteOffset", 0)
        require(
            view["buffer"] == 0 and start % 4 == 0 and view["byteLength"] == length,
            "Invalid embedded strand stream " + key,
        )
        streams[key] = bytes(binary[start : start + length])
    return EncodedStrands(**streams)


def resident_bytes(data, texture_block_bytes):
    """Upper-bound all 4x4 formats at 8 bpp with mips, including RGB ETC1S."""
    from avatar_rig_kit._gltf import DTYPES, WIDTHS

    geom = morph = reclaim = 0
    draws = 0
    for mesh in data["meshes"]:
        for prim in mesh["primitives"]:
            draws += 1
            attrs = prim["attributes"]
            n = data["accessors"][attrs["POSITION"]]["count"]
            targets = prim.get("targets", ())
            morph += 16 * n * len(targets)
            # The portrait binder can remove an entire zero-only morph bank.
            # A single moving channel keeps the full 52 layers resident.
            if targets and all(
                "bufferView" not in a and "sparse" not in a
                for target in targets
                for a in (data["accessors"][target["POSITION"]],)
            ):
                reclaim += 16 * n * len(targets)
            for sem, i in [*attrs.items(), ("indices", prim["indices"])]:
                a = data["accessors"][i]
                size = 4 if sem == "JOINTS_0" else np.dtype(DTYPES[a["componentType"]]).itemsize
                geom += (a["count"] * size * WIDTHS[a["type"]] + 3) & ~3
    count = len(data["skins"][0]["joints"])
    side = max(4, math.ceil(math.sqrt(count * 4) / 4) * 4)
    strands = data["scenes"][0]["extras"]["foundryTutorBust"].get("microStrands", {})
    budgets = {
        "textures8bppMipBytes": texture_block_bytes,
        "verticesAndIndicesBytes": geom,
        "denseMorphBytes": morph,
        "skinBytes": count * 64 + draws * side * side * 16,
        "microStrandBytes": sum(
            data["bufferViews"][index]["byteLength"]
            for key, index in strands.items()
            if key.endswith("BufferView")
        ),
        "studioReserveBytes": 256 * 1024,
    }
    return {
        **budgets,
        "totalBytes": sum(budgets.values()),
        "reclaimableMorphBytes": reclaim,
        "activeMorphBytes": morph - reclaim,
        "activeTotalBytes": sum(budgets.values()) - reclaim,
        "scope": "8 bpp GPU blocks with mips, decoded geometry with widened joint indices, "
        "RGBA32F morphs, inverse binds, one bone texture per primitive, strand records and studio reserve. "
        "Excludes the viewport, swapchain, driver allocations and CPU-side clips.",
    }


def unpacked_parts():
    """Rebuild draw streams from the Meshopt-decoded GLB, in GNM coordinates."""
    from avatar_rig_kit._gltf import Document

    frame = Frame()
    doc = Document.read(ROUNDTRIP)
    data = doc.data
    names = [data["nodes"][i]["name"] for i in data["skins"][0]["joints"]]
    result = []
    for mesh in data["meshes"]:
        for prim in mesh["primitives"]:
            key = prim["extras"]["name"]
            part = read_part(key)
            attrs = {k: doc.array(i) for k, i in prim["attributes"].items()}
            # Source vertex labels are used for anatomy and seam checks.
            # Reject a stale correspondence cache before inspecting the mesh.
            require(
                np.array_equal(frame.world(part.xyz).astype(np.float32), attrs["POSITION"]),
                f"Cached geometry differs from the packed {key}. Rebuild and pack the model first.",
            )
            part.faces = doc.array(prim["indices"]).astype(int).reshape(-1, 3)
            part.xyz = frame.original(attrs["POSITION"] - EYE_ANCHOR)
            part.normal = attrs["NORMAL"] @ frame.rotation
            part.uv = attrs["TEXCOORD_0"]
            part.color = attrs.get("COLOR_0")
            if "_PROXY_NORMAL" in attrs:
                part.proxy = attrs["_PROXY_NORMAL"] @ frame.rotation
            if "TANGENT" in attrs:
                tan = attrs["TANGENT"]
                part.tangent = np.c_[tan[:, :3] @ frame.rotation, tan[:, 3]]
            weights, joint = attrs["WEIGHTS_0"], attrs["JOINTS_0"]
            part.weights = {}
            for j in np.unique(joint):
                w = np.sum(np.where(joint == j, weights, 0), axis=1)
                if w.any():
                    part.weights[names[j]] = w
            part.morph = None
            if prim.get("targets"):
                deltas = np.stack([doc.array(t["POSITION"]) for t in prim["targets"]])
                part.morph = deltas @ frame.rotation
            result.append(part)
    return result


def manifest_for(doc, pack_report, memory, digest, *, subject=None):
    """Stay within the closed manifest schema. Shader bindings live on the GLB."""
    from jsonschema import Draft202012Validator

    cfg = SUBJECT_CONFIG if subject is None else subject
    schema = json.loads((ROOT / "contracts/tutor-bust.schema.json").read_text())
    split = pack_report["geometry"]["splitHead"]
    parts = {p["extras"]["name"] for m in doc["meshes"] for p in m["primitives"]}
    body_count = sum(
        len(p.get("targets", ())) for m in doc["meshes"] if m["name"] != "Head" for p in m["primitives"]
    )
    bones = [doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]]
    chains = doc["extensions"]["VRMC_springBone"]["springs"]
    obj = {
        "schemaVersion": "1.0.0",
        "id": cfg.id,
        "version": "1.0.0",
        "style": cfg.style,
        "displayName": cfg.display_name,
        "glbUrl": cfg.glb_filename,
        "sha256": digest,
        "geometry": {
            "headVertices": split["vertices"],
            "morphTargetCount": split["morphTargetCount"],
            "morphVramMiB": memory["denseMorphBytes"] / 2**20,
            "bodyBustMorphs": body_count,
            "glbSizeMB": pack_report["bytes"] / 1e6,
            "sceneVramBudgetMB": memory["totalBytes"] / 1e6,
            "hasHairCards": {name for name, _ in HAIR_PARTS.values()} <= parts,
            "hasEyeCornea": {"Eye_Cornea_L", "Eye_Cornea_R"} <= parts,
            "hasTearLine": "Eye_TearLine" in parts,
            "has3dLashes": all(
                "Eyelash_" + row + "_" + s in parts for row in ("Upper", "Lower") for s in "LR"
            ),
            "has3dBrows": {"Eyebrow_L", "Eyebrow_R"} <= parts,
        },
        "rig": {
            "standard": "humanoid-rig-v1-bust",
            "bones": bones,
            "springBoneChains": [chain["name"] for chain in chains],
            "hasGazeJoints": set(_GAZE_JOINTS) <= set(bones),
        },
        "clips": [a["name"] for a in doc["animations"]],
        "framing": _framing(doc),
        "materials": cfg.materials.to_manifest_dict(),
        "privacyZone": "public_asset",
    }
    if "appearance" in schema["properties"]:
        obj["appearance"] = cfg.appearance.to_manifest_dict()
    require(obj["framing"] == doc["scenes"][0]["extras"]["foundryTutorBust"]["framing"], "Framing mismatch")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(obj)
    return obj
