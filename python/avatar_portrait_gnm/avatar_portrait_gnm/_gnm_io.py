"""Verified local GNM inputs, neutral bind frame and per-step cache formats."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from avatar_rig_kit._portrait import Camera, OrthographicCamera, Part, polar, rgb8, unit
from avatar_rig_kit._tooling import FOUNDRY_ROOT as ROOT
from avatar_rig_kit._tooling import STUDY_CLIPS
from avatar_rig_kit._tooling import write_json as dump
from avatar_rig_kit.asset_library import compute_sha256 as sha

from avatar_portrait_gnm.subject_config import default_subject_config

SUBJECT_CONFIG = default_subject_config()
CLIPS = STUDY_CLIPS
ENV = ROOT / ".local/gnm-venv"
WORK = Path(os.environ.get("GNM_BAKE_WORK", ENV / "work")).resolve()
WEIGHTS = ENV / "models/v4_0"
OUTPUT = ROOT / "assets-library/tutors" / SUBJECT_CONFIG.id
REFERENCE = OUTPUT / "reference" / SUBJECT_CONFIG.reference.front_side_filename
STYLE = OUTPUT / "reference" / SUBJECT_CONFIG.reference.hair_style_filename
GLB = OUTPUT / SUBJECT_CONFIG.glb_filename
SOURCES = ROOT / "assets-sources/tutors" / OUTPUT.name
# An explicit list keeps a new photo comparison out of the synthetic set
# until its inputs and destination have been reviewed.
QA_PLATES = {
    "qa_likeness_overlay.png": REFERENCE.parent / "qa_likeness_overlay.png",
    "qa_portrait_sheet.png": REFERENCE.parent / "qa_portrait_sheet.png",
    "qa_arkit52_sheet.png": SOURCES / "qa_arkit52_sheet.png",
    "qa_viseme_syllables_sheet.png": SOURCES / "qa_viseme_syllables_sheet.png",
}


# Relative to v4_0 on google/gnm-v4, google/glr-v4 and google/gmr-v4 respectively.
CHECKPOINTS = {
    "gnm_head.npz": "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44",
    "gnm_openxr_head.npz": "92b12b276fa9612c529ff58ff68847691ba31ec3551f498f8f7e32a5dc544229",
    "tflite/glr_head_large/metadata.json": "6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2",
    "tflite/glr_head_large/model.tflite": "78a9d416fa61f290d0c1a22be8a60626e0b6ce4befab048b8f8ba0e5039459cc",
    "tflite/gmr_head/metadata.json": "2f5a27643cbf29a6d534668f2228aa8b86e2d701e61c9c78d19225025dad15e8",
    "tflite/gmr_head/model.tflite": "6ad55f8ce0404940b7ac1da758ec7a663f7b433de20f6d3146c41506ddf7e877",
}


def reference_path(path=None):
    """Resolve the front/side reference image via explicit path, GNM_REFERENCE_IMAGE, or default."""
    if path is not None:
        return Path(path).expanduser().resolve()
    env = (os.environ.get("GNM_REFERENCE_IMAGE") or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return REFERENCE


def style_path(path=None):
    """Resolve the hairstyle reference image via explicit path, GNM_STYLE_IMAGE, or default."""
    if path is not None:
        return Path(path).expanduser().resolve()
    env = (os.environ.get("GNM_STYLE_IMAGE") or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return STYLE


def check_reference(path=None, *, expected_sha256=None):
    """Verify the local front/profile reference exists and return its SHA-256 digest."""
    resolved = reference_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Local GNM reference image not found at {resolved}; pass a path or set GNM_REFERENCE_IMAGE."
        )
    digest = sha(resolved)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Front/profile reference SHA-256 mismatch")
    return digest


def check_style(path=None, *, expected_sha256=None):
    """Verify the local hairstyle reference exists and return its SHA-256 digest."""
    resolved = style_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Local GNM style image not found at {resolved}; pass a path or set GNM_STYLE_IMAGE."
        )
    digest = sha(resolved)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Hairstyle reference SHA-256 mismatch")
    return digest


def crops(path=None, *, subject=None):
    from PIL import Image

    cfg = default_subject_config() if subject is None else subject
    ref = cfg.reference
    resolved = reference_path(path)
    check_reference(resolved)
    with Image.open(resolved) as image:
        if image.size != ref.image_size:
            raise ValueError(
                f"Expected a {ref.image_size[0]} x {ref.image_size[1]} side-by-side front/profile reference image"
            )
        width, height = ref.crop_width, ref.image_size[1]
        return [np.array(image.crop((x, 0, x + width, height)).convert("RGB")) for x in ref.crop_offsets_x]


def checkpoint(name):
    path = WEIGHTS / name
    if sha(path) != CHECKPOINTS[name]:
        raise ValueError(f"Model file checksum mismatch for {name}")
    return path


def cache(name):
    with np.load(WORK / (name + ".npz"), allow_pickle=False) as values:
        return dict(values)


def save(stem, **items):
    np.savez(WORK / (stem + ".npz"), **items)


class Head:
    """One shared triangulation, with local [0,1] UVs per material in GNM v4."""

    def __init__(self):
        self.model = np.load(checkpoint("gnm_head.npz"))
        self.xyz = self.model["template_vertex_positions"].astype(float)
        self.faces = self.model["triangles"]
        self.uv = self.model["triangle_uvs"].copy()
        self.uv[:, :, 1] = 1 - self.uv[:, :, 1]
        self.mirror = self.model["mirror_indices"]
        self.g = dict(zip(self.model["vertex_group_names"], self.model["vertex_groups"] > 0.5, strict=True))
        self.skin = self.g["skin"][self.faces].all(axis=1)
        self.eye = self.g["eyes"]
        self.landmarks = landmark_ids()
        self.oral = self.g["tongue"] | self.g["teeth"] | self.g["gums"]


def landmark_ids():
    metadata = json.loads(checkpoint("tflite/glr_head_large/metadata.json").read_text())
    return np.array(metadata["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"])


def fitted_cameras():
    fit = cache("first_order")
    cams = []
    for transform, intrinsic in zip(fit["transforms"][:, 1], fit["K"], strict=True):
        r = transform[:3, :3].astype(float)
        cams.append(Camera(r, transform[:3, 3] - r @ fit["joints"][1], intrinsic.astype(float)))
    return cams


def cameras():
    data = cache("orthographic")
    return [
        OrthographicCamera(r, t, k, yaw)
        for r, t, k, yaw in zip(data["R"], data["t"], data["K"], (0.0, 90.0), strict=True)
    ]


# A common bind frame for the groom, garment, humanoid, and inspection cameras.
# Work in eye-relative meters, then shift once for the exported humanoid.
EYE_ANCHOR = np.array(SUBJECT_CONFIG.eye_anchor, dtype=float)


class Frame:
    def __init__(self, eyes=None):
        self.rotation = fitted_cameras()[0].R * np.array([1, -1, -1])[:, None]
        # Use a proper rotation even when the fit was serialized as float32.
        u, _, vt = np.linalg.svd(self.rotation)
        self.rotation = u @ vt
        if eyes is None:
            fit = cache("neutral")
            # Older fits used the socket centers directly as gaze pivots.
            eyes = fit.get("socket_centers", fit["joints"][2:]).mean(0)
        self.eyes = eyes

    def local(self, p):
        return (p - self.eyes) @ self.rotation.T

    def original(self, p):
        return p @ self.rotation + self.eyes

    def world(self, p):
        return self.local(p) + EYE_ANCHOR

    def original_part(self, part):
        part.xyz = self.original(part.xyz)
        part.normal = part.normal @ self.rotation
        if part.proxy is not None:
            part.proxy = part.proxy @ self.rotation
        if part.tangent is not None:
            part.tangent[:, :3] = part.tangent[:, :3] @ self.rotation
        return part


def turntable(yaw=0.0, width=0.265, center=(0, -0.015, -0.052), pitch=0.0):
    frame = Frame()
    d = polar(-yaw, pitch)
    right = polar(90 - yaw, 0)
    up = unit(np.cross(d, right))
    R = np.stack((right, -up, -d)) @ frame.rotation
    focal = 7680.0
    K = np.array([[focal, 0, 384.0], [0, focal, 512.0], [0, 0, 1.0]])
    distance = width * focal / 768
    return Camera(R, [0.0, 0.0, distance] - R @ frame.original(np.asarray(center)), K)


KTX_DIR = WORK / "ktx"
DECODED = WORK / "decoded"


RAW_GLB = WORK / "studio.raw.glb"
PACKED = WORK / "studio.ktx2.glb"
ROUNDTRIP = WORK / "studio.unpacked.glb"


def record(key):
    return json.loads((WORK / (key + ".json")).read_text(encoding="ascii"))


def write_texture(name, pixels8, height=None):
    from PIL import Image

    im = Image.fromarray(rgb8(pixels8))
    if height:
        im = im.resize((im.width, height), Image.Resampling.LANCZOS)
    im.save(WORK / (name + ".png"), compress_level=3)


def read_part(name):
    d = cache("part_" + name)
    d["weights"] = {k[2:]: d.pop(k) for k in list(d) if k.startswith("w_")}
    d.update(name=str(d["name"]), material=str(d["material"]))
    return Part(**d)


def save_part(part):
    n = len(part.xyz)
    if part.faces.size == 0 or part.faces.min() < 0 or part.faces.max() >= n:
        raise ValueError("Bad indices on " + part.name)
    if not np.isfinite(part.xyz).all() or not np.isfinite(part.normal).all():
        raise ValueError("Non-finite geometry on " + part.name)
    if part.morph is not None and part.morph.shape != (52, n, 3):
        raise ValueError("Mismatched morph dictionary on " + part.name)
    values = {k: v for k, v in vars(part).items() if k not in ("weights",) and v is not None}
    values.update({"w_" + k: np.broadcast_to(v, (n,)) for k, v in part.weights.items()})
    save("part_" + part.name, **values)


def read_parts(group):
    return [read_part(name) for name in json.loads((WORK / (group + ".json")).read_text())]


def write_parts(group, parts):
    for part in parts:
        save_part(part)
    dump(WORK / (group + ".json"), [part.name for part in parts])
