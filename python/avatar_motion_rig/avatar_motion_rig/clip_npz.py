"""AvatarClipNPZ v1, in glTF Y-up, +Z-forward meters and local XYZW rotations.

The wire format is deliberately independent of Blender and of the rig builder.
Only the explicit humanoid allowlist can carry animation. Spring chains can have
arbitrary names, so filtering by a few known prefixes would be insufficient.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ._quat import quat_chord_angle_deg, quat_slerp_xyzw

SCHEMA_VERSION = "avatar-clip-npz-v1"
SKELETON = "humanoid-rig-v1"
IN_PLACE_CLIPS = frozenset(("walk", "run", "jump", "fall", "land", "hover"))
LOOP_ANGLE_DEG = 0.5
LOOP_POSITION_M = 0.002
IN_PLACE_M = 1e-5

DIGITS = {
    "thumb": ("ThumbMetacarpal", "ThumbProximal", "ThumbDistal"),
    **{
        key: (digit + "Proximal", digit + "Intermediate", digit + "Distal")
        for key, digit in (("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Little"))
    },
}


def _contracts_dir() -> Path:
    env_dir = (os.environ.get("FOUNDRY_CONTRACTS_DIR") or "").strip()
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve()
        if (candidate / "humanoid-rig-v1.schema.json").is_file():
            return candidate
    here = Path(__file__).resolve()
    local = here.parent / "contracts"
    if (local / "humanoid-rig-v1.schema.json").is_file():
        return local
    for parent in here.parents:
        candidate = parent / "contracts"
        if (candidate / "humanoid-rig-v1.schema.json").is_file():
            return candidate
    raise FileNotFoundError("Could not locate contracts/humanoid-rig-v1.schema.json from avatar_motion_rig")


def _load_rig_bones() -> tuple[tuple[str, ...], tuple[str, ...]]:
    schema = json.loads((_contracts_dir() / "humanoid-rig-v1.schema.json").read_text(encoding="utf-8"))
    bones = schema["x-canonical-bones"]
    core54 = tuple(str(name) for name in bones["core54"])
    if len(core54) != 54:
        raise ValueError(f"Expected 54 core bones in humanoid-rig-v1.schema.json, got {len(core54)}")
    core = (str(bones["root"]), *core54)
    optional = tuple(str(name) for name in bones.get("optionalHumanoid", ()))
    return core, (*core, *optional)


# Loaded exclusively from contracts/humanoid-rig-v1.schema.json.
CORE_BONES, HUMANOID_BONES = _load_rig_bones()


@dataclass
class AvatarClip:
    """Dense inclusive frames. Optional root motion is separate from the local pose."""

    clip_name: str
    fps: float
    loop: bool
    source_hips_height_m: float
    bone_names: tuple[str, ...]
    rot_xyzw: np.ndarray
    hips_pos: np.ndarray
    root_pos: np.ndarray | None = None
    root_yaw: np.ndarray | None = None
    foot_contacts: np.ndarray | None = None
    face_arkit52: np.ndarray | None = None
    meta: dict[str, Any] | None = None
    schema_version: str = SCHEMA_VERSION
    skeleton: str = SKELETON


_OPTIONAL = {"root_pos": (3,), "root_yaw": (), "foot_contacts": (2,), "face_arkit52": (52,)}
_TEXT = ("schema_version", "skeleton", "clip_name")
_FLOATS = ("fps", "source_hips_height_m")
_REQUIRED = frozenset((*_TEXT, *_FLOATS, "loop", "bone_names", "rot_xyzw", "hips_pos"))


def _positive(name: str, value: float) -> None:
    if (
        not isinstance(value, (float, int, np.floating, np.integer))
        or isinstance(value, bool)
        or not 0 < value <= np.finfo(np.float32).max
        or np.float32(value) == 0
    ):
        raise ValueError(f"{name} must be a positive finite float32 value")


def _metadata(meta: dict) -> str:
    if not isinstance(meta, dict):
        raise TypeError("meta_json must encode a JSON object")
    try:
        return json.dumps(meta, allow_nan=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError("meta must contain finite, JSON-serializable data") from exc


def check_loop_closure(clip: AvatarClip) -> tuple[bool, float, float]:
    """Return closure status, largest local angular gap (degrees) and hips distance (meters).

    Use the shorter quaternion chord, including q == -q after a full revolution.
    Normalizing in float64 avoids losing sub-degree motion near dot == 1.
    """
    angle_deg = float(quat_chord_angle_deg(clip.rot_xyzw[0], clip.rot_xyzw[-1]).max())
    start, end = clip.hips_pos[[0, -1]].astype(np.float64)
    dist = float(np.linalg.norm(end - start))
    # Compare at wire precision, including exactly 0.002 m stored as float32.
    closed = np.float32(angle_deg) <= LOOP_ANGLE_DEG and np.float32(dist) <= LOOP_POSITION_M
    return bool(closed), angle_deg, dist


def _check_array(name: str, arr: np.ndarray, shape: tuple[int, ...]) -> None:
    if not isinstance(arr, np.ndarray) or arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if name == "foot_contacts":
        if arr.dtype != np.bool_:
            raise ValueError("foot_contacts must be boolean")
    elif (
        arr.dtype.kind != "f" or not np.isfinite(arr).all() or np.any(np.abs(arr) > np.finfo(np.float32).max)
    ):
        raise ValueError(f"{name} must contain finite floating point values representable in float32")


def validate_channels(clip: AvatarClip, *, in_place: bool = False) -> None:
    """Validate the fields and channels before measuring or enforcing loop closure."""
    if not isinstance(clip.schema_version, str) or clip.schema_version != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}")
    if not isinstance(clip.skeleton, str) or clip.skeleton != SKELETON:
        raise ValueError(f"skeleton must be {SKELETON!r}")
    if not isinstance(clip.clip_name, str) or not clip.clip_name.strip():
        raise ValueError("clip_name must be a nonempty string")
    if not isinstance(clip.loop, (bool, np.bool_)):
        raise TypeError("loop must be a boolean")
    for key in _FLOATS:
        _positive(key, getattr(clip, key))
    if clip.meta is not None:
        _metadata(clip.meta)
    names = np.asarray(clip.bone_names)
    if names.ndim != 1 or names.dtype.kind != "U" or not names.size:
        raise ValueError("bone_names must be a nonempty sequence of strings")
    if len(set(names)) != len(names):
        raise ValueError("bone_names must be unique")
    invalid = sorted(set(names).difference(HUMANOID_BONES))
    if invalid:
        raise ValueError(
            "Only canonical humanoid bones may be keyed (no Twist or spring bones): " + ", ".join(invalid)
        )

    q = clip.rot_xyzw
    if not isinstance(q, np.ndarray) or q.ndim != 3 or not len(q):
        raise ValueError("rot_xyzw must have shape (F, B, 4) with F >= 1")
    frames = len(q)
    _check_array("rot_xyzw", q, (frames, len(names), 4))
    _check_array("hips_pos", clip.hips_pos, (frames, 3))
    for key, dims in _OPTIONAL.items():
        value = getattr(clip, key)
        if value is not None:
            _check_array(key, value, (frames, *dims))

    q64 = q.astype(np.float64, copy=False)
    if np.any(np.abs(np.linalg.norm(q64, axis=-1) - 1) > 1e-5):
        raise ValueError("rot_xyzw must contain unit quaternions")
    if np.any(np.sum(q64[:-1] * q64[1:], axis=-1) < 0):
        raise ValueError("rot_xyzw must be sign-continuous across frames")
    if in_place or clip.clip_name in IN_PLACE_CLIPS or (clip.meta or {}).get("in_place"):
        horizontal = clip.hips_pos[:, [0, 2]].astype(np.float64)
        if np.float32(np.linalg.norm(horizontal, axis=1).max()) >= IN_PLACE_M:
            raise ValueError("in-place horizontal hips_pos drift must be < 1e-5 m")


def validate_clip(clip: AvatarClip, *, in_place: bool = False) -> None:
    """Reject malformed v1 fields, invalid rotations, in-place drift and open loops."""
    validate_channels(clip, in_place=in_place)
    if clip.loop:
        closed, angle, dist = check_loop_closure(clip)
        if not closed:
            raise ValueError(f"loop closure failed: rotation {angle:.7g} deg, hips {dist:.7g} m")


def save_clip_npz(path: str | Path, clip: AvatarClip) -> None:
    """Write only v1 fields, checking the actual float32 samples before opening the file."""
    validate_clip(clip)
    arrays = {
        key: value.astype(np.float32, copy=False) if key != "foot_contacts" else value
        for key in ("rot_xyzw", "hips_pos", *_OPTIONAL)
        if (value := getattr(clip, key)) is not None
    }
    if any(getattr(clip, k) is not v for k, v in arrays.items()):
        validate_clip(replace(clip, **arrays))
    arrays.update({key: np.asarray(getattr(clip, key), dtype=np.str_) for key in _TEXT})
    arrays.update({key: np.float32(getattr(clip, key)) for key in _FLOATS})
    arrays.update(loop=np.bool_(clip.loop), bone_names=np.asarray(clip.bone_names, dtype=np.str_))
    if clip.meta is not None:
        arrays["meta_json"] = np.str_(_metadata(clip.meta))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Close the ZIP central directory before publishing to concurrent readers.
    fd, name = tempfile.mkstemp(dir=out.parent, suffix=".tmp")
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **arrays)
        temp.chmod(out.stat().st_mode & 0o777 if out.exists() else 0o644)
        os.replace(temp, out)
    finally:
        temp.unlink(missing_ok=True)


def load_clip_npz(path: str | Path) -> AvatarClip:
    """Read a v1 archive without pickle or silent dtype conversions."""
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        if missing := _REQUIRED - keys:
            raise ValueError("Missing required arrays: " + ", ".join(sorted(missing)))
        if unknown := keys.difference(_REQUIRED, _OPTIONAL, ("meta_json",)):
            raise ValueError("Unknown v1 arrays: " + ", ".join(sorted(unknown)))
        if len(data.files) != len(keys):
            raise ValueError("Duplicate arrays in clip")
        fields = {}
        for key in data.files:
            arr = data[key]
            if key in (*_TEXT, "bone_names", "meta_json"):
                if arr.dtype.kind != "U":
                    raise ValueError(f"{key} must have unicode dtype")
            elif arr.dtype != (np.bool_ if key in ("loop", "foot_contacts") else np.float32):
                raise ValueError(f"Invalid dtype for {key}: {arr.dtype}")
            if key in (*_TEXT, *_FLOATS, "loop", "meta_json"):
                if arr.shape != ():
                    raise ValueError(f"{key} must be a scalar")
                if key == "meta_json":
                    fields["meta"] = json.loads(arr.item())
                    if not isinstance(fields["meta"], dict):
                        raise ValueError("meta_json must encode a JSON object")
                else:
                    fields[key] = arr.item()
            elif key == "bone_names":
                if arr.ndim != 1:
                    raise ValueError("bone_names must be one-dimensional")
                fields[key] = tuple(arr.tolist())
            else:
                fields[key] = arr
    clip = AvatarClip(**fields)
    validate_clip(clip)
    return clip


def retarget_clip_height(clip: AvatarClip, target_hips_height_m: float) -> AvatarClip:
    """Return a new clip with only the hips translation and rest height changed."""
    validate_clip(clip)
    _positive("target_hips_height_m", target_hips_height_m)
    ratio = float(target_hips_height_m) / float(clip.source_hips_height_m)
    scaled = clip.hips_pos.astype(np.float64) * ratio
    result = replace(
        clip, hips_pos=scaled.astype(np.float32), source_hips_height_m=float(target_hips_height_m)
    )
    validate_clip(result)
    return result


def sample_clip(clip: AvatarClip, times: np.ndarray, fps: float) -> AvatarClip:
    """Sample clip tracks at fractional frame indices using shortest-arc slerp."""
    t_arr = np.asarray(times, dtype=np.float64)
    if t_arr.ndim != 1 or not len(t_arr) or not np.isfinite(t_arr).all():
        raise ValueError("times must be a nonempty 1D array of finite frame indices")
    n = len(clip.hips_pos)
    if float(t_arr.min()) < 0.0 or float(t_arr.max()) > float(n - 1):
        raise ValueError("times must lie within [0, frames - 1]")
    _positive("fps", fps)
    i = np.minimum(n - 1, t_arr.astype(int))
    j = np.minimum(n - 1, i + 1)
    u = t_arr - i

    def _lerp(track: np.ndarray | None) -> np.ndarray | None:
        if track is None:
            return None
        alpha = u.reshape((-1,) + (1,) * (track.ndim - 1))
        return (track[i] + alpha * (track[j] - track[i])).astype(np.float32)

    q = quat_slerp_xyzw(clip.rot_xyzw[i], clip.rot_xyzw[j], u[:, None]).astype(np.float32)
    exact = u == 0.0
    if np.any(exact):
        q[exact] = clip.rot_xyzw[i[exact]]
    contacts = None
    if clip.foot_contacts is not None:
        contacts = clip.foot_contacts[i] & (clip.foot_contacts[j] | exact[:, None])
    return replace(
        clip,
        fps=float(fps),
        rot_xyzw=q,
        hips_pos=_lerp(clip.hips_pos),
        root_yaw=_lerp(clip.root_yaw),
        root_pos=_lerp(clip.root_pos),
        face_arkit52=_lerp(clip.face_arkit52),
        foot_contacts=contacts,
    )


def resample_clip(clip: AvatarClip, subdivisions: int) -> AvatarClip:
    """Subdivide every frame interval while preserving authored keys and duration."""
    if not isinstance(subdivisions, int) or isinstance(subdivisions, bool) or subdivisions < 1:
        raise ValueError("subdivisions must be a positive integer")
    if subdivisions == 1 or len(clip.hips_pos) <= 1:
        return clip
    intervals = len(clip.hips_pos) - 1
    times = np.arange(intervals * subdivisions + 1, dtype=np.float64) / subdivisions
    return sample_clip(clip, times, float(clip.fps) * subdivisions)
