"""Declarative subject configuration loader for offline GNM portrait bakes.

Loads non-biometric calibration, ROI, landmark, grooming, and runtime appearance
parameters from a tutor subject.toml manifest using Python's stdlib tomllib.
Reference photo filenames are strictly relative and scoped to local_only.
"""

from __future__ import annotations

import math
import os
import re
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from avatar_rig_kit._tooling import FOUNDRY_ROOT as ROOT

DEFAULT_SUBJECT_ID = "realistic-female"
SCHEMA_VERSION = "1.0.0"

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_ASSET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_FORBIDDEN_PATH_RE = re.compile(r"(^/|^[A-Za-z]:|/Users/|\\|\x00|\r|\n)")


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_hex(value: str, label: str) -> str:
    _require(isinstance(value, str) and bool(_HEX_COLOR_RE.fullmatch(value)), f"{label} must be #rrggbb")
    return value.lower()


def _check_relative_filename(value: str, label: str) -> str:
    _require(isinstance(value, str) and bool(value), f"{label} must be a non-empty filename")
    _require(
        not _FORBIDDEN_PATH_RE.search(value) and "/" not in value and ".." not in value,
        f"{label} must be a plain relative filename without directory traversal: {value!r}",
    )
    return value


def _check_relative_toml_path(value: str, label: str) -> str:
    _require(isinstance(value, str) and value.endswith(".toml"), f"{label} must end with .toml")
    parts = value.split("/")
    _require(
        not _FORBIDDEN_PATH_RE.search(value)
        and not any(p in ("", ".", "..") for p in parts)
        and not any(p.casefold() == "reference" for p in parts),
        f"{label} must be a safe public relative POSIX path: {value!r}",
    )
    return value


def _as_float_tuple(values: Any, length: int, label: str) -> tuple[float, ...]:
    _require(isinstance(values, (list, tuple)) and len(values) == length, f"{label} must have {length} numbers")
    out = tuple(float(v) for v in values)
    _require(all(math.isfinite(v) for v in out), f"{label} must contain finite numbers")
    return out


def _as_int_tuple(values: Any, length: int, label: str) -> tuple[int, ...]:
    _require(isinstance(values, (list, tuple)) and len(values) == length, f"{label} must have {length} ints")
    _require(all(isinstance(v, int) and not isinstance(v, bool) for v in values), f"{label} must be integers")
    return tuple(int(v) for v in values)


def _as_point_list(values: Any, dims: int, min_len: int, label: str) -> tuple[tuple[float, ...], ...]:
    _require(
        isinstance(values, (list, tuple)) and len(values) >= min_len,
        f"{label} must have at least {min_len} points",
    )
    return tuple(_as_float_tuple(row, dims, f"{label}[{i}]") for i, row in enumerate(values))


def _as_int_point_list(values: Any, dims: int, min_len: int, label: str) -> tuple[tuple[int, ...], ...]:
    _require(
        isinstance(values, (list, tuple)) and len(values) >= min_len,
        f"{label} must have at least {min_len} integer rows",
    )
    return tuple(_as_int_tuple(row, dims, f"{label}[{i}]") for i, row in enumerate(values))


@dataclass(frozen=True, slots=True)
class ReferenceConfig:
    privacy_zone: str = "local_only"
    front_side_filename: str = "reference_front_side.jpg"
    hair_style_filename: str = "reference_hair_style.jpg"
    image_size: tuple[int, int] = (1536, 1024)
    crop_width: int = 768
    crop_offsets_x: tuple[int, int] = (0, 768)

    def validate(self) -> None:
        _require(self.privacy_zone == "local_only", "reference.privacy_zone must be 'local_only'")
        _check_relative_filename(self.front_side_filename, "reference.front_side_filename")
        _check_relative_filename(self.hair_style_filename, "reference.hair_style_filename")
        _require(self.image_size[0] > 0 and self.image_size[1] > 0, "reference.image_size must be positive")
        _require(0 < self.crop_width <= self.image_size[0], "reference.crop_width out of bounds")
        _require(
            all(0 <= x and x + self.crop_width <= self.image_size[0] for x in self.crop_offsets_x),
            "reference.crop_offsets_x out of bounds",
        )


@dataclass(frozen=True, slots=True)
class PhotoRoisConfig:
    front_box: tuple[int, int, int, int] = (78, 201, 609, 652)
    side_box: tuple[int, int, int, int] = (177, 198, 540, 661)
    focal_scale: float = 7.5
    gmr_rng_seed: int = 431
    front_outline_rows: tuple[int, int, int] = (392, 755, 2)
    side_outline_row_spans: tuple[tuple[int, int, int], ...] = ((220, 404, 2), (432, 842, 2))
    side_chin_cols: tuple[int, int, int] = (450, 618, 2)

    @property
    def boxes(self) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
        return (self.front_box, self.side_box)

    @property
    def xyxy_boxes(self) -> list[list[int]]:
        return [
            [x, y, x + w, y + h]
            for x, y, w, h in (self.front_box, self.side_box)
        ]

    def validate(self) -> None:
        for name, box in (("front_box", self.front_box), ("side_box", self.side_box)):
            _require(box[2] > 0 and box[3] > 0, f"photo_rois.{name} width and height must be positive")
        _require(self.focal_scale > 0, "photo_rois.focal_scale must be positive")
        for name, span in (
            ("front_outline_rows", self.front_outline_rows),
            ("side_chin_cols", self.side_chin_cols),
            *((f"side_outline_row_spans[{i}]", s) for i, s in enumerate(self.side_outline_row_spans)),
        ):
            _require(span[0] < span[1] and span[2] > 0, f"photo_rois.{name} must be (start, stop, step)")


@dataclass(frozen=True, slots=True)
class RegistrationConfig:
    front_bind_xy: tuple[float, float] = (380.62415183, 431.253240626)
    front_bind_scale: float = 3789.4243342873
    profile_bind_x: float = 497.6032114044
    profile_pupil_x: float = 558.5
    profile_apex_x: float = 567.5

    def validate(self) -> None:
        _require(self.front_bind_scale > 0, "registration.front_bind_scale must be positive")


@dataclass(frozen=True, slots=True)
class LandmarksConfig:
    eye_socket_start_vertex: int = 552
    lip_start_vertex: int = 4608
    lip_end_vertex: int = 10736
    palate_seam_start_vertex: int = 5726
    lip_extra_upper_indices: tuple[int, ...] = (6, 24)
    lip_pressed_row: int = 3

    def validate(self) -> None:
        for field_name in (
            "eye_socket_start_vertex",
            "lip_start_vertex",
            "lip_end_vertex",
            "palate_seam_start_vertex",
        ):
            _require(getattr(self, field_name) >= 0, f"landmarks.{field_name} must be non-negative")
        _require(self.lip_start_vertex != self.lip_end_vertex, "lip start and end vertices must differ")
        _require(self.lip_pressed_row >= 1, "landmarks.lip_pressed_row must be >= 1")


@dataclass(frozen=True, slots=True)
class OralUvConfig:
    lining_rect: tuple[float, float, float, float] = (0.866, 0.0, 1.0, 0.063)
    center: tuple[float, float] = (0.927, 0.034)
    wet_radii: tuple[float, float] = (0.036, 0.012)
    corner_radius_m: float = 0.014

    def validate(self) -> None:
        u0, v0, u1, v1 = self.lining_rect
        _require(0.0 <= u0 < u1 <= 1.0 and 0.0 <= v0 < v1 <= 1.0, "oral_uv.lining_rect out of [0, 1]")
        _require(self.wet_radii[0] > 0 and self.wet_radii[1] > 0, "oral_uv.wet_radii must be positive")
        _require(self.corner_radius_m > 0, "oral_uv.corner_radius_m must be positive")


@dataclass(frozen=True, slots=True)
class LipSealConfig:
    gape_mm: float = 22.90
    seal_slope: float = 0.125

    def validate(self) -> None:
        _require(self.gape_mm > 0, "lip_seal.gape_mm must be positive")
        _require(self.seal_slope >= 0, "lip_seal.seal_slope must be non-negative")


_DEFAULT_APERTURES_LEFT: tuple[tuple[float, float, float], ...] = (
    (447.0, 455.0, 455.0),
    (454.0, 447.0, 455.0),
    (465.0, 438.0, 454.5),
    (478.0, 429.0, 456.0),
    (492.0, 424.0, 458.0),
    (507.0, 422.0, 458.5),
    (521.0, 422.5, 458.0),
    (536.0, 426.0, 455.0),
    (549.0, 432.0, 449.0),
    (556.0, 436.0, 444.0),
    (559.3, 438.8, 438.8),
)

_DEFAULT_APERTURES_RIGHT: tuple[tuple[float, float, float], ...] = (
    (313.5, 455.5, 455.5),
    (306.0, 448.0, 455.5),
    (295.0, 438.0, 454.9),
    (282.0, 429.0, 456.0),
    (268.0, 424.0, 457.7),
    (254.0, 422.0, 458.4),
    (239.0, 423.0, 457.8),
    (225.0, 426.0, 455.0),
    (212.0, 432.0, 449.0),
    (205.0, 435.5, 443.5),
    (201.7, 438.2, 438.2),
)

_DEFAULT_LID_STATIONS_RAW: tuple[float, ...] = (
    0.0,
    2.6,
    6.2,
    11.5,
    17.8,
    23.7,
    30.0,
    37.5,
    45.25,
    54.70,
    64.75,
    74.56,
    83.33,
    91.33,
    98.10,
    102.39,
    105.42,
    107.66,
    109.48,
    111.30,
    113.0,
)

_DEFAULT_LID_ACTIONS: tuple[
    tuple[str, tuple[float, float] | None, float, tuple[float, float] | None], ...
] = (
    ("eyeBlink", None, 0.0, (0.945, 0.30)),
    ("eyeLookUp", (2.60, 0.75), 0.0, (0.11, 0.0)),
    ("eyeLookDown", (-4.10, -2.95), 0.0, (0.39, 0.0)),
    ("eyeWide", (3.10, -0.25), 0.0, (0.095, 0.0)),
    ("eyeSquint", (-0.72, 2.20), 0.0, None),
    ("eyeLookIn", (0.53, 0.0), -0.82, None),
    ("eyeLookOut", (0.0, 0.0), 0.82, None),
)


@dataclass(frozen=True, slots=True)
class EyeCalibrationConfig:
    iris_uv_center: tuple[float, float] = (0.5, 0.5)
    iris_uv_radius: float = 0.355
    iris_mm: float = 5.55
    globe_mm: float = 11.85
    cornea_mm: float = 8.05
    dome_mm: float = 1.08
    pigment_inset_mm: float = 0.40
    iris_apex_offset_mm: float = 0.47
    left_seed: int = 9007
    right_seed: int = 9137
    stroma_slate_rgb: tuple[float, float, float] = (121.0, 137.0, 146.0)
    stroma_gold_rgb: tuple[float, float, float] = (152.0, 134.0, 101.0)
    limbus_border_rgb: tuple[float, float, float] = (82.0, 96.0, 106.0)
    pupil_rgb: tuple[float, float, float] = (9.0, 13.0, 18.0)
    sclera_ivory_rgb: tuple[float, float, float] = (216.0, 209.0, 201.0)
    apertures_left: tuple[tuple[float, float, float], ...] = _DEFAULT_APERTURES_LEFT
    apertures_right: tuple[tuple[float, float, float], ...] = _DEFAULT_APERTURES_RIGHT
    lid_stations_raw: tuple[float, ...] = _DEFAULT_LID_STATIONS_RAW
    lid_stations_divisor: float = 113.0
    lid_actions: tuple[
        tuple[str, tuple[float, float] | None, float, tuple[float, float] | None], ...
    ] = _DEFAULT_LID_ACTIONS

    @property
    def apex_mm(self) -> float:
        return self.globe_mm + self.dome_mm

    @property
    def pigment_mm(self) -> float:
        return self.globe_mm - self.pigment_inset_mm

    @property
    def apertures(self) -> tuple[tuple[tuple[float, float, float], ...], tuple[tuple[float, float, float], ...]]:
        return (self.apertures_left, self.apertures_right)

    def validate(self) -> None:
        _require(0.0 < self.iris_uv_radius < 0.5, "eye_calibration.iris_uv_radius must be in (0, 0.5)")
        _require(self.globe_mm > self.iris_mm > 0, "eye_calibration.globe_mm must exceed iris_mm > 0")
        _require(self.cornea_mm > 0 and self.dome_mm > 0, "cornea_mm and dome_mm must be positive")
        _require(self.pigment_mm > self.iris_mm, "pigment_mm must exceed iris_mm")
        _require(self.lid_stations_divisor > 0, "lid_stations_divisor must be positive")
        _require(len(self.apertures_left) >= 3 and len(self.apertures_right) >= 3, "apertures need >= 3 knots")


_DEFAULT_HAIR_FRONT_POLYGON: tuple[tuple[int, int], ...] = (
    (158, 157),
    (226, 76),
    (289, 43),
    (365, 25),
    (463, 36),
    (539, 73),
    (605, 163),
    (538, 138),
    (474, 110),
    (302, 109),
    (219, 141),
)

_DEFAULT_HAIR_RIGHT_POLYGON: tuple[tuple[int, int], ...] = (
    (36, 327),
    (87, 213),
    (168, 133),
    (286, 74),
    (390, 34),
    (478, 50),
    (550, 103),
    (519, 130),
    (416, 157),
    (347, 236),
    (297, 347),
    (175, 369),
    (46, 425),
)

_DEFAULT_HAIR_STYLE_BOXES: tuple[tuple[int, int, int, int], ...] = (
    (463, 124, 669, 214),
    (140, 660, 256, 945),
    (903, 555, 956, 928),
    (148, 1105, 310, 1390),
    (853, 1046, 978, 1147),
)


@dataclass(frozen=True, slots=True)
class HairSamplingConfig:
    front_polygon: tuple[tuple[int, int], ...] = _DEFAULT_HAIR_FRONT_POLYGON
    right_polygon: tuple[tuple[int, int], ...] = _DEFAULT_HAIR_RIGHT_POLYGON
    style_boxes: tuple[tuple[int, int, int, int], ...] = _DEFAULT_HAIR_STYLE_BOXES
    quantiles: tuple[float, float, float] = (0.15, 0.50, 0.85)
    root_style_blend: float = 0.72
    ramp_lift: tuple[tuple[float, float, float], ...] = (
        (1.12, 1.12, 1.10),
        (1.28, 1.29, 1.29),
        (1.33, 1.36, 1.42),
    )

    def validate(self) -> None:
        _require(len(self.front_polygon) >= 3, "hair_sampling.front_polygon needs >= 3 points")
        _require(len(self.right_polygon) >= 3, "hair_sampling.right_polygon needs >= 3 points")
        _require(len(self.style_boxes) == 5, "hair_sampling.style_boxes must define 5 boxes")
        for i, box in enumerate(self.style_boxes):
            _require(box[0] < box[2] and box[1] < box[3], f"hair_sampling.style_boxes[{i}] invalid bounds")
        _require(0.0 <= self.root_style_blend <= 1.0, "hair_sampling.root_style_blend must be in [0, 1]")


_DEFAULT_HAIRLINE_AZ_EL: tuple[tuple[float, float], ...] = (
    (0.0, 36.7),
    (11.0, 36.6),
    (20.0, 37.2),
    (27.0, 37.4),
    (35.0, 36.4),
    (41.0, 34.8),
    (47.0, 32.8),
    (51.0, 30.7),
    (54.0, 28.1),
    (58.0, 24.2),
    (62.0, 20.0),
    (66.0, 14.5),
    (69.0, 9.3),
    (72.0, 1.5),
    (75.0, -8.3),
    (78.0, -11.1),
    (83.0, -9.6),
    (93.0, -4.9),
    (101.0, -0.9),
    (108.0, 0.1),
    (115.0, -11.5),
    (120.0, -22.0),
    (124.0, -30.0),
    (137.0, -43.0),
    (155.0, -49.0),
    (174.0, -51.3),
    (180.0, -51.6),
)

_DEFAULT_DRAPE_PATHS_MM: dict[str, tuple[tuple[float, float, float], ...]] = {
    "frontL": ((90.0, -27.0, -98.0), (100.0, -123.0, -33.0), (102.0, -221.0, 10.0)),
    "frontR": ((-75.0, -22.0, 5.0), (-78.0, -139.0, 19.0), (-80.0, -293.0, 48.0)),
    "shoulderL": ((97.0, -30.0, -91.0), (97.0, -142.0, -164.0), (94.0, -258.0, -184.0)),
    "shoulderR": ((-98.0, -30.0, -99.0), (-97.0, -142.0, -164.0), (-91.0, -270.0, -184.0)),
    "rearL": ((62.0, -44.0, -153.0), (63.0, -158.0, -182.0), (57.0, -311.0, -199.0)),
    "rearCenter": ((0.0, -42.0, -175.0), (0.0, -161.0, -192.0), (0.0, -342.0, -205.0)),
    "rearR": ((-62.0, -44.0, -153.0), (-63.0, -158.0, -182.0), (-57.0, -311.0, -199.0)),
}


@dataclass(frozen=True, slots=True)
class HairGroomConfig:
    skull_center_m: tuple[float, float, float] = (0.0, 0.009, -0.062)
    hairline_az_el: tuple[tuple[float, float], ...] = _DEFAULT_HAIRLINE_AZ_EL
    guide_seed: int = 67712
    micro_strand_seed: int = 5017
    drape_paths_mm: dict[str, tuple[tuple[float, float, float], ...]] = field(
        default_factory=lambda: dict(_DEFAULT_DRAPE_PATHS_MM)
    )

    def validate(self) -> None:
        _require(len(self.hairline_az_el) >= 3, "hair_groom.hairline_az_el needs >= 3 points")
        _require(len(self.drape_paths_mm) >= 1, "hair_groom.drape_paths_mm must be non-empty")
        for name, pts in self.drape_paths_mm.items():
            _require(len(pts) == 3, f"hair_groom.drape_paths_mm.{name} must have 3 joint waypoints")


@dataclass(frozen=True, slots=True)
class SkinProjectionConfig:
    front_eye_ellipses: tuple[tuple[int, int, int, int, int], ...] = (
        (252, 438, 69, 38, 3),
        (508, 438, 69, 38, -3),
    )
    side_eye_ellipse: tuple[int, int, int, int, int] = (540, 439, 77, 37, -5)
    front_hairline_x: tuple[float, ...] = (
        0.0,
        108.0,
        138.0,
        156.0,
        180.0,
        204.0,
        246.0,
        280.0,
        330.0,
        380.0,
        427.0,
        464.0,
        520.0,
        553.0,
        580.0,
        601.0,
        624.0,
        650.0,
        768.0,
    )
    front_hairline_y: tuple[float, ...] = (
        402.0,
        393.0,
        346.0,
        300.0,
        218.0,
        191.0,
        156.0,
        140.0,
        130.0,
        126.0,
        122.0,
        136.0,
        165.0,
        191.0,
        216.0,
        270.0,
        354.0,
        390.0,
        398.0,
    )
    side_hairline_y: tuple[float, ...] = (
        100.0,
        150.0,
        175.0,
        210.0,
        240.0,
        310.0,
        357.0,
        399.0,
        443.0,
        505.0,
        585.0,
        660.0,
        720.0,
        800.0,
        880.0,
        950.0,
        1000.0,
        1024.0,
    )
    side_hairline_x: tuple[float, ...] = (
        642.0,
        488.0,
        427.0,
        388.0,
        360.0,
        353.0,
        331.0,
        305.0,
        295.0,
        215.0,
        183.0,
        166.0,
        144.0,
        115.0,
        104.0,
        87.0,
        194.0,
        228.0,
    )
    side_ear_ellipse: tuple[float, float, float, float] = (215.0, 502.0, 102.0, 122.0)
    nape_base_srgb: tuple[float, float, float] = (183.0, 151.0, 132.0)
    clean_fill_base_srgb: tuple[float, float, float] = (209.0, 173.0, 151.0)
    pad_albedo_srgb: tuple[float, float, float] = (210.0, 175.0, 155.0)
    pore_seed: int = 9474

    def validate(self) -> None:
        _require(len(self.front_eye_ellipses) == 2, "skin_projection.front_eye_ellipses must have 2 entries")
        _require(
            len(self.front_hairline_x) == len(self.front_hairline_y) >= 2,
            "skin_projection front hairline x/y lengths must match",
        )
        _require(
            len(self.side_hairline_x) == len(self.side_hairline_y) >= 2,
            "skin_projection side hairline x/y lengths must match",
        )
        _require(self.side_ear_ellipse[2] > 0 and self.side_ear_ellipse[3] > 0, "side_ear_ellipse radii > 0")


@dataclass(frozen=True, slots=True)
class FaceGeometryConfig:
    skin_vertices: int = 3824
    brow_left_knots_px: tuple[tuple[float, float], ...] = (
        (434.0, 396.0),
        (454.0, 389.0),
        (478.0, 377.0),
        (506.0, 368.0),
        (531.0, 363.0),
        (551.0, 364.0),
        (570.0, 370.0),
        (588.0, 381.0),
    )
    brow_right_mirror_x: float = 760.0
    brow_right_dy_px: tuple[float, ...] = (1.0, -1.0, -2.0, 0.0, 1.0, 1.0, 0.0, 1.0)
    fiber_srgb: dict[str, tuple[int, int, int]] = field(
        default_factory=lambda: {
            "Eyelash_Upper": (20, 14, 12),
            "Eyelash_Lower": (36, 26, 23),
            "Eyebrow": (102, 86, 72),
        }
    )
    fiber_roughness: dict[str, float] = field(
        default_factory=lambda: {
            "Eyelash_Upper": 0.79,
            "Eyelash_Lower": 0.76,
            "Eyebrow": 0.71,
        }
    )
    conjunctiva_color: tuple[float, float, float, float] = (0.647, 0.545, 0.511, 1.0)
    conjunctiva_roughness: float = 0.45
    crepe_roughness: float = 0.52
    crepe_normal_scale: float = 0.57
    crepe_base_srgb: tuple[float, float, float] = (202.0, 194.0, 184.0)

    def validate(self) -> None:
        _require(0 < self.skin_vertices <= 7000, "face_geometry.skin_vertices must be in (0, 7000]")
        _require(
            len(self.brow_left_knots_px) == len(self.brow_right_dy_px) >= 4,
            "brow_left_knots_px and brow_right_dy_px must have matching lengths >= 4",
        )
        _require(
            set(self.fiber_srgb) == {"Eyelash_Upper", "Eyelash_Lower", "Eyebrow"},
            "face_geometry.fiber_srgb must define Eyelash_Upper, Eyelash_Lower, Eyebrow",
        )
        _require(
            set(self.fiber_roughness) == {"Eyelash_Upper", "Eyelash_Lower", "Eyebrow"},
            "face_geometry.fiber_roughness must define Eyelash_Upper, Eyelash_Lower, Eyebrow",
        )


@dataclass(frozen=True, slots=True)
class FramingConfig:
    bust_center_y: float = 1.494
    default_camera_dist_m: float = 1.212
    camera_fov_deg: float = 22.5
    supports_cat_extras: bool = False

    def validate(self) -> None:
        _require(self.default_camera_dist_m > 0, "framing.default_camera_dist_m must be positive")
        _require(10.0 <= self.camera_fov_deg <= 120.0, "framing.camera_fov_deg must be in [10, 120]")


@dataclass(frozen=True, slots=True)
class MaterialsConfig:
    skin_shader: str = "realistic-skin"
    eye_shader: str = "realistic-eye"
    hair_shader: str = "avatar-hair"
    default_hair_alpha_mode: str = "mask"

    def to_manifest_dict(self) -> dict[str, str]:
        return {
            "skinShader": self.skin_shader,
            "eyeShader": self.eye_shader,
            "hairShader": self.hair_shader,
            "defaultHairAlphaMode": self.default_hair_alpha_mode,
        }

    def validate(self) -> None:
        _require(self.skin_shader in ("avatar", "realistic-skin", "pbr"), "invalid materials.skin_shader")
        _require(self.eye_shader in ("avatar", "realistic-eye", "pbr"), "invalid materials.eye_shader")
        _require(self.hair_shader in ("avatar-hair", "pbr"), "invalid materials.hair_shader")
        _require(
            self.default_hair_alpha_mode in ("mask", "alphaHash", "opaque"),
            "invalid materials.default_hair_alpha_mode",
        )


@dataclass(frozen=True, slots=True)
class MicroStrandColorsConfig:
    upper_lash_hex: str = "#140e0c"
    lower_lash_hex: str = "#221915"
    brow_hex: str = "#68594b"
    hairline_hex: str = "#bc9466"
    flyaway_hex: str = "#d7b788"
    transmitted_tint: tuple[float, float, float] = (1.25, 0.83, 0.53)

    def to_runtime_dict(self) -> dict[str, Any]:
        return {
            "upperLashHex": self.upper_lash_hex,
            "lowerLashHex": self.lower_lash_hex,
            "browHex": self.brow_hex,
            "hairlineHex": self.hairline_hex,
            "flyawayHex": self.flyaway_hex,
            "transmittedTint": list(self.transmitted_tint),
        }

    def validate(self) -> None:
        for name in ("upperLashHex", "lowerLashHex", "browHex", "hairlineHex", "flyawayHex"):
            _check_hex(self.to_runtime_dict()[name], f"appearance.microStrandColors.{name}")
        _require(
            len(self.transmitted_tint) == 3 and all(v >= 0.0 for v in self.transmitted_tint),
            "appearance.microStrandColors.transmittedTint must be 3 non-negative finite numbers",
        )


@dataclass(frozen=True, slots=True)
class EyePaletteConfig:
    iris_tint_hex: str = "#ffffff"
    sclera_tint_hex: str = "#ebe0d6"
    limbal_darken: float = 0.38
    iris_sss_strength: float = 0.48
    iris_caustic_tint: tuple[float, float, float] = (1.16, 1.01, 0.84)
    pupil_scale: float = 1.08
    sclera_roughness: float = 0.16
    iris_roughness: float = 0.44
    upper_lid_shadow: float = 0.78
    lower_lid_shadow: float = 0.24
    cornea_roughness: float = 0.018
    cornea_specular_intensity: float = 1.0
    cornea_ior: float = 1.376
    tear_line_roughness: float = 0.025
    tear_line_specular_intensity: float = 1.15
    tear_line_meniscus_strength: float = 0.65
    caruncle_hex: str = "#ba746f"
    conjunctiva_ivory_hex: str = "#c3a89c"
    conjunctiva_recess_hex: str = "#b8857d"

    def to_runtime_dict(self) -> dict[str, Any]:
        return {
            "irisTintHex": self.iris_tint_hex,
            "scleraTintHex": self.sclera_tint_hex,
            "limbalDarken": self.limbal_darken,
            "irisSssStrength": self.iris_sss_strength,
            "irisCausticTint": list(self.iris_caustic_tint),
            "pupilScale": self.pupil_scale,
            "scleraRoughness": self.sclera_roughness,
            "irisRoughness": self.iris_roughness,
            "upperLidShadow": self.upper_lid_shadow,
            "lowerLidShadow": self.lower_lid_shadow,
            "corneaRoughness": self.cornea_roughness,
            "corneaSpecularIntensity": self.cornea_specular_intensity,
            "corneaIor": self.cornea_ior,
            "tearLineRoughness": self.tear_line_roughness,
            "tearLineSpecularIntensity": self.tear_line_specular_intensity,
            "tearLineMeniscusStrength": self.tear_line_meniscus_strength,
            "caruncleHex": self.caruncle_hex,
            "conjunctivaIvoryHex": self.conjunctiva_ivory_hex,
            "conjunctivaRecessHex": self.conjunctiva_recess_hex,
        }

    def validate(self) -> None:
        runtime = self.to_runtime_dict()
        for name in (
            "irisTintHex",
            "scleraTintHex",
            "caruncleHex",
            "conjunctivaIvoryHex",
            "conjunctivaRecessHex",
        ):
            _check_hex(runtime[name], f"appearance.eyePalette.{name}")
        _require(0.0 <= self.limbal_darken <= 1.0, "eyePalette.limbalDarken out of [0, 1]")
        _require(0.0 <= self.iris_sss_strength <= 1.0, "eyePalette.irisSssStrength out of [0, 1]")
        _require(0.65 <= self.pupil_scale <= 1.45, "eyePalette.pupilScale out of [0.65, 1.45]")
        _require(1.0 <= self.cornea_ior <= 2.5, "eyePalette.corneaIor out of [1.0, 2.5]")
        _require(
            len(self.iris_caustic_tint) == 3 and all(v >= 0.0 for v in self.iris_caustic_tint),
            "eyePalette.irisCausticTint must be 3 non-negative finite numbers",
        )


@dataclass(frozen=True, slots=True)
class SpeechApertureConfig:
    lower_ratio: float = 0.37
    upper_ratio: float = 0.37
    funnel_ratio: float = 0.45
    soft_knee: float = 0.46
    max_aperture: float = 0.55
    max_jaw: float = 0.45
    max_funnel: float = 0.38
    max_pucker: float = 0.50

    def to_runtime_dict(self) -> dict[str, float]:
        return {
            "lowerRatio": self.lower_ratio,
            "upperRatio": self.upper_ratio,
            "funnelRatio": self.funnel_ratio,
            "softKnee": self.soft_knee,
            "maxAperture": self.max_aperture,
            "maxJaw": self.max_jaw,
            "maxFunnel": self.max_funnel,
            "maxPucker": self.max_pucker,
        }

    def validate(self) -> None:
        for key in ("lower_ratio", "upper_ratio", "funnel_ratio"):
            val = getattr(self, key)
            _require(0.0 <= val <= 2.0, f"speechCalibration.aperture.{key} out of [0, 2]")
        for key in ("soft_knee", "max_aperture", "max_jaw", "max_funnel", "max_pucker"):
            val = getattr(self, key)
            _require(0.0 < val <= 1.0, f"speechCalibration.aperture.{key} out of (0, 1]")
        _require(self.soft_knee <= self.max_aperture, "speechCalibration softKnee must be <= maxAperture")


@dataclass(frozen=True, slots=True)
class SpeechLamGainsConfig:
    jaw_open: float = 2.75
    lower: float = 0.34
    upper: float = 0.68
    mouth_pucker: float = 4.10
    mouth_funnel: float = 3.60
    mouth_close: float = 1.20
    mouth_shrug_upper: float = 0.50

    def to_runtime_dict(self) -> dict[str, float]:
        return {
            "jawOpen": self.jaw_open,
            "lower": self.lower,
            "upper": self.upper,
            "mouthPucker": self.mouth_pucker,
            "mouthFunnel": self.mouth_funnel,
            "mouthClose": self.mouth_close,
            "mouthShrugUpper": self.mouth_shrug_upper,
        }

    def validate(self) -> None:
        for name, val in self.to_runtime_dict().items():
            _require(0.0 < val <= 10.0, f"speechCalibration.lamGains.{name} out of (0, 10]")


@dataclass(frozen=True, slots=True)
class SpeechCalibrationConfig:
    profile: str = "realistic-female/lam-int8"
    archetype: str = "realistic"
    aperture: SpeechApertureConfig = field(default_factory=SpeechApertureConfig)
    lam_gains: SpeechLamGainsConfig | None = field(default_factory=SpeechLamGainsConfig)

    def to_runtime_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "profile": self.profile,
            "archetype": self.archetype,
            "aperture": self.aperture.to_runtime_dict(),
        }
        if self.lam_gains is not None:
            out["gains"] = self.lam_gains.to_runtime_dict()
        return out

    def validate(self) -> None:
        _require(bool(self.profile), "speechCalibration.profile must be non-empty")
        _require(self.archetype in ("realistic", "stylized"), "invalid speechCalibration.archetype")
        self.aperture.validate()
        if self.lam_gains is not None:
            self.lam_gains.validate()


@dataclass(frozen=True, slots=True)
class AppearanceConfig:
    subject_config_path: str = "subject.toml"
    micro_strand_colors: MicroStrandColorsConfig = field(default_factory=MicroStrandColorsConfig)
    eye_palette: EyePaletteConfig = field(default_factory=EyePaletteConfig)
    speech_calibration: SpeechCalibrationConfig = field(default_factory=SpeechCalibrationConfig)
    lip_wet_strength: float = 0.14
    lip_wet_roughness: float = 0.36
    hair_tint_hex: str | None = None

    def to_runtime_dict(self) -> dict[str, Any]:
        """Runtime payload embedded as GLB root/scene extras.portraitAppearance."""
        out: dict[str, Any] = {
            "microStrandColors": self.micro_strand_colors.to_runtime_dict(),
            "eyePalette": self.eye_palette.to_runtime_dict(),
            "speechCalibration": self.speech_calibration.to_runtime_dict(),
            "lipWetStrength": self.lip_wet_strength,
            "lipWetRoughness": self.lip_wet_roughness,
        }
        if self.hair_tint_hex is not None:
            out["hairTintHex"] = self.hair_tint_hex
        return out

    def to_manifest_dict(self) -> dict[str, Any]:
        """Manifest appearance object conforming to contracts/tutor-bust.schema.json."""
        return {
            "subjectConfigPath": self.subject_config_path,
            **self.to_runtime_dict(),
        }

    def validate(self) -> None:
        _check_relative_toml_path(self.subject_config_path, "appearance.subjectConfigPath")
        self.micro_strand_colors.validate()
        self.eye_palette.validate()
        self.speech_calibration.validate()
        _require(0.0 <= self.lip_wet_strength <= 1.0, "appearance.lipWetStrength out of [0, 1]")
        _require(0.0 <= self.lip_wet_roughness <= 1.0, "appearance.lipWetRoughness out of [0, 1]")
        if self.hair_tint_hex is not None:
            _check_hex(self.hair_tint_hex, "appearance.hairTintHex")


@dataclass(frozen=True, slots=True)
class SubjectConfig:
    schema_version: str = SCHEMA_VERSION
    id: str = DEFAULT_SUBJECT_ID
    display_name: str = "Studio Tutor"
    style: str = "realistic"
    glb_filename: str = "realistic_female.glb"
    eye_anchor: tuple[float, float, float] = (0.0, 1.585, 0.084)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    photo_rois: PhotoRoisConfig = field(default_factory=PhotoRoisConfig)
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
    landmarks: LandmarksConfig = field(default_factory=LandmarksConfig)
    oral_uv: OralUvConfig = field(default_factory=OralUvConfig)
    lip_seal: LipSealConfig = field(default_factory=LipSealConfig)
    eye_calibration: EyeCalibrationConfig = field(default_factory=EyeCalibrationConfig)
    hair_sampling: HairSamplingConfig = field(default_factory=HairSamplingConfig)
    hair_groom: HairGroomConfig = field(default_factory=HairGroomConfig)
    skin_projection: SkinProjectionConfig = field(default_factory=SkinProjectionConfig)
    face_geometry: FaceGeometryConfig = field(default_factory=FaceGeometryConfig)
    framing: FramingConfig = field(default_factory=FramingConfig)
    materials: MaterialsConfig = field(default_factory=MaterialsConfig)
    appearance: AppearanceConfig = field(default_factory=AppearanceConfig)

    def validate(self) -> None:
        _require(self.schema_version == SCHEMA_VERSION, f"Expected schema_version == {SCHEMA_VERSION!r}")
        _require(
            isinstance(self.id, str)
            and bool(_ASSET_ID_RE.fullmatch(self.id))
            and not self.id.endswith("-v1"),
            f"Invalid subject.id {self.id!r}",
        )
        _require(1 <= len(self.display_name) <= 64, "subject.display_name length must be 1..64")
        _require(self.style in ("realistic", "stylized"), f"Invalid subject.style {self.style!r}")
        _check_relative_filename(self.glb_filename, "subject.glb_filename")
        _require(self.glb_filename.endswith(".glb"), "subject.glb_filename must end with .glb")
        self.reference.validate()
        self.photo_rois.validate()
        self.registration.validate()
        self.landmarks.validate()
        self.oral_uv.validate()
        self.lip_seal.validate()
        self.eye_calibration.validate()
        self.hair_sampling.validate()
        self.hair_groom.validate()
        self.skin_projection.validate()
        self.face_geometry.validate()
        self.framing.validate()
        self.materials.validate()
        self.appearance.validate()


def resolve_subject_config_path(
    path: str | Path | None = None, *, subject_id: str = DEFAULT_SUBJECT_ID
) -> Path:
    """Resolve subject.toml via explicit path, GNM_SUBJECT_CONFIG, or assets-library default."""
    if path is not None:
        return Path(path).expanduser().resolve()
    env = (os.environ.get("GNM_SUBJECT_CONFIG") or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (ROOT / "assets-library" / "tutors" / subject_id / "subject.toml").resolve()


def _parse_lid_actions(
    raw_actions: Any, default: tuple[Any, ...]
) -> tuple[tuple[str, tuple[float, float] | None, float, tuple[float, float] | None], ...]:
    if raw_actions is None:
        return default
    _require(isinstance(raw_actions, list) and len(raw_actions) > 0, "eye_calibration.lid_actions must be list")
    parsed = []
    for i, item in enumerate(raw_actions):
        _require(isinstance(item, dict), f"eye_calibration.lid_actions[{i}] must be a table")
        action = str(item["action"])
        travel = (
            _as_float_tuple(item["travel_mm"], 2, f"lid_actions[{i}].travel_mm")
            if "travel_mm" in item
            else None
        )
        lateral = float(item.get("lateral_mm", 0.0))
        roll = (
            _as_float_tuple(item["roll_rad"], 2, f"lid_actions[{i}].roll_rad")
            if "roll_rad" in item
            else None
        )
        parsed.append((action, travel, lateral, roll))
    return tuple(parsed)


def parse_subject_dict(data: dict[str, Any]) -> SubjectConfig:
    """Construct and validate a SubjectConfig from a parsed TOML mapping."""
    defaults = SubjectConfig()
    subj = data.get("subject", {})
    ref = data.get("reference", {})
    rois = data.get("photo_rois", {})
    reg = data.get("registration", {})
    lm = data.get("landmarks", {})
    oral = data.get("oral_uv", {})
    lip = data.get("lip_seal", {})
    eye = data.get("eye_calibration", {})
    hs = data.get("hair_sampling", {})
    hg = data.get("hair_groom", {})
    skin = data.get("skin_projection", {})
    face = data.get("face_geometry", {})
    fram = data.get("framing", {})
    mat = data.get("materials", {})
    app = data.get("appearance", {})

    drape_raw = hg.get("drape_paths_mm")
    drape_paths = (
        {
            k: _as_point_list(v, 3, 3, f"hair_groom.drape_paths_mm.{k}")
            for k, v in drape_raw.items()
        }
        if isinstance(drape_raw, dict)
        else dict(defaults.hair_groom.drape_paths_mm)
    )

    fiber_srgb_raw = face.get("fiber_srgb")
    fiber_srgb = (
        {k: _as_int_tuple(v, 3, f"face_geometry.fiber_srgb.{k}") for k, v in fiber_srgb_raw.items()}
        if isinstance(fiber_srgb_raw, dict)
        else dict(defaults.face_geometry.fiber_srgb)
    )
    fiber_rough_raw = face.get("fiber_roughness")
    fiber_roughness = (
        {k: float(v) for k, v in fiber_rough_raw.items()}
        if isinstance(fiber_rough_raw, dict)
        else dict(defaults.face_geometry.fiber_roughness)
    )

    ms = app.get("microStrandColors", app.get("micro_strand_colors", {}))
    ep = app.get("eyePalette", app.get("eye_palette", {}))
    sc = app.get("speechCalibration", app.get("speech_calibration", {}))
    sc_ap = sc.get("aperture", {})
    sc_lg = sc.get("gains", sc.get("lamGains", sc.get("lam_gains")))

    def _pick(tbl: dict[str, Any], *keys: str, fallback: Any) -> Any:
        for key in keys:
            if key in tbl:
                return tbl[key]
        return fallback

    cfg = SubjectConfig(
        schema_version=str(data.get("schema_version", defaults.schema_version)),
        id=str(subj.get("id", defaults.id)),
        display_name=str(subj.get("display_name", defaults.display_name)),
        style=str(subj.get("style", defaults.style)),
        glb_filename=str(subj.get("glb_filename", defaults.glb_filename)),
        eye_anchor=_as_float_tuple(subj.get("eye_anchor", defaults.eye_anchor), 3, "subject.eye_anchor"),
        reference=ReferenceConfig(
            privacy_zone=str(ref.get("privacy_zone", defaults.reference.privacy_zone)),
            front_side_filename=str(ref.get("front_side_filename", defaults.reference.front_side_filename)),
            hair_style_filename=str(ref.get("hair_style_filename", defaults.reference.hair_style_filename)),
            image_size=_as_int_tuple(ref.get("image_size", defaults.reference.image_size), 2, "reference.image_size"),
            crop_width=int(ref.get("crop_width", defaults.reference.crop_width)),
            crop_offsets_x=_as_int_tuple(
                ref.get("crop_offsets_x", defaults.reference.crop_offsets_x), 2, "reference.crop_offsets_x"
            ),
        ),
        photo_rois=PhotoRoisConfig(
            front_box=_as_int_tuple(rois.get("front_box", defaults.photo_rois.front_box), 4, "photo_rois.front_box"),
            side_box=_as_int_tuple(rois.get("side_box", defaults.photo_rois.side_box), 4, "photo_rois.side_box"),
            focal_scale=float(rois.get("focal_scale", defaults.photo_rois.focal_scale)),
            gmr_rng_seed=int(rois.get("gmr_rng_seed", defaults.photo_rois.gmr_rng_seed)),
            front_outline_rows=_as_int_tuple(
                rois.get("front_outline_rows", defaults.photo_rois.front_outline_rows),
                3,
                "photo_rois.front_outline_rows",
            ),
            side_outline_row_spans=_as_int_point_list(
                rois.get("side_outline_row_spans", defaults.photo_rois.side_outline_row_spans),
                3,
                1,
                "photo_rois.side_outline_row_spans",
            ),
            side_chin_cols=_as_int_tuple(
                rois.get("side_chin_cols", defaults.photo_rois.side_chin_cols),
                3,
                "photo_rois.side_chin_cols",
            ),
        ),
        registration=RegistrationConfig(
            front_bind_xy=_as_float_tuple(
                reg.get("front_bind_xy", defaults.registration.front_bind_xy), 2, "registration.front_bind_xy"
            ),
            front_bind_scale=float(reg.get("front_bind_scale", defaults.registration.front_bind_scale)),
            profile_bind_x=float(reg.get("profile_bind_x", defaults.registration.profile_bind_x)),
            profile_pupil_x=float(reg.get("profile_pupil_x", defaults.registration.profile_pupil_x)),
            profile_apex_x=float(reg.get("profile_apex_x", defaults.registration.profile_apex_x)),
        ),
        landmarks=LandmarksConfig(
            eye_socket_start_vertex=int(
                lm.get("eye_socket_start_vertex", defaults.landmarks.eye_socket_start_vertex)
            ),
            lip_start_vertex=int(lm.get("lip_start_vertex", defaults.landmarks.lip_start_vertex)),
            lip_end_vertex=int(lm.get("lip_end_vertex", defaults.landmarks.lip_end_vertex)),
            palate_seam_start_vertex=int(
                lm.get("palate_seam_start_vertex", defaults.landmarks.palate_seam_start_vertex)
            ),
            lip_extra_upper_indices=tuple(
                int(v) for v in lm.get("lip_extra_upper_indices", defaults.landmarks.lip_extra_upper_indices)
            ),
            lip_pressed_row=int(lm.get("lip_pressed_row", defaults.landmarks.lip_pressed_row)),
        ),
        oral_uv=OralUvConfig(
            lining_rect=_as_float_tuple(
                oral.get("lining_rect", defaults.oral_uv.lining_rect), 4, "oral_uv.lining_rect"
            ),
            center=_as_float_tuple(oral.get("center", defaults.oral_uv.center), 2, "oral_uv.center"),
            wet_radii=_as_float_tuple(oral.get("wet_radii", defaults.oral_uv.wet_radii), 2, "oral_uv.wet_radii"),
            corner_radius_m=float(oral.get("corner_radius_m", defaults.oral_uv.corner_radius_m)),
        ),
        lip_seal=LipSealConfig(
            gape_mm=float(lip.get("gape_mm", defaults.lip_seal.gape_mm)),
            seal_slope=float(lip.get("seal_slope", defaults.lip_seal.seal_slope)),
        ),
        eye_calibration=EyeCalibrationConfig(
            iris_uv_center=_as_float_tuple(
                eye.get("iris_uv_center", defaults.eye_calibration.iris_uv_center),
                2,
                "eye_calibration.iris_uv_center",
            ),
            iris_uv_radius=float(eye.get("iris_uv_radius", defaults.eye_calibration.iris_uv_radius)),
            iris_mm=float(eye.get("iris_mm", defaults.eye_calibration.iris_mm)),
            globe_mm=float(eye.get("globe_mm", defaults.eye_calibration.globe_mm)),
            cornea_mm=float(eye.get("cornea_mm", defaults.eye_calibration.cornea_mm)),
            dome_mm=float(eye.get("dome_mm", defaults.eye_calibration.dome_mm)),
            pigment_inset_mm=float(eye.get("pigment_inset_mm", defaults.eye_calibration.pigment_inset_mm)),
            iris_apex_offset_mm=float(
                eye.get("iris_apex_offset_mm", defaults.eye_calibration.iris_apex_offset_mm)
            ),
            left_seed=int(eye.get("left_seed", defaults.eye_calibration.left_seed)),
            right_seed=int(eye.get("right_seed", defaults.eye_calibration.right_seed)),
            stroma_slate_rgb=_as_float_tuple(
                eye.get("stroma_slate_rgb", defaults.eye_calibration.stroma_slate_rgb),
                3,
                "eye_calibration.stroma_slate_rgb",
            ),
            stroma_gold_rgb=_as_float_tuple(
                eye.get("stroma_gold_rgb", defaults.eye_calibration.stroma_gold_rgb),
                3,
                "eye_calibration.stroma_gold_rgb",
            ),
            limbus_border_rgb=_as_float_tuple(
                eye.get("limbus_border_rgb", defaults.eye_calibration.limbus_border_rgb),
                3,
                "eye_calibration.limbus_border_rgb",
            ),
            pupil_rgb=_as_float_tuple(
                eye.get("pupil_rgb", defaults.eye_calibration.pupil_rgb), 3, "eye_calibration.pupil_rgb"
            ),
            sclera_ivory_rgb=_as_float_tuple(
                eye.get("sclera_ivory_rgb", defaults.eye_calibration.sclera_ivory_rgb),
                3,
                "eye_calibration.sclera_ivory_rgb",
            ),
            apertures_left=_as_point_list(
                eye.get("apertures_left", defaults.eye_calibration.apertures_left),
                3,
                3,
                "eye_calibration.apertures_left",
            ),
            apertures_right=_as_point_list(
                eye.get("apertures_right", defaults.eye_calibration.apertures_right),
                3,
                3,
                "eye_calibration.apertures_right",
            ),
            lid_stations_raw=tuple(
                float(v) for v in eye.get("lid_stations_raw", defaults.eye_calibration.lid_stations_raw)
            ),
            lid_stations_divisor=float(
                eye.get("lid_stations_divisor", defaults.eye_calibration.lid_stations_divisor)
            ),
            lid_actions=_parse_lid_actions(eye.get("lid_actions"), defaults.eye_calibration.lid_actions),
        ),
        hair_sampling=HairSamplingConfig(
            front_polygon=_as_int_point_list(
                hs.get("front_polygon", defaults.hair_sampling.front_polygon),
                2,
                3,
                "hair_sampling.front_polygon",
            ),
            right_polygon=_as_int_point_list(
                hs.get("right_polygon", defaults.hair_sampling.right_polygon),
                2,
                3,
                "hair_sampling.right_polygon",
            ),
            style_boxes=_as_int_point_list(
                hs.get("style_boxes", defaults.hair_sampling.style_boxes),
                4,
                5,
                "hair_sampling.style_boxes",
            ),
            quantiles=_as_float_tuple(
                hs.get("quantiles", defaults.hair_sampling.quantiles), 3, "hair_sampling.quantiles"
            ),
            root_style_blend=float(hs.get("root_style_blend", defaults.hair_sampling.root_style_blend)),
            ramp_lift=_as_point_list(
                hs.get("ramp_lift", defaults.hair_sampling.ramp_lift), 3, 3, "hair_sampling.ramp_lift"
            ),
        ),
        hair_groom=HairGroomConfig(
            skull_center_m=_as_float_tuple(
                hg.get("skull_center_m", defaults.hair_groom.skull_center_m), 3, "hair_groom.skull_center_m"
            ),
            hairline_az_el=_as_point_list(
                hg.get("hairline_az_el", defaults.hair_groom.hairline_az_el), 2, 3, "hair_groom.hairline_az_el"
            ),
            guide_seed=int(hg.get("guide_seed", defaults.hair_groom.guide_seed)),
            micro_strand_seed=int(hg.get("micro_strand_seed", defaults.hair_groom.micro_strand_seed)),
            drape_paths_mm=drape_paths,
        ),
        skin_projection=SkinProjectionConfig(
            front_eye_ellipses=_as_int_point_list(
                skin.get("front_eye_ellipses", defaults.skin_projection.front_eye_ellipses),
                5,
                2,
                "skin_projection.front_eye_ellipses",
            ),
            side_eye_ellipse=_as_int_tuple(
                skin.get("side_eye_ellipse", defaults.skin_projection.side_eye_ellipse),
                5,
                "skin_projection.side_eye_ellipse",
            ),
            front_hairline_x=tuple(
                float(v) for v in skin.get("front_hairline_x", defaults.skin_projection.front_hairline_x)
            ),
            front_hairline_y=tuple(
                float(v) for v in skin.get("front_hairline_y", defaults.skin_projection.front_hairline_y)
            ),
            side_hairline_y=tuple(
                float(v) for v in skin.get("side_hairline_y", defaults.skin_projection.side_hairline_y)
            ),
            side_hairline_x=tuple(
                float(v) for v in skin.get("side_hairline_x", defaults.skin_projection.side_hairline_x)
            ),
            side_ear_ellipse=_as_float_tuple(
                skin.get("side_ear_ellipse", defaults.skin_projection.side_ear_ellipse),
                4,
                "skin_projection.side_ear_ellipse",
            ),
            nape_base_srgb=_as_float_tuple(
                skin.get("nape_base_srgb", defaults.skin_projection.nape_base_srgb),
                3,
                "skin_projection.nape_base_srgb",
            ),
            clean_fill_base_srgb=_as_float_tuple(
                skin.get("clean_fill_base_srgb", defaults.skin_projection.clean_fill_base_srgb),
                3,
                "skin_projection.clean_fill_base_srgb",
            ),
            pad_albedo_srgb=_as_float_tuple(
                skin.get("pad_albedo_srgb", defaults.skin_projection.pad_albedo_srgb),
                3,
                "skin_projection.pad_albedo_srgb",
            ),
            pore_seed=int(skin.get("pore_seed", defaults.skin_projection.pore_seed)),
        ),
        face_geometry=FaceGeometryConfig(
            skin_vertices=int(face.get("skin_vertices", defaults.face_geometry.skin_vertices)),
            brow_left_knots_px=_as_point_list(
                face.get("brow_left_knots_px", defaults.face_geometry.brow_left_knots_px),
                2,
                4,
                "face_geometry.brow_left_knots_px",
            ),
            brow_right_mirror_x=float(
                face.get("brow_right_mirror_x", defaults.face_geometry.brow_right_mirror_x)
            ),
            brow_right_dy_px=tuple(
                float(v) for v in face.get("brow_right_dy_px", defaults.face_geometry.brow_right_dy_px)
            ),
            fiber_srgb=fiber_srgb,
            fiber_roughness=fiber_roughness,
            conjunctiva_color=_as_float_tuple(
                face.get("conjunctiva_color", defaults.face_geometry.conjunctiva_color),
                4,
                "face_geometry.conjunctiva_color",
            ),
            conjunctiva_roughness=float(
                face.get("conjunctiva_roughness", defaults.face_geometry.conjunctiva_roughness)
            ),
            crepe_roughness=float(face.get("crepe_roughness", defaults.face_geometry.crepe_roughness)),
            crepe_normal_scale=float(face.get("crepe_normal_scale", defaults.face_geometry.crepe_normal_scale)),
            crepe_base_srgb=_as_float_tuple(
                face.get("crepe_base_srgb", defaults.face_geometry.crepe_base_srgb),
                3,
                "face_geometry.crepe_base_srgb",
            ),
        ),
        framing=FramingConfig(
            bust_center_y=float(fram.get("bust_center_y", defaults.framing.bust_center_y)),
            default_camera_dist_m=float(
                fram.get("default_camera_dist_m", defaults.framing.default_camera_dist_m)
            ),
            camera_fov_deg=float(fram.get("camera_fov_deg", defaults.framing.camera_fov_deg)),
            supports_cat_extras=bool(fram.get("supports_cat_extras", defaults.framing.supports_cat_extras)),
        ),
        materials=MaterialsConfig(
            skin_shader=str(mat.get("skin_shader", defaults.materials.skin_shader)),
            eye_shader=str(mat.get("eye_shader", defaults.materials.eye_shader)),
            hair_shader=str(mat.get("hair_shader", defaults.materials.hair_shader)),
            default_hair_alpha_mode=str(
                mat.get("default_hair_alpha_mode", defaults.materials.default_hair_alpha_mode)
            ),
        ),
        appearance=AppearanceConfig(
            subject_config_path=str(
                _pick(
                    app,
                    "subjectConfigPath",
                    "subject_config_path",
                    fallback=defaults.appearance.subject_config_path,
                )
            ),
            lip_wet_strength=float(
                _pick(
                    app,
                    "lipWetStrength",
                    "lip_wet_strength",
                    fallback=defaults.appearance.lip_wet_strength,
                )
            ),
            lip_wet_roughness=float(
                _pick(
                    app,
                    "lipWetRoughness",
                    "lip_wet_roughness",
                    fallback=defaults.appearance.lip_wet_roughness,
                )
            ),
            hair_tint_hex=(
                _check_hex(raw_hair_tint, "appearance.hairTintHex")
                if (raw_hair_tint := _pick(app, "hairTintHex", "hair_tint_hex", fallback=None)) is not None
                else None
            ),
            micro_strand_colors=MicroStrandColorsConfig(
                upper_lash_hex=_check_hex(
                    _pick(
                        ms,
                        "upperLashHex",
                        "upperLash",
                        "upper_lash_hex",
                        "upper_lash",
                        fallback=defaults.appearance.micro_strand_colors.upper_lash_hex,
                    ),
                    "microStrandColors.upperLashHex",
                ),
                lower_lash_hex=_check_hex(
                    _pick(
                        ms,
                        "lowerLashHex",
                        "lowerLash",
                        "lower_lash_hex",
                        "lower_lash",
                        fallback=defaults.appearance.micro_strand_colors.lower_lash_hex,
                    ),
                    "microStrandColors.lowerLashHex",
                ),
                brow_hex=_check_hex(
                    _pick(
                        ms,
                        "browHex",
                        "eyebrow",
                        "brow_hex",
                        fallback=defaults.appearance.micro_strand_colors.brow_hex,
                    ),
                    "microStrandColors.browHex",
                ),
                hairline_hex=_check_hex(
                    _pick(
                        ms,
                        "hairlineHex",
                        "hairline",
                        "hairline_hex",
                        fallback=defaults.appearance.micro_strand_colors.hairline_hex,
                    ),
                    "microStrandColors.hairlineHex",
                ),
                flyaway_hex=_check_hex(
                    _pick(
                        ms,
                        "flyawayHex",
                        "flyaway",
                        "flyaway_hex",
                        fallback=defaults.appearance.micro_strand_colors.flyaway_hex,
                    ),
                    "microStrandColors.flyawayHex",
                ),
                transmitted_tint=_as_float_tuple(
                    _pick(
                        ms,
                        "transmittedTint",
                        "transmitted_tint",
                        fallback=defaults.appearance.micro_strand_colors.transmitted_tint,
                    ),
                    3,
                    "microStrandColors.transmittedTint",
                ),
            ),
            eye_palette=EyePaletteConfig(
                iris_tint_hex=_check_hex(
                    _pick(
                        ep,
                        "irisTintHex",
                        "iris_tint_hex",
                        fallback=defaults.appearance.eye_palette.iris_tint_hex,
                    ),
                    "eyePalette.irisTintHex",
                ),
                sclera_tint_hex=_check_hex(
                    _pick(
                        ep,
                        "scleraTintHex",
                        "scleraTint",
                        "sclera_tint_hex",
                        "sclera_tint",
                        fallback=defaults.appearance.eye_palette.sclera_tint_hex,
                    ),
                    "eyePalette.scleraTintHex",
                ),
                limbal_darken=float(
                    _pick(
                        ep,
                        "limbalDarken",
                        "limbal_darken",
                        fallback=defaults.appearance.eye_palette.limbal_darken,
                    )
                ),
                iris_sss_strength=float(
                    _pick(
                        ep,
                        "irisSssStrength",
                        "iris_sss_strength",
                        fallback=defaults.appearance.eye_palette.iris_sss_strength,
                    )
                ),
                iris_caustic_tint=_as_float_tuple(
                    _pick(
                        ep,
                        "irisCausticTint",
                        "iris_caustic_tint",
                        fallback=defaults.appearance.eye_palette.iris_caustic_tint,
                    ),
                    3,
                    "eyePalette.irisCausticTint",
                ),
                pupil_scale=float(
                    _pick(
                        ep,
                        "pupilScale",
                        "pupil_scale",
                        fallback=defaults.appearance.eye_palette.pupil_scale,
                    )
                ),
                sclera_roughness=float(
                    _pick(
                        ep,
                        "scleraRoughness",
                        "sclera_roughness",
                        fallback=defaults.appearance.eye_palette.sclera_roughness,
                    )
                ),
                iris_roughness=float(
                    _pick(
                        ep,
                        "irisRoughness",
                        "iris_roughness",
                        fallback=defaults.appearance.eye_palette.iris_roughness,
                    )
                ),
                upper_lid_shadow=float(
                    _pick(
                        ep,
                        "upperLidShadow",
                        "upper_lid_shadow",
                        fallback=defaults.appearance.eye_palette.upper_lid_shadow,
                    )
                ),
                lower_lid_shadow=float(
                    _pick(
                        ep,
                        "lowerLidShadow",
                        "lower_lid_shadow",
                        fallback=defaults.appearance.eye_palette.lower_lid_shadow,
                    )
                ),
                cornea_roughness=float(
                    _pick(
                        ep,
                        "corneaRoughness",
                        "cornea_roughness",
                        fallback=defaults.appearance.eye_palette.cornea_roughness,
                    )
                ),
                cornea_specular_intensity=float(
                    _pick(
                        ep,
                        "corneaSpecularIntensity",
                        "cornea_specular_intensity",
                        fallback=defaults.appearance.eye_palette.cornea_specular_intensity,
                    )
                ),
                cornea_ior=float(
                    _pick(
                        ep,
                        "corneaIor",
                        "cornea_ior",
                        fallback=defaults.appearance.eye_palette.cornea_ior,
                    )
                ),
                tear_line_roughness=float(
                    _pick(
                        ep,
                        "tearLineRoughness",
                        "tear_line_roughness",
                        fallback=defaults.appearance.eye_palette.tear_line_roughness,
                    )
                ),
                tear_line_specular_intensity=float(
                    _pick(
                        ep,
                        "tearLineSpecularIntensity",
                        "tear_line_specular_intensity",
                        fallback=defaults.appearance.eye_palette.tear_line_specular_intensity,
                    )
                ),
                tear_line_meniscus_strength=float(
                    _pick(
                        ep,
                        "tearLineMeniscusStrength",
                        "tear_line_meniscus_strength",
                        fallback=defaults.appearance.eye_palette.tear_line_meniscus_strength,
                    )
                ),
                caruncle_hex=_check_hex(
                    _pick(
                        ep,
                        "caruncleHex",
                        "caruncle",
                        "caruncle_hex",
                        fallback=defaults.appearance.eye_palette.caruncle_hex,
                    ),
                    "eyePalette.caruncleHex",
                ),
                conjunctiva_ivory_hex=_check_hex(
                    _pick(
                        ep,
                        "conjunctivaIvoryHex",
                        "conjunctivaIvory",
                        "conjunctiva_ivory_hex",
                        "conjunctiva_ivory",
                        fallback=defaults.appearance.eye_palette.conjunctiva_ivory_hex,
                    ),
                    "eyePalette.conjunctivaIvoryHex",
                ),
                conjunctiva_recess_hex=_check_hex(
                    _pick(
                        ep,
                        "conjunctivaRecessHex",
                        "conjunctivaRecess",
                        "conjunctiva_recess_hex",
                        "conjunctiva_recess",
                        fallback=defaults.appearance.eye_palette.conjunctiva_recess_hex,
                    ),
                    "eyePalette.conjunctivaRecessHex",
                ),
            ),
            speech_calibration=SpeechCalibrationConfig(
                profile=str(sc.get("profile", defaults.appearance.speech_calibration.profile)),
                archetype=str(sc.get("archetype", defaults.appearance.speech_calibration.archetype)),
                aperture=SpeechApertureConfig(
                    lower_ratio=float(
                        _pick(
                            sc_ap,
                            "lowerRatio",
                            "lower_ratio",
                            fallback=defaults.appearance.speech_calibration.aperture.lower_ratio,
                        )
                    ),
                    upper_ratio=float(
                        _pick(
                            sc_ap,
                            "upperRatio",
                            "upper_ratio",
                            fallback=defaults.appearance.speech_calibration.aperture.upper_ratio,
                        )
                    ),
                    funnel_ratio=float(
                        _pick(
                            sc_ap,
                            "funnelRatio",
                            "funnel_ratio",
                            fallback=defaults.appearance.speech_calibration.aperture.funnel_ratio,
                        )
                    ),
                    soft_knee=float(
                        _pick(
                            sc_ap,
                            "softKnee",
                            "soft_knee",
                            fallback=defaults.appearance.speech_calibration.aperture.soft_knee,
                        )
                    ),
                    max_aperture=float(
                        _pick(
                            sc_ap,
                            "maxAperture",
                            "max_aperture",
                            fallback=defaults.appearance.speech_calibration.aperture.max_aperture,
                        )
                    ),
                    max_jaw=float(
                        _pick(
                            sc_ap,
                            "maxJaw",
                            "max_jaw",
                            fallback=defaults.appearance.speech_calibration.aperture.max_jaw,
                        )
                    ),
                    max_funnel=float(
                        _pick(
                            sc_ap,
                            "maxFunnel",
                            "max_funnel",
                            fallback=defaults.appearance.speech_calibration.aperture.max_funnel,
                        )
                    ),
                    max_pucker=float(
                        _pick(
                            sc_ap,
                            "maxPucker",
                            "max_pucker",
                            fallback=defaults.appearance.speech_calibration.aperture.max_pucker,
                        )
                    ),
                ),
                lam_gains=(
                    SpeechLamGainsConfig(
                        jaw_open=float(
                            _pick(sc_lg, "jawOpen", "jaw_open", fallback=SpeechLamGainsConfig.jaw_open)
                        ),
                        lower=float(sc_lg.get("lower", SpeechLamGainsConfig.lower)),
                        upper=float(sc_lg.get("upper", SpeechLamGainsConfig.upper)),
                        mouth_pucker=float(
                            _pick(
                                sc_lg, "mouthPucker", "mouth_pucker", fallback=SpeechLamGainsConfig.mouth_pucker
                            )
                        ),
                        mouth_funnel=float(
                            _pick(
                                sc_lg, "mouthFunnel", "mouth_funnel", fallback=SpeechLamGainsConfig.mouth_funnel
                            )
                        ),
                        mouth_close=float(
                            _pick(
                                sc_lg, "mouthClose", "mouth_close", fallback=SpeechLamGainsConfig.mouth_close
                            )
                        ),
                        mouth_shrug_upper=float(
                            _pick(
                                sc_lg,
                                "mouthShrugUpper",
                                "mouth_shrug_upper",
                                fallback=SpeechLamGainsConfig.mouth_shrug_upper,
                            )
                        ),
                    )
                    if isinstance(sc_lg, dict)
                    else (
                        None
                        if any(k in sc for k in ("gains", "lamGains", "lam_gains"))
                        else defaults.appearance.speech_calibration.lam_gains
                    )
                ),
            ),
        ),
    )
    cfg.validate()
    return cfg


def load_subject_config(
    path: str | Path | None = None, *, subject_id: str = DEFAULT_SUBJECT_ID
) -> SubjectConfig:
    """Load and validate a declarative subject.toml file (falling back to defaults if absent by default)."""
    resolved = resolve_subject_config_path(path, subject_id=subject_id)
    if not resolved.is_file():
        if path is not None or (os.environ.get("GNM_SUBJECT_CONFIG") or "").strip():
            raise FileNotFoundError(f"Subject config TOML not found: {resolved}")
        cfg = SubjectConfig()
        cfg.validate()
        return cfg
    raw_text = resolved.read_text(encoding="utf-8")
    _require("/Users/" not in raw_text, f"Local user path forbidden in {resolved.name}")
    return parse_subject_dict(tomllib.loads(raw_text))


@lru_cache(maxsize=1)
def default_subject_config() -> SubjectConfig:
    """Load the default realistic-female subject.toml once (cached)."""
    return load_subject_config()


__all__ = [
    "DEFAULT_SUBJECT_ID",
    "SCHEMA_VERSION",
    "AppearanceConfig",
    "EyeCalibrationConfig",
    "EyePaletteConfig",
    "FaceGeometryConfig",
    "FramingConfig",
    "HairGroomConfig",
    "HairSamplingConfig",
    "LandmarksConfig",
    "LipSealConfig",
    "MaterialsConfig",
    "MicroStrandColorsConfig",
    "OralUvConfig",
    "PhotoRoisConfig",
    "ReferenceConfig",
    "RegistrationConfig",
    "SkinProjectionConfig",
    "SpeechApertureConfig",
    "SpeechCalibrationConfig",
    "SpeechLamGainsConfig",
    "SubjectConfig",
    "default_subject_config",
    "load_subject_config",
    "parse_subject_dict",
    "resolve_subject_config_path",
]
