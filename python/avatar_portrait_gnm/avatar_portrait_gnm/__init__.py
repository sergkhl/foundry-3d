"""Offline GNM v4 photorealistic portrait bust baker and declarative subject configs."""

from __future__ import annotations

from .subject_config import (
    DEFAULT_SUBJECT_ID,
    SubjectConfig,
    default_subject_config,
    load_subject_config,
    resolve_subject_config_path,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_SUBJECT_ID",
    "SubjectConfig",
    "default_subject_config",
    "load_subject_config",
    "resolve_subject_config_path",
]
