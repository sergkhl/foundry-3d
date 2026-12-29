"""Blender native Hair Curves, Cycles strand atlas, and shared hair geometry.

All geometry uses meters, Y up, +Z forward. The curves_groom and atlas_baker
modules load Blender only for native Hair Curves and Cycles operations.
See NOTICE for the MIT attribution covering the adapted card math.
"""

from . import atlas_baker, curves_groom, scalp_groom
from ._geometry import HairGuide, HairMesh, Scalp, bishop_frames, resample_guide

__all__ = [
    "HairGuide",
    "HairMesh",
    "Scalp",
    "atlas_baker",
    "bishop_frames",
    "curves_groom",
    "resample_guide",
    "scalp_groom",
]
