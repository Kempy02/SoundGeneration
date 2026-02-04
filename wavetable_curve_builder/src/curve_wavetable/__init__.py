"""
Self-contained utilities for building 1D curves and exporting wavetable audio.
"""

from .params import CurveParams  # noqa: F401
from .geometry import generate_1d_curves, Curves1D  # noqa: F401
from .wavetable import curves_to_table, write_wavetable  # noqa: F401

__all__ = [
    "CurveParams",
    "Curves1D",
    "generate_1d_curves",
    "curves_to_table",
    "write_wavetable",
]
