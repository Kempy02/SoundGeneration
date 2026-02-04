from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Mapping, Any


@dataclass
class CurveParams:
    """
    Minimal parameter bundle needed to reproduce the one_d_build flow.
    Values are in millimetres except where noted.
    """

    amplitude0: float = 20.0
    desired_radius: float = 10.0
    period_factors: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0, 1.0])
    offset_factor_x: float = 0.0
    mid_factor_x: float = 0.0
    mid_factor_y: float = 0.0
    min_y_positions: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    curve_weight: float = 5.0
    weights: List[float] | None = None
    thickness: float = 1.0
    thickness_factor: float = 1.0
    thickness_factor2: float = 1.0
    export_filename: str = "curve.wav"
    export_folder: str = "wavetables"
    center_offset: float = 0.0
    n_curves: int = 3
    sample_count: int = 2048
    sample_rate: int = 44100

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "CurveParams":
        if data is None:
            return cls()
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "amplitude0": self.amplitude0,
            "desired_radius": self.desired_radius,
            "period_factors": list(self.period_factors),
            "offset_factor_x": self.offset_factor_x,
            "mid_factor_x": self.mid_factor_x,
            "mid_factor_y": self.mid_factor_y,
            "min_y_positions": list(self.min_y_positions),
            "curve_weight": self.curve_weight,
            "weights": None if self.weights is None else list(self.weights),
            "thickness": self.thickness,
            "thickness_factor": self.thickness_factor,
            "thickness_factor2": self.thickness_factor2,
            "export_filename": self.export_filename,
            "export_folder": self.export_folder,
            "center_offset": self.center_offset,
            "n_curves": int(self.n_curves),
            "sample_count": int(self.sample_count),
            "sample_rate": int(self.sample_rate),
        }
