from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from geomdl import NURBS

from .params import CurveParams


Point = Tuple[float, float]


@dataclass
class BaselineGeometryConfig:
    start_x: float = 0.0
    start_y: float = 0.0
    cap_height: float = 0.0
    cap_length: float = 0.0
    inside_tolerance: float = 0.0
    revolve_offset: float = 0.0


@dataclass
class NURBSConfig:
    degree: int = 3
    degree0: int = 2
    cp1_weight0: int = 5
    weights0: List[float] = field(default_factory=lambda: [1.0, 5.0, 1.0])
    knot_spacing: int = 1

    @property
    def order(self) -> int:
        return self.degree + 1


@dataclass
class CurveSettings:
    resolution: int = 250
    offset_factor_y0: float = 1.0
    true_mid: float = 1.0
    rel_mid: float = 0.0


@dataclass
class Curves1D:
    control_points: List[np.ndarray]
    curve_points: List[np.ndarray]
    cp_idx: List[np.ndarray]


baseline = BaselineGeometryConfig()
nurbs = NURBSConfig()
curves = CurveSettings()


def validate_parameters(
    period_factors: List[float],
    min_y_positions: List[float],
    desired_radius: float,
    inside_tolerance: float,
    n_curves: int,
) -> tuple[List[float], List[float], int, int]:
    """
    Port of the legacy helper: normalise period factors and enforce list length invariants.
    """
    n_periods = int(np.ceil(n_curves / 2))
    n_descending = int(np.floor(n_curves / 2))
    max_radius = desired_radius - inside_tolerance / 2

    if len(min_y_positions) < n_descending + 1:
        raise ValueError("min_y_positions must contain at least n_descending + 1 entries")
    min_y_positions = min_y_positions[: n_descending + 1]

    if len(period_factors) < n_periods:
        raise ValueError("period_factors must contain at least ceil(n_curves/2) entries")
    period_factors = period_factors[:n_periods]

    sum_f = sum(period_factors)
    if sum_f <= 0:
        raise ValueError("period_factors must sum to a positive value")

    usage = sum_f if n_curves % 2 == 0 else sum_f - (period_factors[-1] / 2.0)
    scale = max_radius / usage
    period_values = [f * scale for f in period_factors]

    return period_values, min_y_positions, n_periods, n_descending


def compute_x_increments_and_y_positions(
    n_curves: int,
    amplitude0: float,
    min_y_positions: List[float],
    period_values: List[float],
    start_y: float = 0.0,
) -> tuple[List[float], List[float]]:
    x_increments = [0.0] * n_curves
    y_positions = [0.0] * (n_curves + 1)
    y_positions[0] = start_y

    period_idx = 0
    for i in range(n_curves):
        if i % 2 == 0:
            amplitude = amplitude0 - min_y_positions[period_idx]
            y_positions[i + 1] = y_positions[i] + amplitude
            x_increments[i] = period_values[period_idx] / 2
        else:
            y_positions[i + 1] = min_y_positions[period_idx + 1]
            x_increments[i] = period_values[period_idx] / 2
            period_idx += 1

    return x_increments, y_positions


def generate_cap_curve(
    start_x: float,
    start_y: float,
    cap_height: float,
    cap_length: float,
    weights0: List[float],
    degree0: int,
):
    control_points0 = [
        [start_x, start_y],
        [cap_length, start_y],
        [cap_length, cap_height],
    ]

    order0 = degree0 + 1
    knot_vector_length0 = len(control_points0) + order0
    n0 = len(control_points0) - 1
    internal_knots0 = n0 - order0 + 1
    if (knot_vector_length0 - 2 * order0) < 0:
        raise ValueError("Number of cap control points must be >= degree.")

    knot_vector0 = (
        [0] * order0
        + [i * 1 for i in range(1, internal_knots0 + 1)]
        + [internal_knots0 + 1] * order0
    )

    curve = NURBS.Curve()
    curve.degree = degree0
    curve.ctrlpts = [[pt[0], pt[1]] for pt in control_points0]
    curve.weights = weights0
    curve.knotvector = knot_vector0
    curve.delta = 0.01
    curve.evaluate()
    curve_points0 = np.array(curve.evalpts)

    return (
        [np.array(control_points0)],
        [curve_points0[:-1]],
        [np.arange(1, len(control_points0) + 1)],
        curve_points0[-1][0],
        curve_points0[-1][1],
    )


def generate_curves(
    n_curves: int,
    x_increments: List[float],
    y_positions: List[float],
    all_control_points: List[np.ndarray],
    all_curve_points: List[np.ndarray],
    control_points_idx: List[np.ndarray],
    end_x0: float,
    end_y0: float,
    offset_factor_x0: float,
    offset_factor_y0: float,
    mid_factor_x: float,
    mid_factor_y: float,
    true_mid: float,
    rel_mid: float,
    thickness: float,
    inside_tolerance: float,
    degree: int,
    order: int,
    knot_c: int,
    resolution: int,
    weights: List[float],
    center_offset: float,
):
    start_x = end_x0
    start_y0 = end_y0

    for i in range(n_curves):
        y_start = start_y0 + y_positions[i]
        y_end = start_y0 + y_positions[i + 1]
        polarity = np.sign(y_end - y_start) or 1
        dx = x_increments[i]
        # x_end = start_x + (dx / 2 if i < 1 else dx)
        x_end = start_x + dx

        mid_x = (start_x + x_end) / 2
        mid_y = (y_start + y_end) / 2

        offset_factor_x = offset_factor_x0
        offset_factor_y = offset_factor_y0 * polarity

        
        cp0_x, cp0_y = start_x, y_start
        cp2_x = mid_x + ((x_end - mid_x) * mid_factor_x) * polarity
        cp2_y = mid_y + ((x_end - mid_x) * mid_factor_y) * polarity

        
        cp1_y = (
            mid_y * true_mid
            + cp2_y * rel_mid
            - abs(y_start - mid_y) * offset_factor_y
        )
        cp1_x = cp2_x + (x_end - mid_x) * offset_factor_x

        cp3_x = cp2_x - (x_end - mid_x) * offset_factor_x
        cp3_y = (
            mid_y * true_mid + cp2_y * rel_mid + abs(y_start - mid_y) * offset_factor_y
        )

        
        # cp4_x = x_end - center_offset + inside_tolerance
        cp4_x = x_end
        cp4_y = y_end

        control_points = np.array(
            [
                [cp0_x, cp0_y],
                [cp1_x, cp1_y],
                [cp2_x, cp2_y],
                [cp3_x, cp3_y],
                [cp4_x, cp4_y],
            ]
        )

        curve = NURBS.Curve()
        curve.degree = degree
        curve.ctrlpts = control_points.tolist()
        curve.weights = weights
        curve.knotvector = _knot_vector(len(control_points), order, knot_c)
        curve.delta = 1 / resolution
        curve.evaluate()
        points = np.array(curve.evalpts)

        all_control_points.append(control_points)
        if i < n_curves - 1:
            all_curve_points.append(points[:-1])
        else:
            all_curve_points.append(points)
        control_points_idx.append(np.arange(1, len(control_points) + 1))

        start_x = x_end

    return all_control_points, all_curve_points, control_points_idx


def _knot_vector(n_control: int, order: int, knot_c: int) -> List[float]:
    knot_vector_length = n_control + order
    n = n_control - 1
    internal_knots = n - order + 1
    if (knot_vector_length - 2 * order) < 0:
        raise ValueError("Number of control points must be >= degree.")
    return [0] * order + [i * knot_c for i in range(1, internal_knots + 1)] + [
        internal_knots + 1
    ] * order


def generate_1d_curves(params: CurveParams) -> Curves1D:
    weights = (
        params.weights
        if params.weights and len(params.weights) == 5
        else [1.0, params.curve_weight, 1.0, params.curve_weight, 1.0]
    )
    min_y_positions = [y * params.amplitude0 for y in params.min_y_positions]
    period_values, min_y_positions, *_ = validate_parameters(
        period_factors=params.period_factors,
        min_y_positions=min_y_positions,
        desired_radius=params.desired_radius,
        inside_tolerance=baseline.inside_tolerance,
        n_curves=params.n_curves,
    )
    x_increments, y_positions = compute_x_increments_and_y_positions(
        params.n_curves,
        params.amplitude0,
        min_y_positions,
        period_values,
        baseline.start_y,
    )

    # (
    #     all_control_points,
    #     all_curve_points,
    #     control_points_idx,
    #     end_x0,
    #     end_y0,
    # ) = generate_cap_curve(
    #     baseline.start_x,
    #     baseline.start_y,
    #     baseline.cap_height,
    #     baseline.cap_length,
    #     nurbs.weights0,
    #     nurbs.degree0,
    # )

    end_x0 = baseline.start_x
    end_y0 = baseline.start_y
    all_control_points: List[np.ndarray] = []
    all_curve_points: List[np.ndarray] = []
    control_points_idx: List[np.ndarray] = []

    all_control_points, all_curve_points, control_points_idx = generate_curves(
        params.n_curves,
        x_increments,
        y_positions,
        all_control_points,
        all_curve_points,
        control_points_idx,
        end_x0,
        end_y0,
        params.offset_factor_x,
        curves.offset_factor_y0,
        params.mid_factor_x,
        params.mid_factor_y,
        curves.true_mid,
        curves.rel_mid,
        params.thickness,
        baseline.inside_tolerance,
        nurbs.degree,
        nurbs.order,
        nurbs.knot_spacing,
        curves.resolution,
        weights,
        params.center_offset,
    )

    return Curves1D(
        control_points=all_control_points,
        curve_points=all_curve_points,
        cp_idx=control_points_idx,
    )
