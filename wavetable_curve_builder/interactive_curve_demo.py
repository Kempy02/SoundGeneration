"""
python wavetable_curve_builder/interactive_curve_demo.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider, TextBox, Button

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.curve_wavetable import (
    CurveParams,
    generate_1d_curves,
    curves_to_table,
    write_wavetable,
)


def _parse_list(text: str) -> List[float]:
    text = text.strip()
    if not text:
        return []
    try:
        value = ast.literal_eval(text)
        if isinstance(value, (list, tuple)):
            return [float(v) for v in value]
    except Exception:
        pass
    # fallback: comma separated string
    return [float(chunk) for chunk in text.replace(",", " ").split()]


def main() -> None:
    params = CurveParams()

    fig, (ax_curve, ax_wave) = plt.subplots(2, 1, figsize=(10, 8))
    plt.subplots_adjust(left=0.35, bottom=0.35, hspace=0.45)

    slider_ax_y = 0.05
    slider_height = 0.03
    slider_spacing = 0.04

    slider_defs = [
        ("Amplitude", "amplitude0", 5.0, 60.0, params.amplitude0),
        ("Radius", "desired_radius", 10.0, 80.0, params.desired_radius),
        ("Offset X", "offset_factor_x", -1.0, 1.0, params.offset_factor_x),
        ("Mid X", "mid_factor_x", -1.0, 1.0, params.mid_factor_x),
        ("Mid Y", "mid_factor_y", -1.0, 1.0, params.mid_factor_y),
        ("Weight", "curve_weight", 0.1, 10.0, params.curve_weight),
    ]

    sliders = {}
    for i, (label, attr, vmin, vmax, init) in enumerate(slider_defs):
        ax = plt.axes([0.1, slider_ax_y + i * slider_spacing, 0.2, slider_height])
        slider = Slider(ax, label, vmin, vmax, valinit=init)
        sliders[attr] = slider

    period_box = TextBox(
        plt.axes([0.1, slider_ax_y + len(slider_defs) * slider_spacing, 0.2, 0.04]),
        "period_factors",
        initial=str(params.period_factors),
    )
    miny_box = TextBox(
        plt.axes([0.1, slider_ax_y + (len(slider_defs) + 1) * slider_spacing, 0.2, 0.04]),
        "min_y_positions",
        initial=str(params.min_y_positions),
    )

    status_ax = plt.axes([0.1, 0.9, 0.25, 0.05])
    status_ax.axis("off")
    status_text = status_ax.text(0, 0.5, "Ready", fontsize=10)

    save_button = Button(plt.axes([0.1, 0.02, 0.1, 0.04]), "Save WAV")
    reset_button = Button(plt.axes([0.22, 0.02, 0.1, 0.04]), "Reset")

    def refresh_status(msg: str) -> None:
        status_text.set_text(msg)
        fig.canvas.draw_idle()

    def apply_slider(attr: str, value: float) -> None:
        setattr(params, attr, float(value))
        update_plot()

    def apply_textboxes() -> None:
        try:
            params.period_factors = _parse_list(period_box.text)
            params.min_y_positions = _parse_list(miny_box.text)
        except ValueError as exc:
            refresh_status(f"Parse error: {exc}")
            return
        update_plot()

    def update_plot(_event=None) -> None:
        for attr, slider in sliders.items():
            setattr(params, attr, float(slider.val))
        ax_curve.clear()
        ax_wave.clear()
        try:
            curves = generate_1d_curves(params)
        except Exception as exc:
            refresh_status(f"Curve error: {exc}")
            return

        for seg in curves.curve_points:
            arr = np.asarray(seg)
            ax_curve.plot(arr[:, 0], arr[:, 1], "-", lw=1.2)
        ax_curve.set_title("1D Curve Geometry")
        ax_curve.set_xlabel("X (mm)")
        ax_curve.set_ylabel("Y (mm)")
        ax_curve.grid(True, alpha=0.3)
        ax_curve.set_aspect("equal", adjustable="box")

        table = curves_to_table(curves, params.sample_count)
        ax_wave.plot(np.linspace(0.0, 1.0, len(table), endpoint=False), table, color="tab:orange")
        ax_wave.set_title("Derived Wavetable (normalised)")
        ax_wave.set_xlabel("Phase")
        ax_wave.set_ylabel("Amplitude")
        ax_wave.grid(True, alpha=0.3)
        refresh_status("Updated.")
        fig.canvas.draw_idle()

    def on_save(_event=None) -> None:
        try:
            curves = generate_1d_curves(params)
            table = curves_to_table(curves, params.sample_count)
            path = write_wavetable(
                Path(params.export_folder) / params.export_filename,
                params.sample_rate,
                table,
            )
            refresh_status(f"WAV saved to {path}")
        except Exception as exc:
            refresh_status(f"Save failed: {exc}")

    def on_reset(_event=None) -> None:
        nonlocal params
        params = CurveParams()
        for attr, slider in sliders.items():
            slider.set_val(getattr(params, attr))
        period_box.set_val(str(params.period_factors))
        miny_box.set_val(str(params.min_y_positions))
        update_plot()

    for attr, slider in sliders.items():
        slider.on_changed(lambda val, attr=attr: apply_slider(attr, val))
    period_box.on_submit(lambda _text: apply_textboxes())
    miny_box.on_submit(lambda _text: apply_textboxes())
    save_button.on_clicked(on_save)
    reset_button.on_clicked(on_reset)

    update_plot()
    plt.show()


if __name__ == "__main__":
    main()
