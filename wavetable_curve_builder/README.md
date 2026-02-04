# 1D Curve → Wavetable Builder

This standalone mini-repo extracts the 1D curve construction flow from `builders/one_d_build.py`
and re-purposes the resulting geometry as a single-period wavetable.
The generated WAV files can be loaded into hardware/software synths that accept custom wavetables.

## Features
- Pure 1D curve generator that mirrors the existing NURBS-based workflow.
- CLI (`main.py`) that reads a simple YAML config and exports a mono 16‑bit WAV file.
- Interactive matplotlib tool (`interactive_curve_demo.py`) with sliders/text boxes for quick sound design exploration.
- Minimal dependency footprint: `numpy`, `geomdl`, `PyYAML`, `matplotlib`.

## Getting Started

use the same conda environment: generate-sound 

```bash
conda activate generate-sound
```

### Generate a wavetable from config

```bash
python main.py --config config.example.yml
```

Optional overrides are available (see `python main.py --help`), e.g.

```bash
python main.py --config config.example.yml --sample-count 4096 --export-filename pad.wav
```

### Explore interactively

```bash
python interactive_curve_demo.py
```

- Adjust sliders to tweak amplitude, radius, offsets, and weights.
- Edit `period_factors` / `min_y_positions` via the text boxes (comma-separated or Python list syntax).
- Click **Save WAV** to persist the current shape; output location respects `export_folder`/`export_filename`.

## Config schema

`config.example.yml` documents every consumable field. Key entries:

| Field | Description |
| --- | --- |
| `amplitude0` | Peak Y excursion of ascending curves (mm). |
| `desired_radius` | Overall radial target; normalizes `period_factors`. |
| `period_factors` | Relative horizontal spans for each ascending/descending pair. |
| `min_y_positions` | Baseline multipliers for descending segments (scaled by `amplitude0`). |
| `offset_factor_x`/`mid_factor_x`/`mid_factor_y` | Shape controls for NURBS control point placement. |
| `curve_weight` | Interior NURBS weight (5-point vector derived automatically). |
| `n_curves` | Total sequential curves after the cap (odd numbers give asymmetric cycles). |
| `sample_count` / `sample_rate` | Wavetable resolution and audio sampling rate. |
| `export_folder` / `export_filename` | Output location for the generated `.wav`. |

## Project layout

```
src/curve_wavetable/
├── geometry.py    # Port of the helper routines + generate_1d_curves()
├── params.py      # Dataclass with defaults + serialization helpers
└── wavetable.py   # Polyline resampling + WAV writer
```

Both `main.py` and `interactive_curve_demo.py` import these modules, so they can also
be reused from notebooks or other tools.
