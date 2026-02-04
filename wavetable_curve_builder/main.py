from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from curve_wavetable import (
    CurveParams,
    generate_1d_curves,
    curves_to_table,
    write_wavetable,
)


def load_params(config_path: Path | None) -> CurveParams:
    if config_path is None:
        return CurveParams()
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a mapping/object at the root.")
    return CurveParams.from_mapping(data)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a single-period wavetable from 1D curve geometry.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a YAML config file (see config.example.yml).",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=None,
        help="Override the wavetable resolution (default: value from config).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Override the WAV sample rate (default: value from config).",
    )
    parser.add_argument(
        "--export-folder",
        type=Path,
        default=None,
        help="Output directory override.",
    )
    parser.add_argument(
        "--export-filename",
        type=str,
        default=None,
        help="Output filename override.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print derived samples without writing a WAV file.",
    )
    parser.add_argument(
        "--dump-json",
        type=Path,
        default=None,
        help="Optional path to dump the effective parameter set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = load_params(args.config)

    if args.sample_count:
        params.sample_count = args.sample_count
    if args.sample_rate:
        params.sample_rate = args.sample_rate
    if args.export_folder:
        params.export_folder = str(args.export_folder)
    if args.export_filename:
        params.export_filename = args.export_filename

    curves = generate_1d_curves(params)
    table = curves_to_table(curves, params.sample_count)

    export_path = Path(params.export_folder) / params.export_filename

    if not args.dry_run:
        write_wavetable(export_path, params.sample_rate, table)
        print(f"Wrote wavetable to {export_path}")
    else:
        print("Dry run complete — wavetable not written.")

    print(f"Derived sample stats: min={table.min():.3f}, max={table.max():.3f}")

    if args.dump_json:
        args.dump_json.parent.mkdir(parents=True, exist_ok=True)
        args.dump_json.write_text(
            json.dumps(params.to_dict(), indent=2),
            encoding="utf-8",
        )
        print(f"Exported parameter snapshot to {args.dump_json}")


if __name__ == "__main__":
    main()
