"""Traffic Violation Behavior Classification Using Historical Records - command-line program.

Example (replace the file name and target with the real values from your CSV):

    python traffic_violation_classifier.py --csv "data/Indian_Traffic_Violations.csv" --target "Violation Type" --rows 4000

The same engine is used by the Streamlit app (app.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.data import (  # noqa: F401  (re-exported names referenced in the paper)
    DEFAULT_ROWS,
    MAX_VALID_ROWS,
    MIN_VALID_ROWS,
    DatasetError,
    clean_text,
    guess_target,
    load_csv,
    norm_col,
)
from src.modeling import IQRClipper  # noqa: F401
from src.pipeline import run_workflow
from src.preprocessing import RunConfig, post_outcome_columns

PROJECT_DIR = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify recorded traffic violation categories with a Random Forest.",
        epilog="Exit codes: 0 = success, 1 = data/validation error, 2 = bad arguments or ambiguous target.",
    )
    parser.add_argument("--csv", required=True, help="Path to the original Kaggle CSV file.")
    parser.add_argument("--target", help="Exact target column name (original or normalized form).")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS,
                        help=f"Number of valid records to use ({MIN_VALID_ROWS}-{MAX_VALID_ROWS}, default {DEFAULT_ROWS}).")
    parser.add_argument("--output-dir", default=str(PROJECT_DIR / "outputs"),
                        help="Folder for run results; each run gets its own run_* subfolder.")
    parser.add_argument("--include-post-outcome", action="append", default=[], metavar="COLUMN",
                        help="Include a reviewed post-outcome column (e.g. a fine) as a predictor. Repeatable.")
    return parser


def resolve_target(requested: str | None, columns: list[str], column_map: dict[str, str]) -> str:
    if requested:
        key = norm_col(requested)
        if key in columns:
            return key
        raise DatasetError(f"Target '{requested}' not found. Columns in this CSV: "
                           + ", ".join(column_map[c] for c in columns))
    candidates = guess_target(columns)
    if len(candidates) == 1:
        print(f"[target] Using the only candidate found: '{column_map[candidates[0]]}'. "
              "Pass --target to choose a different column.")
        return candidates[0]
    if not candidates:
        print("[target] No obvious target column. Choose one with --target from:", file=sys.stderr)
    else:
        print("[target] Several possible target columns. Re-run with --target set to one of:", file=sys.stderr)
    for c in (candidates or columns):
        print(f"   - {column_map[c]}", file=sys.stderr)
    raise SystemExit(2)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not (MIN_VALID_ROWS <= args.rows <= MAX_VALID_ROWS):
        print(f"error: --rows must be between {MIN_VALID_ROWS} and {MAX_VALID_ROWS}.", file=sys.stderr)
        return 2
    try:
        ds = load_csv(args.csv)
        print(f"[load] {ds.filename}: {ds.raw_shape[0]:,} rows x {ds.raw_shape[1]} columns (sha256 {ds.sha256[:12]})")
        for w in ds.warnings:
            print(f"[load] warning: {w}")
        columns = list(ds.df.columns)
        target = resolve_target(args.target, columns, ds.column_map)
        include = tuple(norm_col(c) for c in args.include_post_outcome)
        unknown = [c for c in include if c not in post_outcome_columns(columns)]
        if unknown:
            raise DatasetError(f"--include-post-outcome only accepts post-outcome columns of this CSV "
                               f"({post_outcome_columns(columns)}); got {unknown}")
        config = RunConfig(target=target, n_rows=args.rows, include_post_outcome=include)
        print(f"[run] target = '{ds.column_map[target]}', rows = {args.rows}, seed = 42, split = 80/20")
        result, paths = run_workflow(ds, config, Path(args.output_dir))
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    p = result.prepared
    print(f"[clean] valid records after cleaning: {p.counts['valid_rows_after_cleaning']:,}; used: {p.counts['rows_used']:,}")
    print(f"[split] training: {p.counts['train_rows']:,}  testing: {p.counts['test_rows']:,}  ({p.split_method})")
    print(f"[features] {len(p.features)} predictors: {', '.join(p.features)}")
    m, b = result.metrics, result.baseline_metrics
    print("[evaluate] metric            random_forest   baseline")
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        print(f"           {key:<17} {m[key]:>13.4f}   {b[key]:>8.4f}")
    for w in result.warnings:
        print(f"[warning] {w}")
    run_dir = paths["summary"].parent
    print(f"[outputs] {len(paths)} files written to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
