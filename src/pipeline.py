"""One function that runs the whole workflow; used by both the CLI and the app."""

from __future__ import annotations

from pathlib import Path

from .data import LoadedDataset
from .modeling import RunResult, train_and_evaluate
from .preprocessing import PreparedData, RunConfig, prepare_data
from .reporting import make_run_id, write_outputs


def run_workflow(ds: LoadedDataset, config: RunConfig, output_dir: Path,
                 prepared: PreparedData | None = None) -> tuple[RunResult, dict[str, Path]]:
    """clean -> sample -> split -> fit on training -> evaluate on test -> export."""
    if prepared is None:
        prepared = prepare_data(ds, config)
    run_id = make_run_id(ds.data_key, config.signature())
    result = train_and_evaluate(prepared, run_id)
    paths = write_outputs(ds, result, Path(output_dir))
    return result, paths
