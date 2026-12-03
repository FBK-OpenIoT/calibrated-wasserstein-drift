"""CD-MOA metrics (MTFA, MTD, MDR, MTR) from a saved benchmark run.

From the repository root, after a benchmark run:
    uv run --extra research python -m experiments.cd_moa_table \
        --input data/test_summary_results.csv

New runs already contain the CD-MOA columns; older runs get them computed from
the null-audit counts, the detection rate and the unmasked mean delay, so the
benchmark does not have to be rerun. Writes ``cd_moa_metrics.csv`` (one row per
dataset, scenario and detector) next to the input, or to ``--output``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from wasserstein_score.evaluation import CD_MOA_METRICS, add_cd_moa_metrics

ID_COLUMNS = ("dataset", "scenario", "algorithm")


def cd_moa_table(test_summary: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, scenario, algorithm) with the CD-MOA metrics."""
    table = add_cd_moa_metrics(test_summary)
    ids = [column for column in ID_COLUMNS if column in table.columns]
    return table[ids + ["detection_rate", *CD_MOA_METRICS]]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True,
                        help="test_summary_results.csv of a benchmark run")
    parser.add_argument("--output", type=Path, default=None,
                        help="output CSV (default: cd_moa_metrics.csv next to --input)")
    args = parser.parse_args(argv)

    table = cd_moa_table(pd.read_csv(args.input))
    output = args.output or args.input.with_name("cd_moa_metrics.csv")
    table.to_csv(output, index=False)
    print(f"Wrote {len(table)} rows to {output}")


if __name__ == "__main__":
    main()
