"""Explicit-input CLI for aggregate Opal summaries; importing does not run analyses."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("survival", "Exploratory endpoint-specific IPCW ROC, KM, log-rank and risk summaries"),
        ("distribution", "Patient-level per-metric descriptive summaries"),
        ("spatial", "Equal-core summaries from selected core means"),
        ("hla-cutoff", "Optional reflected-KDE valley and bandwidth sensitivity")]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--input", required=True, type=Path, help="Private reviewed CSV input")
        command.add_argument("--output", required=True, type=Path,
                             help="NEW output directory outside this package and the input directory")
        if name == "survival":
            command.add_argument("--hla-cutoff", required=True, type=float,
                                 help="Reviewed full-precision HLA density-valley cutoff in percent")
        elif name == "hla-cutoff":
            command.add_argument("--column", default="HLAIIpos_B_per_B_cell")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    source = args.input.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    package = Path(__file__).resolve().parent
    if not source.is_file() or source.suffix.lower() != ".csv":
        p.error("--input must name an existing CSV file")
    if output.exists():
        p.error("--output must be a new directory; existing outputs are never overwritten")
    if output == package.parent or package.parent in output.parents:
        p.error("--output must be outside the code_upload package tree")
    if output == source.parent or source.parent in output.parents:
        p.error("--output must be outside the input directory")

    import numpy as np
    import pandas as pd

    if args.command == "survival":
        from analysis import SURVIVAL_COLUMNS, survival_summaries
        columns = SURVIVAL_COLUMNS
    elif args.command == "distribution":
        from distribution import METRIC_COLUMNS, summarize_distribution
        columns = METRIC_COLUMNS
    elif args.command == "spatial":
        from spatial import INPUT_COLUMNS, exclusion_counts, summarize_spatial, validate_spatial
        columns = INPUT_COLUMNS
    else:
        from hla_cutoff import reflected_kde_cutoff
        columns = [args.column]
    data = pd.read_csv(source, usecols=list(columns), float_precision="round_trip")
    tables = {}
    payloads = {}
    if args.command == "survival":
        tables = survival_summaries(data, args.hla_cutoff)
    elif args.command == "distribution":
        tables["violin_summary"] = summarize_distribution(data)
    elif args.command == "spatial":
        data = validate_spatial(data)
        stats = summarize_spatial(data)
        payloads["boxplot_statistics"] = stats
        tables["boxplot_statistics"] = [{k: v for k, v in r.items() if k != "fliers"} for r in stats]
        tables["exclusion_counts"] = exclusion_counts(data)
    else:
        values = pd.to_numeric(data[args.column], errors="coerce").to_numpy(float)
        result = reflected_kde_cutoff(values)
        tables["cutoff_bandwidth_sensitivity"] = result["bandwidth_sensitivity"]
        tables["reflected_kde_coordinates"] = [
            dict(scott_multiplier=mult, proportion_percent=float(x), density=float(y))
            for mult, curve in result["curves"].items() for x, y in zip(result["grid"], curve)]
        payloads["hla_cutoff"] = {"cutoff_percent": result["cutoff_percent"],
                                  "rule": "0–100 boundary-reflected Gaussian KDE; Scott bandwidth; bounded minimum between two modes; no survival endpoint"}

    def encode(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported JSON value: {type(value).__name__}")

    # Compute first; create the new destination only after input validation succeeds.
    output.mkdir(parents=True, exist_ok=False)
    for name, records in tables.items():
        pd.DataFrame(records).to_csv(output / f"{name}.csv", index=False)
    for name, payload in payloads.items():
        (output / f"{name}.json").write_text(json.dumps(payload, indent=2, default=encode), encoding="utf-8")
    manifest = {"command": args.command, "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "input_rows": len(data), "outputs": sorted([f"{k}.csv" for k in tables]
                                                           + [f"{k}.json" for k in payloads]),
                "scope": "Aggregate analysis/reference outputs; no original Figure reproduction"}
    if args.command == "survival":
        manifest["HLAII_density_valley_cutoff_percent"] = args.hla_cutoff
        manifest["interpretation"] = "Same-cohort cutoff optimization and unadjusted survival comparisons are exploratory"
    (output / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
