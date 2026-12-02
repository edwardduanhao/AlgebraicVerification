#!/usr/bin/env python3
"""Summarize recorded numerical homotopy runtimes without third-party packages.

Usage: python benchmark/summarize_runtime.py INPUT_DIR [--output-dir OUTPUT_DIR]
The input directory must contain metadata.json and records.jsonl. A separate
family_initialization.json is optional. No benchmark computations are run here.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any


PASSED = "endpoint_checks_passed"
PREPARED = "solver_prepared"
REFERENCE_ED = {"3_2": 333, "2_3": 81}
TIMING_FIELDS = ("query_wall_s", "solve_wall_s", "certify_wall_s", "compile_s")
COUNT_FIELDS = (
    "paths_tracked", "finite_distinct_endpoints", "distinct_certified",
    "distinct_real_certified", "failed_paths", "infinity_paths",
    "accepted_steps", "rejected_steps",
)


def number(value: Any) -> float | None:
    """Reject missing, nonfinite, boolean, and negative measurements."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result >= 0 else None


def values(rows: list[dict], field: str) -> list[float]:
    return [value for row in rows if (value := number(row.get(field))) is not None]


def stats(measurements: list[float]) -> dict:
    if not measurements:
        return dict(n=0, median=None, mean=None, min=None, max=None,
                    q1=None, q3=None, iqr=None, total=None)
    ordered = sorted(measurements)
    if len(ordered) == 1:
        q1 = q3 = ordered[0]
    else:
        q1, _, q3 = statistics.quantiles(ordered, n=4, method="inclusive")
    return dict(n=len(ordered), median=statistics.median(ordered),
                mean=statistics.mean(ordered), min=ordered[0], max=ordered[-1],
                q1=q1, q3=q3, iqr=q3 - q1, total=sum(ordered))


def add_stats(destination: dict, prefix: str, measurements: list[float]) -> None:
    destination.update({f"{prefix}_{key}": value
                        for key, value in stats(measurements).items()})


def passed(row: dict) -> bool:
    return row.get("status") == PASSED


def status_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", "missing_status"))
        counts[status] = counts.get(status, 0) + 1
    return dict(sorted(counts.items()))


def sum_complete(rows: list[dict], field: str) -> float | None:
    measured = values(rows, field)
    return sum(measured) if rows and len(measured) == len(rows) else None


def ratio(numerator: float | None, denominator: int | None) -> float | None:
    return numerator / denominator if numerator is not None and denominator else None


def architecture_specs(metadata: dict, records: list[dict], families: dict) -> dict:
    specs = {str(item["key"]): item for item in metadata.get("architectures", [])}
    for key in list(families) + [row["architecture"] for row in records]:
        specs.setdefault(str(key), {})
    return specs


def planned_ids(metadata: dict, list_key: str, count_key: str) -> dict[str, Any] | None:
    """Use explicit planned IDs, or the driver's 1..N convention when N is known."""
    if list_key in metadata:
        identifiers = metadata[list_key]
        if not isinstance(identifiers, (list, tuple)):
            raise ValueError(f"metadata.{list_key} must be a list of planned IDs.")
    elif count_key in metadata:
        count = int(metadata[count_key])
        if count < 0:
            raise ValueError(f"metadata.{count_key} must be nonnegative.")
        identifiers = list(range(1, count + 1))
    else:
        return None
    result = {str(identifier): identifier for identifier in identifiers}
    if len(result) != len(identifiers):
        raise ValueError(f"metadata.{list_key} contains duplicate planned IDs.")
    if count_key in metadata and len(result) != int(metadata[count_key]):
        raise ValueError(f"metadata.{list_key} and metadata.{count_key} disagree.")
    return result


def summarize_records(records: list[dict], metadata: dict,
                      families: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Pure aggregation; every query attempt, including retries, is retained."""
    queries = [dict(row) for row in records if row.get("kind") == "query"]
    if not queries:
        raise ValueError("No query records were found in records.jsonl; "
                         "there are no measured query runtimes to summarize.")
    for row in records:
        if "architecture" not in row:
            raise ValueError("Every record must contain an architecture key.")
        if row.get("kind") in ("query", "model_init", "model_solver_prepare") and "model_id" not in row:
            raise ValueError("Query, model_init, and model_solver_prepare records must contain model_id.")
        if row.get("kind") == "query" and "query_id" not in row:
            raise ValueError("Query records must contain query_id.")

    specs = architecture_specs(metadata, records, families)
    expected_models = planned_ids(metadata, "model_ids", "n_models")
    expected_queries = planned_ids(metadata, "query_ids", "n_queries")
    planned_models = len(expected_models) if expected_models is not None else None
    planned_queries = len(expected_queries) if expected_queries is not None else None
    timing_protocol = metadata.get("timing_protocol", "per_call_solve")
    if timing_protocol == "reused_solver":
        prepared_solvers = {(str(row["architecture"]), str(row["model_id"]),
                             str(row["solver_reuse_id"]))
                            for row in records
                            if row.get("kind") == "model_solver_prepare"
                            and row.get("status") == PREPARED
                            and row.get("solver_reuse_id") is not None}
        for row in queries:
            identity = (str(row["architecture"]), str(row["model_id"]),
                        str(row.get("solver_reuse_id")))
            if row.get("prepared_solver_reused") is not True or identity not in prepared_solvers:
                raise ValueError("A reused_solver query must identify a successfully prepared "
                                 "solver for its architecture/model and record "
                                 "prepared_solver_reused=true.")
    for row in records:
        if ("model_id" in row and expected_models is not None
                and str(row["model_id"]) not in expected_models):
            raise ValueError(f"Unexpected model_id {row['model_id']!r} for architecture "
                             f"{row['architecture']!r}; it is absent from the planned model IDs.")
        if (row.get("kind") == "query" and expected_queries is not None
                and str(row["query_id"]) not in expected_queries):
            raise ValueError(f"Unexpected query_id {row['query_id']!r} for architecture "
                             f"{row['architecture']!r}, model {row['model_id']!r}; "
                             "it is absent from the planned query IDs.")
    models: list[dict] = []
    summaries: list[dict] = []

    for architecture, spec in specs.items():
        arch_records = [row for row in records if str(row["architecture"]) == architecture]
        arch_queries = [row for row in queries if str(row["architecture"]) == architecture]
        ids = dict(expected_models) if expected_models is not None else {}
        for row in arch_records:
            if row.get("kind") in ("query", "model_init", "model_solver_prepare"):
                ids.setdefault(str(row["model_id"]), row["model_id"])
        arch_models: list[dict] = []
        reference_ed = spec.get("reference_ed", REFERENCE_ED.get(architecture))

        for model_key, model_id in ids.items():
            model_queries = [row for row in arch_queries if str(row["model_id"]) == model_key]
            successes = [row for row in model_queries if passed(row)]
            initializations = [row for row in arch_records
                               if row.get("kind") == "model_init"
                               and str(row["model_id"]) == model_key]
            preparations = [row for row in arch_records
                            if row.get("kind") == "model_solver_prepare"
                            and str(row["model_id"]) == model_key]
            observed_queries = {str(row["query_id"]) for row in model_queries}
            unique_queries = len(observed_queries)
            init_total = sum_complete(initializations, "query_wall_s")
            model = dict(
                architecture=architecture, model_id=model_id, reference_ed=reference_ed,
                timing_protocol=timing_protocol,
                planned_queries=planned_queries, query_attempts=len(model_queries),
                unique_queries=unique_queries,
                missing_planned_queries=(len(expected_queries.keys() - observed_queries)
                                         if expected_queries is not None else None),
                passed_attempts=len(successes), failed_attempts=len(model_queries) - len(successes),
                pass_rate=ratio(len(successes), len(model_queries)),
                reference_count_match_attempts=sum(row.get("reference_count_match") is True
                                                  for row in model_queries),
                query_status_counts=status_counts(model_queries),
                model_init_attempts=len(initializations),
                model_init_passed=sum(passed(row) for row in initializations),
                model_init_status_counts=status_counts(initializations),
                model_init_total_s=init_total,
                model_init_per_planned_query_s=ratio(init_total, planned_queries),
                model_solver_prepare_attempts=len(preparations),
                model_solver_prepare_passed=sum(row.get("status") == PREPARED for row in preparations),
                model_solver_prepare_status_counts=status_counts(preparations),
                model_solver_prepare_total_s=sum_complete(preparations, "prepare_wall_s"),
                model_solver_prepare_compile_total_s=sum_complete(preparations, "compile_s"),
                solver_reuse_ids=sorted({str(row["solver_reuse_id"]) for row in preparations
                                         if row.get("solver_reuse_id") is not None}),
                prepared_solver_reused_attempts=sum(row.get("prepared_solver_reused") is True
                                                    for row in model_queries),
            )
            for field in TIMING_FIELDS + COUNT_FIELDS:
                add_stats(model, f"{field}_all", values(model_queries, field))
                add_stats(model, f"{field}_passed", values(successes, field))
            all_mean = model["query_wall_s_all_mean"]
            good_mean = model["query_wall_s_passed_mean"]
            init_share = model["model_init_per_planned_query_s"]
            model["amortized_all_mean_s"] = (init_share + all_mean
                                               if init_share is not None and all_mean is not None else None)
            model["amortized_passed_mean_s"] = (init_share + good_mean
                                                  if init_share is not None and good_mean is not None else None)
            all_total = sum_complete(model_queries, "query_wall_s")
            model["observed_total_per_attempt_s"] = (
                (init_total + all_total) / len(model_queries)
                if init_total is not None and all_total is not None and model_queries else None)
            arch_models.append(model)
            models.append(model)

        successes = [row for row in arch_queries if passed(row)]
        observed_instances = {(str(row["model_id"]), str(row["query_id"]))
                              for row in arch_queries}
        unique_count = len(observed_instances)
        expected_instances = ({(model, query) for model in expected_models
                               for query in expected_queries}
                              if expected_models is not None and expected_queries is not None else None)
        planned_count = len(expected_instances) if expected_instances is not None else None
        family = families.get(architecture, {})
        arch_preparations = [row for row in arch_records if row.get("kind") == "model_solver_prepare"]
        summary = dict(
            architecture=architecture, widths=spec.get("widths"), reference_ed=reference_ed,
            timing_protocol=timing_protocol,
            planned_models=planned_models, planned_queries=planned_count,
            query_attempts=len(arch_queries), unique_queries=unique_count,
            missing_planned_queries=(len(expected_instances - observed_instances)
                                     if expected_instances is not None else None),
            passed_attempts=len(successes), failed_attempts=len(arch_queries) - len(successes),
            pass_rate=ratio(len(successes), len(arch_queries)),
            passed_per_planned_query=ratio(len({(str(row["model_id"]), str(row["query_id"]))
                                                for row in successes}), planned_count),
            reference_count_match_attempts=sum(row.get("reference_count_match") is True
                                              for row in arch_queries),
            query_status_counts=status_counts(arch_queries),
            models_with_query_attempts=sum(model["query_attempts"] > 0 for model in arch_models),
            models_with_passed_times=sum(model["query_wall_s_passed_n"] > 0 for model in arch_models),
            models_with_passed_init=sum(model["model_init_passed"] > 0 for model in arch_models),
            model_init_attempts=sum(model["model_init_attempts"] for model in arch_models),
            models_with_prepared_solver=sum(model["model_solver_prepare_passed"] > 0
                                             for model in arch_models),
            model_solver_prepare_attempts=len(arch_preparations),
            model_solver_prepare_status_counts=status_counts(arch_preparations),
            prepared_solver_reused_attempts=sum(row.get("prepared_solver_reused") is True
                                                for row in arch_queries),
            family_init_wall_s=number(family.get("wall_s")),
            family_init_compile_s=number(family.get("compile_s")),
            family_init_solutions=family.get("solutions"),
            family_init_returncode=family.get("returncode"),
            family_init_tracking_failures=family.get("tracking_failures"),
            family_init_per_planned_query_s=ratio(number(family.get("wall_s")), planned_count),
            family_init_per_attempt_s=ratio(number(family.get("wall_s")), len(arch_queries)),
            warmup_attempts=sum(row.get("kind") == "warmup" for row in arch_records),
        )
        for field in TIMING_FIELDS + COUNT_FIELDS:
            add_stats(summary, f"{field}_pooled_all", values(arch_queries, field))
            add_stats(summary, f"{field}_pooled_passed", values(successes, field))
            add_stats(summary, f"{field}_model_medians_all",
                      values(arch_models, f"{field}_all_median"))
            add_stats(summary, f"{field}_model_medians_passed",
                      values(arch_models, f"{field}_passed_median"))
        for field in ("model_init_total_s", "model_solver_prepare_total_s",
                      "model_solver_prepare_compile_total_s", "amortized_all_mean_s",
                      "amortized_passed_mean_s", "observed_total_per_attempt_s"):
            add_stats(summary, field, values(arch_models, field))
        diagnostics = [row for row in arch_records if row.get("kind") == "default_diagnostic"]
        summary["default_diagnostic_attempts"] = len(diagnostics)
        summary["default_diagnostic_status_counts"] = status_counts(diagnostics)
        for field in TIMING_FIELDS + COUNT_FIELDS:
            add_stats(summary, f"default_diagnostic_{field}", values(diagnostics, field))
        summaries.append(summary)
    return queries, models, summaries


def write_csv(path: Path, rows: list[dict], first_columns: tuple[str, ...]) -> None:
    keys = {key for row in rows for key in row}
    columns = [key for key in first_columns if key in keys]
    columns += sorted(keys - set(columns))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True)
                             if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def formatted(value: Any) -> str:
    measurement = number(value)
    if measurement is None:
        return "--"
    return f"{measurement:.3g}"


def center_range(row: dict, prefix: str) -> str:
    if row.get(f"{prefix}_median") is None:
        return "--"
    if row[f"{prefix}_min"] == row[f"{prefix}_max"]:
        return formatted(row[f"{prefix}_median"])
    return (f"{formatted(row[f'{prefix}_median'])} "
            f"[{formatted(row[f'{prefix}_min'])}, {formatted(row[f'{prefix}_max'])}]")


def label(row: dict) -> str:
    widths = row.get("widths")
    if widths is None and row["architecture"] in REFERENCE_ED:
        widths = [int(part) for part in row["architecture"].split("_")]
    return f"(3, [{', '.join(map(str, widths))}], 2)" if widths else row["architecture"]


def timing_description(protocol: str) -> str:
    if protocol == "reused_solver":
        return ("Per-input solve time is elapsed time using one input-parameter solver "
                "prepared once per network. It includes parameter updates, RNG reseeding, "
                "tracking, endpoint certification, and numerical distance evaluation. "
                "The prepared-solver constructor, architecture/model initialization, "
                "warmup, and output serialization are excluded.")
    if protocol == "per_call_solve":
        return ("Per-input solve time is elapsed time for a repeated input and includes "
                "per-call solver preparation, tracking, endpoint certification, and "
                "numerical distance evaluation. Prior architecture/model initialization, "
                "warmup, and output serialization are excluded; these legacy calls "
                "construct a solver anew for each input.")
    return (f"Per-input elapsed time follows the recorded timing protocol '{protocol}'. "
            "The summary does not infer unrecorded timer boundaries.")


def table_outputs(summaries: list[dict]) -> tuple[str, str]:
    header = ["Architecture", "ED reference", "Paths/query", "Per-input solve (s)",
              "Passed/attempts"]
    rows = [[label(row), str(row["reference_ed"] or "--"),
             center_range(row, "paths_tracked_model_medians_all"),
             center_range(row, "query_wall_s_model_medians_passed"),
             f"{row['passed_attempts']}/{row['query_attempts']}"] for row in summaries]
    protocols = list(dict.fromkeys(row.get("timing_protocol", "per_call_solve") for row in summaries))
    note = " ".join(timing_description(protocol) for protocol in protocols)
    note += (" Timing is the median of model-level medians over passed attempts; "
            "brackets give the range across contributing models. Paths/query likewise "
            "summarizes model-level medians over all attempts. Missing planned "
            "queries are reported below and are not counted as successful. "
            "Endpoint checks do not establish completeness or a formal robustness certificate.")
    md = "| " + " | ".join(header) + " |\n| " + " | ".join(["---"] * len(header)) + " |\n"
    md += "".join("| " + " | ".join(row) + " |\n" for row in rows)
    md += "\n" + note + "\n"
    for row in summaries:
        md += (f"\n{label(row)}: {row['models_with_passed_times']} models contribute passed-query "
               f"timings; missing planned queries: "
               f"{row['missing_planned_queries'] if row['missing_planned_queries'] is not None else '--'}.\n")

    def escape(value: str) -> str:
        return value.replace("_", r"\_").replace("%", r"\%")

    def tex_tabular(headers: list[str], data: list[list[str]]) -> str:
        result = r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}\n\\toprule\n"
        result += " & ".join(map(escape, headers)) + r" \\" + "\n\\midrule\n"
        result += "".join(" & ".join(map(escape, row)) + r" \\" + "\n" for row in data)
        return result + "\\bottomrule\n\\end{tabular}\n"

    tex = "% Numerical endpoint checks are not a completeness certificate.\n\\begingroup\\small\n"
    tex += tex_tabular(header, rows) + "\n\\par\\smallskip\n"
    tex += "\\noindent " + escape(note) + "\n"
    for row in summaries:
        tex += (f"\\par\\noindent {escape(label(row))}: "
                f"{row['models_with_passed_times']} models contribute passed-query timings; "
                f"missing planned queries: "
                f"{row['missing_planned_queries'] if row['missing_planned_queries'] is not None else '--'}.\n")
    tex += "\\par\\endgroup\n"
    return tex, md


def methods_text(metadata: dict, families: dict, summaries: list[dict]) -> str:
    text = (
        "Numerical homotopy runtime summary\n\n"
        "The experiment concerns untrained real polynomial networks. Architectures "
        "and ED reference counts are supplied by the recorded metadata. An ED reference "
        "may be theorem-derived or numerical; agreement with its value does not itself "
        "certify completeness of an individual floating-point computation. "
        "Experiment settings and seeds are reproduced "
        "from metadata below; the summary script does not infer unrecorded settings.\n\n"
        "Every logged query attempt is retained in per_query.csv, including retries "
        "and failures. Only status='endpoint_checks_passed' contributes to passed timing "
        "summaries. Reference-count agreement is counted separately and does not "
        "automatically change the recorded status. Attempts with absent, negative, or "
        "nonfinite measurements remain in outcome denominators but do not contribute "
        "to numerical timing summaries; the *_n columns expose measurement counts. "
        "No missing timing is replaced by zero. Missing planned instances are counted "
        "by their exact model/query ID pairs, and unexpected IDs are rejected when "
        "the metadata defines the relevant planned IDs. Missing-instance counts remain "
        "unknown when the necessary legacy metadata is absent.\n\n"
        "The model is the replication unit. The main query statistic is the median "
        "of model-level medians over passed attempts, with the minimum and maximum "
        "of those medians. Models without passed timed queries do not contribute to "
        "that timing statistic, but remain in planned-model and failure reporting. "
        "Pooled query median, quartiles, and IQR are secondary descriptive statistics "
        "in summary.csv; quartiles use statistics.quantiles(method='inclusive'). "
        "All-attempt timing summaries are also retained, so fast failures cannot be "
        "mistaken for successful computation. Timeouts are observed capped elapsed "
        "times, not uncensored solution times.\n\n"
        "Family cold initialization and its included compilation are reported "
        "separately. Per-model initialization cost sums every timed model_init "
        "attempt, including unsuccessful ones; a missing initialization time leaves "
        "the total unknown. Warmups and default_diagnostic attempts are excluded "
        "from measured query timings. Default-diagnostic summaries are retained "
        "in summary.csv. An unresolved path is not classified as a path to infinity "
        "unless the corresponding solver field records it.\n\n"
        "The amortized_all_mean_s and amortized_passed_mean_s model fields allocate "
        "the model initialization cost over the planned n_queries and add the "
        "observed all-attempt or passed query mean, respectively. These are planned "
        "reuse allocations; they do not imply that missing queries were executed. "
        "observed_total_per_attempt_s instead divides initialization plus all "
        "observed query elapsed time by the number of logged attempts, and is "
        "available only when all these times were recorded. Family initialization "
        "allocation is reported separately, over planned queries and observed "
        "attempts. No amortized field supplies a completeness or robustness guarantee.\n\n"
        "Endpoint certification and successful transport of a recovered numerical "
        "base fiber do not prove that the base fiber contains all target solutions. "
        "A formal robustness certificate would additionally require complete "
        "candidate coverage and a validated comparison of distance with the radius.\n"
    )
    protocol = metadata.get("timing_protocol", "per_call_solve")
    text += "\nTiming protocol: " + str(protocol) + ". " + timing_description(protocol) + "\n"
    if protocol == "reused_solver":
        text += (
            "Separate model_solver_prepare records retain the prepared-solver constructor "
            "wall time, included compilation, status, and reuse identifier. These costs "
            "are summarized in per_model.csv and summary.csv and are absent from the "
            "manuscript-facing tables. Every query must identify a successfully prepared "
            "solver for the same architecture/model and record prepared_solver_reused=true. "
            "The solver_seed records the constructor seed; query_rng_seed records each "
            "query's RNG reseeding value. The timing protocol is determined from metadata, "
            "not inferred from zero query compilation. Existing amortized fields allocate "
            "model_init costs only; the separately recorded solver-constructor cost must "
            "also be included when calculating a full setup-amortized workflow cost.\n"
        )
    for row in summaries:
        text += (f"\n{label(row)}: planned queries={row['planned_queries']}; "
                 f"logged attempts={row['query_attempts']}; unique queried instances="
                 f"{row['unique_queries']}; missing planned instances="
                 f"{row['missing_planned_queries']}; passed={row['passed_attempts']}; "
                 f"timing models={row['models_with_passed_times']}; "
                 f"query statuses={json.dumps(row['query_status_counts'], sort_keys=True)}.\n")
        if protocol == "reused_solver" or row["model_solver_prepare_attempts"]:
            text += (f"Prepared solvers: models={row['models_with_prepared_solver']}; "
                     f"attempts={row['model_solver_prepare_attempts']}; "
                     f"statuses={json.dumps(row['model_solver_prepare_status_counts'], sort_keys=True)}; "
                     f"median per-model constructor total="
                     f"{row['model_solver_prepare_total_s_median']} s; "
                     f"median included compilation="
                     f"{row['model_solver_prepare_compile_total_s_median']} s; "
                     f"queries recording reuse={row['prepared_solver_reused_attempts']}.\n")
    text += "\nRecorded metadata:\n" + json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    text += "\nRecorded family initialization:\n" + json.dumps(families, indent=2, sort_keys=True) + "\n"
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output-dir", type=Path,
                        help="Default: INPUT_DIR/summary")
    args = parser.parse_args(argv)
    try:
        metadata = json.loads((args.input_dir / "metadata.json").read_text())
        records = []
        for line_number, line in enumerate((args.input_dir / "records.jsonl").read_text().splitlines(), 1):
            if line.strip():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on records.jsonl line {line_number}: {exc}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"records.jsonl line {line_number} must be a JSON object.")
                records.append(record)
        family_path = args.input_dir / "family_initialization.json"
        families = json.loads(family_path.read_text()) if family_path.exists() else {}
        queries, models, summaries = summarize_records(records, metadata, families)
        output = args.output_dir or args.input_dir / "summary"
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "per_query.csv", queries,
                  ("kind", "architecture", "model_id", "query_id", "status"))
        write_csv(output / "per_model.csv", models, ("architecture", "model_id"))
        write_csv(output / "summary.csv", summaries, ("architecture", "reference_ed"))
        tex, markdown = table_outputs(summaries)
        (output / "runtime_table.tex").write_text(tex)
        (output / "runtime_table.md").write_text(markdown)
        (output / "methods.txt").write_text(methods_text(metadata, families, summaries))
        print(f"Summarized {len(queries)} query attempts into {output.resolve()}")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Runtime summary failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
