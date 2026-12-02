"""Validate Table 2 witnesses and summarize the verifier's per-query records."""

import argparse
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

import h5py
import numpy as np

from benchmark.config import table2_configs


def rationals(array):
    return np.vectorize(lambda v: Fraction(float(v)), otypes=[object])(array)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_config(config, models, out):
    folder = models / config.name
    paths = [folder / "model/model_weights.h5", folder / "model/model_config.json",
             folder / "instances/unverifiable.npz", folder / "instances/clean.npz"]
    hashes = {str(p.relative_to(models)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with h5py.File(paths[0]) as model:
        weights, bias, output, offset, coeff = [
            rationals(model[k][:]) for k in ("layers.0.weight", "layers.0.bias", "layers.1.weight",
                                             "layers.1.bias", "activations.0.coeffs")
        ]

    radius_sq = Fraction(str(config.epsilon)) ** 2

    def margin(x):
        hidden = coeff[0] * (weights @ x + bias) ** config.act_degree
        return (output[0] - output[1]) @ hidden + offset[0] - offset[1]

    def is_witness(x, z):
        return sum((x - z) ** 2) < radius_sq and margin(x) * margin(z) < 0

    with np.load(paths[2]) as planted, np.load(paths[3]) as clean:
        queries = np.concatenate((planted["x0"], clean["x0"])).astype(float)
        valid = [bool(is_witness(rationals(q), rationals(z)))
                 for q, z in zip(planted["x0"], planted["x_cex"], strict=True)]

    log = out / f"{config.name}.jsonl"
    records = [json.loads(line) for line in log.read_text().splitlines()]
    if (len(queries) != config.n_instances or len(valid) != config.n_unverifiable
            or [r["i"] for r in records] != list(range(1, len(queries) + 1))
            or any(r["name"] != config.name for r in records)):
        raise ValueError(f"Missing or inconsistent query records in {log}")

    instances = []
    for i, (record, query) in enumerate(zip(records, queries, strict=True)):
        result = record["result"]
        point = None
        status = "inconclusive"
        if "distance" in result:
            if result["distance"] > config.epsilon:
                status = "numerically robust"
            else:
                # Check strict class change near the computed boundary point.
                x = rationals(query)
                direction = np.asarray(result["point"]) - query
                for factor in (1, 1 + 1e-8, 1 - 1e-8, 1 + 1e-6, 1 - 1e-6, 1.0001, 0.9999, 1.01):
                    candidate = query + factor * direction
                    if is_witness(x, rationals(candidate)):
                        point = candidate.tolist()
                        status = "falsified"
                        break
        instances.append(dict(name=config.name, i=i + 1, group="planted" if i < len(valid) else "clean",
                              valid_plant=valid[i] if i < len(valid) else "", status=status,
                              seconds=record["seconds"], distance=result.get("distance"),
                              witness=json.dumps(point), error=result.get("error", "")))

    row = dict(h=config.hidden_dims[0], d=config.act_degree, epsilon=config.epsilon, valid_plants=sum(valid))
    groups = {"planted": instances[:len(valid)], "clean": instances[len(valid):],
              "valid": [r for r in instances if r["valid_plant"] is True]}
    for group, members in groups.items():
        for status in ("falsified", "numerically robust", "inconclusive"):
            row[group + "_" + status.replace(" ", "_")] = sum(r["status"] == status for r in members)
    times = [r["seconds"] for r in instances]
    row.update(mean_seconds=mean(times), sd_seconds=stdev(times))
    return row, instances, hashes


def write_latex(out, summary):
    lines = [
        r'\begin{table}[ht]', r'\centering',
        r'\caption{Verification outcomes on polynomial networks. Of 10 candidate planted pairs per row, $N$ had a strict label change inside the ball. The planted columns report outcomes on these $N$ inputs. Each clean group contains 10 inputs. F counts witnessed falsifications, R numerical robustness outcomes, and I inconclusive queries. Time is mean (sample standard deviation) verifier time in seconds across all 20 attempted queries after one warm-up, excluding model loading and the independent witness check.}',
        r'\label{tab:verification-results}', r'\small',
        r'\begin{tabular}{ccc rrrr rrr r}', r'\toprule',
        r' & & & \multicolumn{4}{c}{Planted} & \multicolumn{3}{c}{Clean} & \\',
        r'$h$ & $d$ & $\epsilon$ & $N$ & F & R & I & F & R & I & Time (s) \\ \midrule',
    ]
    for row in summary:
        keys = ('h', 'd', 'epsilon', 'valid_plants', 'valid_falsified', 'valid_numerically_robust',
                'valid_inconclusive', 'clean_falsified', 'clean_numerically_robust', 'clean_inconclusive')
        time = f"{row['mean_seconds']:.4f} ({row['sd_seconds']:.4f})"
        lines.append(' & '.join([str(row[k]) for k in keys] + [time]) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    (out/'table2.tex').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path, help="Directory containing the verifier JSONL files")
    args = parser.parse_args()
    summary, instances, hashes = [], [], {}
    for config in table2_configs():
        row, queries, files = summarize_config(config, args.models, args.output)
        summary.append(row)
        instances.extend(queries)
        hashes.update(files)
    write_csv(args.output / "table2.csv", summary)
    write_csv(args.output / "instances.csv", instances)
    (args.output / "input_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    write_latex(args.output, summary)


if __name__ == "__main__":
    main()
