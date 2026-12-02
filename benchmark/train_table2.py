"""Train Table 2 networks with fixed monomial activations and seeded inputs."""

import argparse
import json
import shutil
from pathlib import Path

import torch

from benchmark.config import table2_configs
from benchmark.data import generate_and_save_instances, load_instances
from benchmark.train import evaluate_model, save_model, train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory for models and inputs")
    parser.add_argument("--instances-from", type=Path, help="Reuse existing inputs instead of regenerating them")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)

    for index, config in enumerate(table2_configs()):
        seed = 42 + index
        folder = args.destination / config.name
        if args.instances_from is None:
            generate_and_save_instances(config, folder, seed=seed)
        else:
            shutil.copytree(args.instances_from / config.name / "instances", folder / "instances")
        planted, clean = load_instances(folder / "instances")
        model = train_model(config, planted, clean, num_epochs=5000, seed=seed,
                            trainable_activation=False, verbose=False)
        training = dict(num_epochs=5000, seed=seed, lr=0.001, margin=0.01, fixed_activation=True)
        save_model(model, config, folder, {"training": training})
        metrics = evaluate_model(model, planted, clean)
        (folder / "evaluation.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(config.name, metrics, flush=True)


if __name__ == "__main__":
    main()
