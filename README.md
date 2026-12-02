# Robustness Verification of Polynomial Neural Networks

Code accompanying the paper *Robustness Verification of Polynomial Neural Networks*.

The pipeline trains Polynomial Neural Networks (PNNs) in PyTorch and estimates
the minimum Euclidean distance from a query point to the decision boundary
via homotopy continuation in Julia
([HomotopyContinuation.jl](https://www.juliahomotopycontinuation.org/)). The
Julia stage runs in an isolated worker subprocess, so it is safe to call from
any Python process that has already imported PyTorch.

## Repository Structure

```
.
├── src/
│   ├── pnn/                  # PolynomialNeuralNetwork + det(A)/det(M) constraints
│   ├── hc/                   # Homotopy continuation verifier (Python + Julia)
│   │   ├── hc.py             #   Python interface (compute_robust_radius)
│   │   ├── EuclideanHC.jl    #   Julia HC solver
│   │   └── Utils.jl          #   Model loading + symbolic forward pass
│   ├── ed/                   # ED degree and discriminant (Julia + Macaulay2)
│   ├── data/                 # Synthetic + real datasets
│   └── utils/                # Training (incl. projected SGD), saving, plotting
├── examples/                 # Paper figure reproductions
│   ├── verification.py             # Figure 1 — Steiner Roman + 3D robust sphere
│   ├── homotopy_continuation.py    # Figure 2 — cubic path tracking
│   ├── kac_rice.py                 # Figure 6 — expected real zeros
│   └── constraints/                # Boundary-degeneracy regularization experiments
│       ├── xor_quadratic.py        #   projected SGD with det(M) = 0
│       ├── xor_det_regularizer.py  #   det(M)² as a soft regularizer (λ sweep)
│       └── sinusoid_det_constraint.py
├── benchmark/                # Systematic benchmark across architectures
├── tests/                    # Regression tests for the verifier
├── Project.toml / Manifest.toml
└── requirements.txt
```

## Setup

### Requirements

- Python ≥ 3.10
- Julia ≥ 1.10 (juliacall ships a bundled Julia if none is installed)
- Macaulay2 (optional, only for the symbolic ED scripts in `src/ed/`)

### Installation

```bash
# 1. Python deps
pip install -r requirements.txt

# 2. Julia deps (first run only — resolves Project.toml)
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The Python wrapper activates the local Julia environment automatically on
every call, so no further setup is needed.

## Quick Start

Train a PNN, save it, and estimate the robustness margin around a query
point:

```python
from torch.utils.data import DataLoader

from src.data import SteinerRomanDataset
from src.pnn import PolynomialNeuralNetwork
from src.utils import train_epochs, save_model
from src.hc import compute_robust_radius

loader = DataLoader(SteinerRomanDataset(size=1000), batch_size=1000)
model = PolynomialNeuralNetwork(
    input_dim=3, output_dim=2, hidden_dims=[20, 20], act_degree=2,
)
train_epochs(model=model, train_loader=loader, num_epochs=10000,
             optimizer_type="adam", learning_rate=1e-3)

exp_path = save_model(model, metadata={"description": "Steiner Roman demo"})

results = compute_robust_radius(
    experiment_path=exp_path,
    xi_list=[[0.45, 0.45, 0.45]],
    verbose=True,
)
print("robust radius:", results["min_dist"])     # e.g. [0.2284]
print("closest boundary point:", results["closest_sol"])
```

If `min_dist > epsilon`, Algorithm 1 reports numerical robustness for that query. A formal certificate additionally requires complete coverage of candidate nearest points and a validated distance comparison.

### Subprocess isolation

`compute_robust_radius` always runs Julia in a fresh worker process. You do
*not* need to import `juliacall` before PyTorch — the old segfault scenario is
neutralized. Worker stdout/stderr are streamed live to the parent and the
last 80 lines of stderr are surfaced in the exception if the worker exits
non-zero.

Optional kwargs: `num_threads` (`"auto"` by default — uses all cores for
parallel path tracking) and `timeout` (wall-clock seconds before the worker
is killed).

## Reproducing the Paper

| Figure | Command | Notes |
|---|---|---|
| Figure 1 — robust radius on Steiner Roman | `python examples/verification.py` | Trains a degree-2 PNN, estimates the boundary distance for one query, renders the 3D decision boundary + sphere |
| Figure 2 — homotopy continuation paths | `python examples/homotopy_continuation.py` | Pure-Python predictor–corrector demo, no Julia required |
| Figure 6 — Kac–Rice expected real zeros | `python examples/kac_rice.py` | Empirical vs. theoretical `d/√(2d−1)` |
| Constraint section — XOR + det(M) = 0 | `python examples/constraints/xor_quadratic.py` | Projected SGD vs. unconstrained Adam |
| Constraint section — XOR + λ·det(M)² | `python examples/constraints/xor_det_regularizer.py` | λ ∈ {0, 1, 10, 100} sweep |
| Constraint section — Sinusoid + det(A) = 0 | `python examples/constraints/sinusoid_det_constraint.py` | Projected SGD on a sinusoidal boundary |

All example scripts use `Path(__file__)`-based resolution, so they run from
any cwd.

### A note on reliability

The verifier certifies finite continuation endpoints and their real/non-real
status before computing distances. Failed paths, uncertified endpoints, or no
certified real roots raise an error (unknown robustness), never an infinite
robustness radius. Endpoint certification does not prove that all roots were found.

## Manuscript benchmarks

Run these commands from the repository root. The Julia environment is pinned to
the versions used in the experiments (Julia 1.12.5, HomotopyContinuation.jl
2.22.4). The Table 2 rerun used PyTorch 2.14.0 on CPU and NumPy 2.4.6.

### Table 2 — planted counterexamples

```sh
run=benchmark/results/table2
python -m benchmark.train_table2 "$run/models"
julia --project=. --threads=8 benchmark/rerun_table2.jl "$run/models" "$run/verification"
python -m benchmark.summarize_table2 "$run/models" "$run/verification"
```

The training script regenerates the inputs from seeds 42–49 and fits the eight
8-input networks with fixed monomial activations for 5,000 epochs. Each row has
10 candidate planted pairs and 10 clean inputs. The summary checks which planted
perturbations actually change the prediction inside the radius and independently
validates falsification witnesses. It writes `table2.tex`, counts, input hashes,
and per-query decisions under `$run/verification`. Use a fresh run directory
when repeating the experiment.

### Table 3 — runtime across architectures

```sh
run=benchmark/results/table3
julia --project=. --startup-file=no --threads=1 benchmark/runtime_comparison.jl --output="$run"
python benchmark/summarize_runtime.py "$run"
```

The driver defaults to six architectures, five models per architecture, and 20
shared queries. The summary writes `runtime_table.tex` under `$run/summary`.
See [the timing protocol](benchmark/RUNTIME_COMPARISON.md) for the measurement details.

The general-purpose `python -m benchmark.train` and `python -m benchmark.verify`
commands use the separate sweep configured in `benchmark/config.py`.

## Running tests

```bash
pytest tests/ -v
julia --project=. tests/test_hc_certification.jl
julia --project=. tests/test_runtime_metrics.jl
```

The suite imports PyTorch in the test process *before* calling
`compute_robust_radius`, then asserts finite robust radii — the regression
guard that pins the subprocess-isolation contract. Each test costs ≈ 20 s of
Julia + HomotopyContinuation precompile in the worker; the full suite runs
in about 90 seconds.

## ED Degree and ED Discriminant

Julia and Macaulay2 implementations for the algebraic invariants of the
decision boundary:

- `src/ed/ed-degree.{jl,m2}` — number of critical points of `‖x − ξ‖²`
  restricted to the boundary, for a generic `ξ`.
- `src/ed/ed-disc.{jl,m2}` — locus of `ξ` where two critical points coincide
  (the evolute).

These are reference implementations used to validate the verifier; they are
not exercised by `examples/`.

## Citation

```bibtex
@misc{alexandr2026robustnessverificationpolynomialneural,
      title={Robustness Verification of Polynomial Neural Networks}, 
      author={Yulia Alexandr and Hao Duan and Guido Montúfar},
      year={2026},
      eprint={2602.06105},
      archivePrefix={arXiv},
      primaryClass={stat.ML},
      url={https://arxiv.org/abs/2602.06105}, 
}
```
