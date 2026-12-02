# Architecture runtime comparison

This experiment measures repeated numerical distance-to-boundary queries for untrained cubic networks with three inputs, two hidden layers, and two output classes. All six architectures have degree-nine boundaries. One input-parameter solver is prepared once for each real network and reused for all its query inputs. The manuscript table reports only repeated-input solve times; architecture setup, model transfers, prepared-solver construction, compilation, warmup, and any fresh-start diagnostics remain in the reproducibility records rather than appearing as timing comparisons in the paper. The comparison concerns the specified continuation workflow; it does not establish a runtime law for arbitrary verification methods or a benefit in trained classification performance.

| Hidden widths | ED reference | Basis |
| --- | ---: | --- |
| `[3,1]` | 63 | Bottleneck proposition: `9*(1+2+4)` |
| `[2,2]` | 81 | Wide formula after reduction to effective input dimension two |
| `[2,3]` | 81 | Manuscript Table 1 numerical reference; also the same effective-dimension reduction |
| `[3,2]` | 333 | Manuscript Table 1 numerical reference |
| `[3,3]` | 657 | Wide proposition: `9*(1+8+64)` |
| `[4,3]` | 657 | Wide proposition: `9*(1+8+64)` |

For a rank-two first layer, an orthogonal input change makes the boundary a cylinder over a network in two inputs. The unused coordinate has its unique distance-critical value equal to the corresponding query coordinate, so it adds no critical points. This explains the effective-dimension reduction. The numerical starting fibers are acquired independently without supplying these reference counts as stopping targets.

The repository README gives the full Table 3 commands. For a smaller run,
choose a new output directory and use `--models=1 --queries=2 --diagnostic=false`.
An optional subset such as `--architectures=3_3,4_3` retains the canonical
architecture seed indices.

## Numerical formulation

The system is the gradient in `(x, lambda)` of

```text
sum((x - u)^2) + lambda * g(x; theta),
```

the same Lagrangian convention used by `src/hc/EuclideanHC.jl`. Network weights and biases remain symbolic parameters, preserving their architecture-induced coefficient relations. Each real model uses weights drawn independently from `N(0, 1/fan_in)` and biases from `N(0, 0.25^2)`, with fixed cubic activations. Each boundary is divided by its own positive expanded coefficient norm, following the same normalization rule for every model. Our explicit coefficient-vector expansion is used only to compute this scalar and diagnostics; the tracking target is the system parametrized by network weights. HomotopyContinuation may also expand expressions internally during system preparation.

The driver constructs one generic numerical base fiber per architecture using joint weight/input monodromy. No known solution count is supplied as a stopping target. It reports the heuristic stopping status and the observed count, then validates the recovered endpoints. A separately timed parameter homotopy transfers this fiber to each real model at the same complex base input. Each of the 20 real query inputs is then reached from that fixed model fiber. The complex base input avoids forcing a path to stay in the real input space.

After transferring the starting fiber to a real network, the driver prepares one reusable input-parameter solver for that network. Preparation occurs before warmup and is recorded separately. Every measured input reuses that solver and starts from the same fixed model fiber at the complex base input. The generic family initialization, model transfers, prepared-solver constructors, and one warm-up query per model are separate from measured query times. The selected architecture order rotates between model replicates and is reversed for even replicates; five models across six architectures do not form a fully position-balanced design. The solver uses one Julia thread and one BLAS thread; seeds, raw model arrays, inputs, software versions, CPU model, source hashes, and manifest hash are recorded. The `[3,1]` boundary has three generic cubic components over the complex numbers; joint network/input monodromy, including output-bias variation, is used to acquire solutions across components before input-only reuse.

## Measurements and interpretation

`records.jsonl` retains every logged attempt, including failures. Query timing directly measures use of the prepared solver: parameter updates, RNG reseeding, continuation, root checks, endpoint certification, and the numerical minimum distance. It excludes the prepared-solver constructor, prior architecture/model construction, numerical starting-solution acquisition and transfer, warmup, and output serialization. No preparation time is estimated or subtracted afterward. Each input still incurs the normal work of resetting and using the prepared solver. Solve and certification times, residual compilation time, accepted/rejected tracking steps, actual paths tracked, finite endpoints, certified real/nonreal roots, and error statuses remain available separately.

Schema version 2 records `timing_protocol="reused_solver"` in metadata. Each `model_solver_prepare` record contains its architecture, model ID, `prepare_wall_s`, included `compile_s`, status (`solver_prepared` or `solver_prepare_error`), and `solver_reuse_id`. Query records carry that reuse ID and `prepared_solver_reused=true`; `solver_seed` identifies the constructor seed and `query_rng_seed` records the query's RNG reseeding value. Preparation statuses and costs are summarized in CSV and methods outputs, with no numerical preparation comparison in the manuscript tables. The summarizer checks that each reused query identifies a successfully prepared solver for its architecture/model.

The model is the replication unit. The main time statistic is the median of the five model-level median times, with their range. Pooled medians/IQRs are descriptive secondary statistics. Passed attempts, failures, missing planned queries, and model initialization failures are reported explicitly. A numerical endpoint check is not a proof of complete base-fiber coverage or a formal robustness certificate.

The optional fresh-start diagnostic (`--diagnostic=true`) runs the expanded Float64 polynomial through the default polyhedral solver for the first model of each architecture, after a separate diagnostic warm-up. It is disabled in the expanded comparison and excluded from the manuscript table. Unresolved paths are not relabeled as paths to infinity. Independently rounded expanded coefficients can perturb the exact architectural constraints; no unresolved path is assumed to diverge unless reported as such by the solver.

The `[2,2]` and `[2,3]` networks' first affine maps have rank at most two, so their boundaries depend on only two affine input combinations. Equal-reference comparisons `[2,2]` versus `[2,3]` and `[3,3]` versus `[4,3]` also show variation in architecture at fixed ED reference. The comparison studies architectural effects at fixed ambient input dimension and polynomial degree; it does not isolate ED degree from all other geometry or evaluation costs.

## Files

- `metadata.json`: protocol, shared inputs, environment, versions, and source hashes.
- `models.json`: sampled network weights, biases, and output scaling.
- `family_initialization.json` and `family_*_roots.json`: cold initialization timing and numerical start fibers.
- `records.jsonl`: measured queries, initialization, once-per-network solver preparation, warmups, and fresh-start diagnostics.
- Summary exports: `per_query.csv`, `per_model.csv`, `summary.csv`, `runtime_table.tex`, `runtime_table.md`, and `methods.txt`.
