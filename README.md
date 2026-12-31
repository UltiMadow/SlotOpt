# SlotOpt

**Can we check a packed homomorphic program against its tensor source after the compiler rewrites or removes intermediate layouts?**

SlotOpt is a research compiler and translation validator for packed CKKS programs. It searches layouts, reconstructs intermediate slot mappings when possible, and checks the final computation against a trusted source. A separate Lean 4 checker can compare whole graphs without those mappings.

[阶段总结与阅读顺序](docs/progress.md) · [Latest experiment](docs/phases/37.md) · [First CKKS example](docs/quickstart.md) · [Research roadmap](docs/roadmap-34-38.md)

## A small example

Suppose one result needs the square of a four-slot sum and another needs the sum itself. The compiler may use two rotate-and-add steps and reuse the result. The checker has to account for both outputs, their slot order and any required zero padding. Repeated squaring makes full symbolic expansion expensive. Keeping the normalized operand of each square lets Lean compare many such graphs without enumerating every product.

![Lean stress test across three sum widths and four depths](results/phase37/scaling.svg)

In the [frozen study](docs/phases/37-plan.md), full expansion and the new checker both accepted all **12 tensor programs** from four new source structures compiled by the same Rotom revision. The existing Python block method also accepted all 12. The difference above comes from **controlled scale tests**. A separate algebra control required expansion, so the combined checker falls back on structural disagreement. Two of four upstream fixtures were outside the current input interface.

[Lean proof](proofs/Squares.lean) · [Per-program coverage](results/phase37/held/audit/coverage.csv) · [Resource measurements](results/phase37/held/audit/profiles.csv) · [OpenFHE observations](results/phase37/held/audit/ckks.csv)

## Run from the repository root

For the four-slot example, use Python 3.10+ with no extra packages.

```bash
python3 examples/packed_matvec.py
```

For the tested CKKS environment use Ubuntu 24.04 x86-64, CPython 3.12 and [uv](https://docs.astral.sh/uv/). The following commands check a shared graph, replay the archived Phase 37 decisions and run the regression suite.

```bash
uv venv --python /usr/bin/python3.12 .venv
uv pip install --python .venv/bin/python -r requirements-ckks.txt
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
python -m examples.check_shared
d="$(mktemp -d)"
python -m benchmarks.phase37.run audit held --dest "$d/audit"
python -m unittest discover -s tests
```

The archive audit checks the frozen source tree and replays the recorded evidence. To regenerate the actual Lean decisions and run fresh CKKS inputs, follow the [Phase 37 instructions](docs/phases/37.md). Use the corresponding Git revision to reproduce a frozen study.

## Where to start

| Question | Read | Implementation |
|---|---|---|
| How do rotations, BSGS and key budgets affect a projection? | [Original study](docs/report.md) · [Examples](docs/quickstart.md) | [Scheduling](slotopt/schedule.py) |
| How do we choose layouts across layers and branches? | [DAG search](docs/dag-search.md) · [Context choice](docs/context-aware.md) | [Lowering](slotopt/dag_lowering.py) |
| Which intermediate slots do all consumers need? | [Sums](docs/partial-sum-search.md) · [Shared DAGs](docs/phases/33.md) | [Demand](slotopt/demand.py) · [Recovery](slotopt/shared) |
| What if a layout disappears? | [External programs](docs/phases/34.md) · [Recovery](docs/phases/35.md) | [Regions](slotopt/regions) · [Checked execution](slotopt/execution.py) |
| What exactly has been proved? | [Ideal arithmetic](docs/phases/36.md) · [Scale and scope](docs/phases/37.md) | [Lean](proofs) · [Tests](tests/test_phase37.py) |

**Scope.** The Lean theorems cover typed circuits, integer coefficients and explicit ideal arithmetic laws. The source specification, adapters, serialization and numerical backend remain separate obligations. A Lean acceptance alone does not authorize CKKS execution. The measured numerical errors apply to the tested inputs.

[Study history](docs/phases) · [Experiment drivers](benchmarks) · [Measurements](results) · [Independent repeats](replications) · [Reading list](docs/verified-layout-reading.md)
