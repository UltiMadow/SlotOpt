# SlotOpt

**How should a CKKS implementation pack inputs and reuse rotations across the Q, K and V projections of a Transformer?**

SlotOpt compiles linear maps with encrypted inputs and plaintext weights into rotations, products and additions. Run the same graph on NumPy or OpenFHE, verify fixed rational instances exactly, and compare CPU timings under different input layouts.

**[Read the technical report](docs/report.md)** · [Raw data](results) · [Phase plans and results](docs/phases)

## Can we check the result when an intermediate layout disappears?

[Phase 34](docs/phases/34.md) captured paired Rotom programs and compared
two independent HEIR reductions. In one pinned build, a row sum plus a
column sum compiled to the same final module as twice the column sum.
An impulse at (0, 1) distinguishes their source semantics.

[Phase 35](docs/phases/35.md) recovers witnesses for sums, square
boundaries and weighted reads. It verified all 127 standard development
inputs in a 149-case ledger. A simple binary composition verified 99.
The checked OpenFHE runs used the original tensor source as the reference.

[Phase 36](docs/phases/36.md) adds a separate [executable Lean checker](proofs/Ideal.lean).
It compares ordered outputs symbolically and proves that acceptance
implies equality for every input under explicit ideal arithmetic laws.
The proof covers the typed circuits. Export and approximate CKKS execution
remain outside the theorem.

With the project environment active, run the checked CKKS example and
rebuild the Lean comparisons using Lean 4.19.0 as described in Phase 36.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m examples.check_shared
d="$(mktemp -d)"
python -m benchmarks.phase36.run "$d/checked"
diff -r results/phase36 "$d/checked"
```

[Coverage](results/phase35/coverage.csv) · [Lean comparisons](results/phase36/summary.csv) · [Theorem dependencies](results/phase36/axioms.txt) · [Research roadmap](docs/roadmap-34-38.md)

## Where does a shared layout conversion end?

A rotation can feed several readers while other paths bypass it.
[Phase 33](docs/phases/33.md) searches for registers that every relevant
path must cross, reconstructs the slots each reader needs and checks the
mapping from interleaved instructions to a verified execution order.
On 48 held-out graphs with two schedules each, the full method verified
both schedules for 48 graphs. Picking the latest common ancestor worked
for 20. The study combines 24 controlled graphs using Rotom relayout
kernels with 24 synthetic graphs containing copies and padding.

Recover the [two shared boundaries](results/phase33/join.svg), replay the
register mapping and execute the verified program in the CKKS environment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d="$(mktemp -d)"
python -m examples.shared_dag "$d/demo" --demo join-16-2/interleaved
python -m examples.shared_dag "$d/demo" --demo join-16-2/interleaved --replay
python -m slotopt.execute "$d/demo"/{source,program,witness}.json --depth 3
```

[Recovery by graph](results/phase33/audit/coverage.csv) · [Mutation results](results/phase33/audit/mutations.csv) · [OpenFHE runs](results/phase33/ckks.json)

## Can two readers share a conversion safely?

[Phase 30](docs/phases/30.md) distributed masked rotations into selected
downstream weights. The 756 checked rewrites produced no model wins over
the existing DAG optimizer on 36 development graphs. [Phase 31](docs/phases/31.md)
proves the local algebra in [Lean](proofs/Absorption.lean) and independently
reconstructs the origins of 920 rewritten reads.

[Phase 32](docs/phases/32.md) recovered the hidden cut and layout in 310
controlled forks built from Rotom relayout kernels. The checker rejected
all 1,240 output-changing edits. Try recovery without passing the original
witness, then run the newly verified tape with OpenFHE.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d="$(mktemp -d)"
python -m slotopt.relayout examples/phase32/fork/{source,program}.json "$d/recovered"
python -m slotopt.execute "$d/recovered"/{source,program,witness}.json --depth 2
```

[Recovery data](results/phase32/checked/coverage.csv) · [Error injection](results/phase32/checked/mutations.csv) · [Research roadmap](docs/roadmap-30-34.md)

## Does a plan survive recalibration?

[Phase 29](docs/uncertain-cost.md) keeps nondominated cost vectors while
planning one verified deployment for multiple price scenarios. Against
the latest calibration it saved backend time consistently on 1 of 12 new
generated graphs. Four comparisons were inconclusive and seven chose the
same program. Both policies also agreed on four tiny BERT fragments.
After including compilation, no gain was stable across both runs.

[Paired intervals](results/phase29/intervals.svg) · [Reproduction](docs/phases/29.md) · [Next research questions](docs/roadmap-30-34.md)

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m examples.robust artifacts/mix29 --demo mix-64 --execute
```

## Which context should a DAG use?

[Phase 28](docs/context-aware.md) jointly selects layouts, BSGS widths and
a single calibrated CKKS context. On 12 generated DAGs it saved a median
15.32% and 15.03% online against optimizing at depth 4 and shrinking afterward.
Starting at the shallowest feasible context matched every selected deployment
on those cases. On a separate 18-case width sweep, buying one extra level for
layout conversion won in three cases, with identical deployments in the other
15. See [reproduction](docs/phases/28.md) and [paired measurements](results/phase28/analysis/paired.csv).

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m examples.contextual artifacts/fork28 --demo fork-b1 --calls 100 --execute
```

## Does lowering multiplication depth speed up CKKS?

[Phase 27](docs/held-evaluation.md) evaluates two held-out tensor templates
compiled with Rotom. Of 28 logical cases, 24 compiled and passed both validators
and an independent output check. Only 7 compiled directly in the original spelling.
Fusion and joint search emitted identical programs on all 24.

Deleting one mask lowered depth from 3 to 2. With a shared depth-3 context,
12 programs ran consistently slower than their originals and 12 were inconclusive.
An exploratory test using a separate depth-2 context for the optimized program
saved a median 20.66% and 21.03% across graphs in two runs on the same machine.
This requires compatible new inputs and keys. See the [paired data](results/phase27/analysis/paired.csv),
[setup costs](results/phase27/service/service.csv) and [reproduction instructions](docs/phases/27.md).

## Where did an external program go wrong?

[Phase 26](docs/external-validation.md) checks 37 direct layout conversions,
14 upstream Rotom cases and 76 generated development graphs. The following
example changes a rotation from 8 to 4. The diagnostic command exits 1 and
traces a wrong public slot to register 7. Try it from the project root.

```bash
python -m benchmarks.phase26.diagnose examples/phase26/wrong-rotation \
  --reference examples/phase26/wrong-rotation-reference
python -S -m slotopt.replay examples/phase26/wrong-rotation-reference/{source,program,witness}.json \
  --strategy memo --stats
```

Memoization helps repeated uses of the same slot relative to the same
parent. It costs more on the small external examples here, so ordinary
path checking remains the default. Three final plaintext additions use
a separate verification-only adapter.

[Coverage](results/phase26/checked/coverage.csv) · [Failures](results/phase26/checked/diagnostics.json) · [Costs](results/phase26/optimized/times.csv) · [Reproduction](docs/phases/26.md)

## Can we discover reusable partial sums?

[Phase 25](docs/partial-sum-search.md) automatically reconstructs the
14-instruction two-output program from its 25-instruction seed. Changing
the order of the first reduction tests whether sharing depends on an
identical instruction prefix. Try it with the project environment active.

```bash
d="$(mktemp -d)"
python -m slotopt.optimize_sums examples/phase25/fork64-reordered-seed "$d/winner"
python -S -m slotopt.replay "$d"/winner/{source,program,witness}.json
python -m slotopt.execute "$d"/winner/{source,program,witness}.json --depth 3
```

The [Lean 4 proof](proofs/SlotDemand.lean) covers backward demand and
conditional mask erasure, including read rewiring on a specific shared
suffix. The Python search is bounded. Forward fusion and post-selection
matched its selected programs on all 16 development and control graphs.

[Walkthrough (Chinese)](docs/partial-sum-search.md) · [Counts](results/phase25/comparison.csv) · [Reproduction](docs/phases/25.md) · [Proof check](results/phase25/lean.txt)

## Can the checker verify a sum without weight instructions?

[Phase 24](docs/unit-sums.md) tracks how often each logical input
reaches a promised slot through rotations, additions and binary masks.
The new opt-in `sum` rule accepted all 11 archived Rotom development
programs and the two safe mask deletions. It rejected all 61 deletions
that changed a public output. Ordinary weighted blocks still require labels.

Try the same 64-slot reduction with a second consumer. The middle replay
should exit with status 1 and trace an unspecified read to `r4[1]`.
The last program reuses the other branch's partial sums.

```bash
python -S -m slotopt.replay examples/phase24/sum64/{source,program,witness}.json
python -S -m slotopt.replay examples/phase24/unsafe/{source,program,witness}.json
python -S -m slotopt.replay examples/phase24/shared/{source,program,witness}.json
```

[Proof and walkthrough (Chinese)](docs/unit-sums.md) · [Reproduction](docs/phases/24.md) · [Ideal audit](results/phase24/audit.json) · [OpenFHE runs](results/phase24/ckks.json)

## Which cleanup masks survive compilation?

In [Phase 23](docs/phase23-study.md), we tested 63 individual mask
deletions on 11 small upstream Rotom graphs. Two preserved all outputs.
Both came from consecutive sums. A forward fusion rule produced the same
programs as backward demand on all 87 exact cases, including 76 generated
microbenchmarks. The two larger convolution examples needed their final
masks. These results concern ideal slot semantics and structural costs.

[Two-page brief](output/pdf/phase23.pdf) · [Slot trace](results/phase23/slot-demand.svg) · [Data](results/phase23/cases.csv) · [Reproduction](docs/phases/23.md)

## Can a compiler safely skip unused copies?

The [Phase 22 evaluation](docs/evaluation.md) tests which intermediate
slots can be left unspecified while preserving **every** public output.
At width 128, pruning reduced the matched four-copy median from 188.83 to
158.60 ms. A hand two-copy kernel took 150.86 ms. Adding a complementary
consumer restored all obligations in the small control.

[Repeat the study](docs/phase22-reproduction.md) · [Paired results](results/phase22/paired.svg) · [Clean repeat](results/phase22/repeat)

**After Phase 22** · [Research review](docs/research-round2.md) · [Reproducible examples](docs/round2-probes.md) · [Phases 23–28](docs/roadmap-23-28.md) (Chinese)

The same pruned 128-wide program also passes validation when its unspecified
intermediate slots are required to be zero. Phase 23 asks when
leaving slots unspecified saves work beyond zero filling, mask folding
and alternative layouts, especially after a segmented sum.

Try the intentionally incorrect [two-consumer example](examples/phase22).
This command should exit with status 1 and identify a read of an
unspecified slot in node 4.

```bash
python -S -m slotopt.replay examples/phase22/{source,program,witness}.json
```

## From slot contracts to graph optimization

**Cross-layer work.** [Phase 17](docs/phases/17.md) adds a packed output interface,
slot contracts and backward dependency checks. Run `python -m examples.ffn_layout_probe`
to see how a missing tile carry or an extra consumer can expose unspecified slots.
[Phase 18](docs/phases/18.md) checks the actual instructions, weight substitutions
and block interfaces of a linear–square–linear graph, including residuals and forks.
The [worked example and soundness argument](docs/compositional-validation.md)
cover ideal slot arithmetic. Replay the four-slot example without site-packages.

```bash
python -S -m slotopt.replay examples/phase18/source.json examples/phase18/program.json examples/phase18/witness.json
```

[Phase 19](docs/phases/19.md) runs that very target on OpenFHE after validation.
The [execution notes](docs/checked-execution.md) explain the register checks,
trace and numerical limits. With the CKKS environment active, run this from
the repository root to evaluate the hand example on encrypted inputs 2 and 1.

```bash
python -m slotopt.execute examples/phase18/source.json examples/phase18/program.json examples/phase18/witness.json --input '[[2],[1]]'
```

[Phase 20](docs/phases/20.md) chooses layouts, conversions and BSGS widths
across a whole chain. On a banded 128-wide chain, writing shifted copies
directly saved 22.34% in median online time relative to greedy selection.
On both BERT FFNs the two policies chose the same program. See the
[worked example and optimality proof](docs/chain-search.md) for the
fixed-cost model, the key budget and a measured counterexample.
Try the 8-wide example with a fresh output directory.

```bash
python -m slotopt.chain examples/phase20/source.json results/phase20/calibration.json artifacts/chain-demo --widths 2 3 4 --reserve 1
python -m slotopt.execute artifacts/chain-demo/{source,program,witness}.json --depth 4
```

[Phase 21](docs/phases/21.md) extends layout selection to residuals,
shared producers, joins and multiple outputs. On an 8-wide skip connection,
retaining the skip layout reduced median time by 19.90% against a
last-output-only merge. The [worked DAG example](docs/dag-search.md)
traces the actual registers and explains how shared computations are
validated independently. Replay a [Rotom conversion](examples/phase21/rotom)
without installing the external compiler.

```bash
python -m slotopt.dag examples/phase21/fork/source.json artifacts/fork-demo --widths 2 3 4
python -m slotopt.execute artifacts/fork-demo/{source,program,witness}.json --depth 4
python -S -m slotopt.replay examples/phase21/rotom/{source,program,witness}.json
```

**What if the input is already encrypted?** On eight positions from a public 128-wide BERT checkpoint, [shifting four complete input tiles](docs/phases/09.md) reduced median time by **22.5% (1.29×)** compared with packing the three matrices side by side. The [paired study](docs/phases/13.md) charged each path for returning three replicated outputs. Every plan received the same ciphertext and used [hoisted rotations](docs/phases/07.md).

| Server strategy | Median online ms | Rotation offsets | Product levels |
|---|---:|---:|---:|
| Shared BSGS | 727.61 | 26 | 1 |
| Side-by-side QKV, faster of two widths | 286.18 | 24 | 2 |
| Grouped shifted tiles | **221.77** | **14** | 2 |

The [clean rerun on the same CPU](docs/phases/14.md) measured 288.45 ms versus 223.50 ms, again 1.29×. These single-threaded measurements cover the linear parts of Q, K and V. They exclude client work, network transfer and attention. All implementations are local. See [prior work and baseline definitions](docs/phases/13.md), [key sizes](docs/phases/08.md) and the [client packing experiment](docs/phases/05.md).

**When do the copies fit?** In a [held-out capacity study](docs/phases/10.md) at width 256, four tokens allowed four copies and a 3.49× speedup. Eight tokens allowed two copies and a 1.90× speedup. Sixteen tokens filled the 4,096 slots, leaving room for one copy only.

**What if there are four projections?** With four available tiles, the side-by-side control can assign a different matrix to every tile. In a [synthetic comparison](docs/phases/16.md) the time ratio fell from 1.27–1.29× for three outputs to about 1.02× for four. The four-output interquartile ranges overlap.

**How well did the scheduler choose?** The [policy study](docs/phases/11.md) compared eight selection rules across five workloads. Joint search and tuning the layout first chose the same schedules. The model found the fastest observed median in both small exhaustive studies, but underestimated absolute latency across all 120 tested plans.

## 1. Compare integer layouts

Python 3.10 or newer is sufficient. No packages or keys are needed.

```bash
python3 examples/packed_matvec.py
```

For a four-dimensional input, the program checks that three layouts produce the same logical output, `[30, 70, 110, 150]`. The printed intermediate values illustrate how to reduce four products into a dot product.

| Schedule for one 4 × 4 matrix | Logical input slots | Ciphertext–plaintext products | Nonzero rotations | Output layout |
|---|---:|---:|---:|---|
| Separate row dot products | 4 | 4 | 8 | Four vectors, one scalar replicated in each |
| Columns packed in four blocks | 16 | 1 | 2 | One vector with four copies of the result |
| Cyclic diagonals | 4 | 4 | 3 | One vector with the four outputs |

These are operation counts for the illustrated algorithms. The input is assumed to arrive in the specified layout. The counts exclude packing, output conversion and communication. More logical slots do not imply a proportional increase in ciphertext size. A fair benchmark must state the physical slot capacity and the required output format.

## 2. Trace an encrypted dot product

The [OpenFHE wheel](https://pypi.org/project/openfhe/1.6.2.0.24.4/) used here was tested on Ubuntu 24.04 x86-64 with CPython 3.12. For a fresh checkout with [uv](https://docs.astral.sh/uv/) installed, run the setup once.

```bash
uv venv --python /usr/bin/python3.12 .venv
uv pip install --python .venv/bin/python -r requirements-ckks.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -v
```

With that environment in place, run either example input.

```bash
.venv/bin/python examples/ckks_dot.py
.venv/bin/python examples/ckks_dot.py --x 0 0 1 0
```

The plaintext row is always `[1, 2, 3, 4]`. The two expected dot products are 30 and 3, respectively, each replicated in all four logical slots. Each run uses fresh keys. For this local diagnostic the client decrypts each intermediate after evaluation and checks every slot against an independent arithmetic reference. The absolute tolerance of `1e-6` is specific to these small inputs. No keys are saved. This trace is for correctness checks only.

## Project notes

- [学习清单与第一个矩阵乘法例子](docs/learning-path.md)
- [研究路线、实验基线与验收条件](docs/research-plan.md)

## 3. Choose a schedule

The first command minimizes rotations under an offset budget. The following two compare encrypted input layouts using an ordinary-rotation calibration. The last searches the BERT shape with [hoisting costs](docs/phases/11.md). It uses only the public shape and primitive cost estimates. Calibrate locally before using a timing model for deployment.

```bash
.venv/bin/python -m slotopt --n 16 --max-offsets 6 --verify
.venv/bin/python -m slotopt --n 16 --fixed --verify --design results/phase4/n16-b1/design.json
.venv/bin/python -m slotopt --n 64 --fixed --gather-width 8 --design results/phase4/n64-b1/design.json
.venv/bin/python -m slotopt --n 128 --batch 8 --fixed --shifted --gather-width 11 --design results/phase11/design.json --verify-routes
```

The initial scope covers a single client, an honest-but-curious evaluator, public matrix dimensions and server-side plaintext weights. The [scheduler](docs/phases/04.md) compares the online costs of different input layouts.

## 4. Check a compiled schedule

- `--verify` checks every input coefficient for a [small fixed integer instance](docs/phases/03.md).
- `--verify-routes` checks [labelled weights and source features](docs/phases/12.md) at every output slot. It works at the BERT dimensions without downloading the model.
- `python -m benchmarks.routes` also checks the concrete weight substitutions for the phase 10 and 11 schedules. Add `--controls` to check the [16 schedules in the side-by-side comparison](docs/phases/15.md), including output separation and broadcast. Follow the [checkpoint setup](docs/report.md#reproduction) first.

These checks cover ideal slot arithmetic. The CKKS benchmarks measure numerical error independently.

## 5. Reproduce the evidence

After base setup, compare the published measurements with a [second run from a clean checkout](docs/phases/14.md). This reads local CSVs and manifests. It requires neither the BERT checkpoint nor a long timing run.

```bash
.venv/bin/python -m benchmarks.compare --output artifacts/comparison.json
```

To repeat all the experiments with fresh keys, install the optional dependencies and fetch the pinned public checkpoint as shown in [Reproduction](docs/report.md#reproduction). Then run `.venv/bin/python -m benchmarks.reproduce --output artifacts/new`. Choose a fresh output path each time.
