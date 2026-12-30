# Translation validation for cross-layer layouts in packed CKKS

**SlotOpt · Phase 22 · Evaluation report**

[Protocol](phases/22.md) · [Reproduce the study](phase22-reproduction.md) · [Data](../results/phase22) · [Independent repeat](../results/phase22/repeat)

## Abstract

A packed program can compute several copies of each logical feature even
when later instructions read only some of them. We evaluate a compiler
pass that removes whole plaintext products serving unused copies and
supplies a witness for independent validation. On a structured 128-wide
map, the pass reduced products from 48 to 40 and checked online time from
188.83 to 158.60 ms. A hand two-copy layout took 150.86 ms. A second
consumer requiring the omitted slots eliminated the opportunity. On small
programs and conversions from another compiler, exact polynomial comparison
identified 154 semantically wrong instances. The checker rejected every
one, along with 11 of 92 equivalent instances. These results support
a replayable, per-program check of which copies an
optimization may omit, including the point where adding a consumer makes
a previously valid omission incorrect.

## 1. Question and relation to prior work

[HElayers, §4.4](https://petsymposium.org/popets/2023/popets-2023-0020.pdf#page=6)
models unknown values in tiled tensors. [Rotom, §4](https://www.usenix.org/system/files/usenixsecurity26-chen-edward.pdf)
selects tensor layouts and aligns kernel inputs.
[Porcupine](https://arxiv.org/abs/2101.07841) synthesizes verified HE kernels.
[Tensor-language translation validation](https://research.google/pubs/translation-validation-of-tensor-programming-languages/)
also motivates checking individual translations. None of unknown slots,
automatic layout choice, dynamic programming or translation validation
alone is a priority claim here.

Our question is whether an independently replayed proof obligation can
follow **actual reads of physical copies through a square and all its
consumers**, including shared registers, while keeping all public outputs
fixed. A useful result has to establish that work disappears, that all
observable outputs remain correct, and that a new read reverses permission
to omit the work. We also test how much of the checker transfers to
externally generated circuits. The data establish feasibility on the
tested language. Establishing a general advantage over another compiler
would require matched external baselines beyond this study.

## 2. What is proved and what is measured

**Conditional argument.** For a given register and set of demanded slots,
walk backward through the physical instructions. A rotation applies the
inverse index map to the demand, addition sends it to both operands,
square preserves it, and a plaintext product passes through only positions
with nonzero coefficient. Union the demands from every use. Each rule
preserves the property that agreement on the propagated input slots implies
agreement on the demanded outputs. Reverse topological induction gives this
property for the full graph. For the supported diagonal producer, an entire
product with zero coefficients at every demanded term position contributes
zero to every demanded sum. Omitting it and regrouping the sums preserves
the ideal result. The [pass](../slotopt/copies.py) keeps a real term even
for an all-zero observable contribution.

The [checker](../slotopt/validation.py) replays the emitted instructions
and witness independently of the demand pass. It checks constant binding,
slot identities, multiplicity, shared origins, alignment and ordered
outputs. It rejects live reads of unconstrained slots. See the
[block argument](compositional-validation.md) and the
[shared-register argument](dag-search.md). The argument assumes correct
checker implementation, a trusted source, fixed shapes and exact slot
arithmetic. It is a paper argument without a machine-checked proof.

**Search claim.** With fixed node order, finite candidate set, static
sharing rules, fixed prices and the full future-relevant frontier state,
DP minimizes modeled cost. Exhaustive agreement tests the implementation.
The timing pool includes only selected programs. There is no claim of
minimal wall-clock time.

**Measurements.** OpenFHE errors, memory, key sizes, online savings,
oracle outcomes and external support are observed values. Dispatch checks
bind Python operations to the accepted target. Trust in the underlying
library and machine remains. No bound on general CKKS approximation error,
model accuracy or behavior of a remote evaluator follows.

## 3. Protocol

The [configuration](../benchmarks/phase22/protocol.json) pins the base
revision, price-table hashes, model digest, shapes, random seeds, depth,
limits and repetitions. The [selection file](../results/phase22/selection.json)
bound source, target and witness digests before online execution. The
runner verifies those digests. Prior phases informed the design. The
protocol was recorded locally before measurement and published with the
results. It was not externally preregistered.

- **Platform.** Intel Core Ultra 9 285H, WSL2 Linux, Python 3.12.3,
  NumPy 2.6.0, OpenFHE Python 1.6.2.0.24.4 and safetensors 0.8.0.
  OMP and OpenBLAS each use one thread. CKKS uses depth four and
  FLEXIBLEAUTOEXT with 64 or 4,096 slots. Public input and each output
  are four periodic copies in one ciphertext. No comparison crosses a
  shape or context.
- **Cases.** Small graphs have n=8 and B=2. Large graphs have n=128 and
  B=8. Synthetic weights use uniform draws in [−0.1,0.1] and the supports
  specified below. Rerun means a fresh checkout of the staged files, a
  separate offline-installed Python environment, new keys and ciphertexts,
  and the same logical seeds on the same machine. We did not pool the runs.
- **Measurement.** Warm up each unique program once. In each of 15 rounds,
  encrypt one freshly drawn input and shuffle the distinct programs.
  Time only the checked, hoisted execution. Key generation, encoding,
  search, validation, encryption, decryption and reference comparisons
  are outside the timer. A repeated digest reuses its measurements.
  Each run has 32 policy entries, 21 distinct programs and 315 timed calls.
- **Diagnostics.** A separate local evaluation of the same instructions
  retains intermediate registers for measuring promised slots on the
  warmup input. Its release schedule differs and it is excluded from
  latency. Free slots are recorded separately. All public slots are
  checked after every timed call. Isolated worker processes serialize
  each offset set's rotation keys and retain only the byte count.
- **Statistics.** Tables show medians of individual program times.
  Percentage reduction = 100 × (1 − selected median / baseline median).
  For paired uncertainty, subtract selected time from control time
  within round and report the median difference and its percentile
  interval from 10,000 paired bootstrap resamples. These two statistics
  can differ. Intervals are descriptive, conditional on one machine and
  workload, with no multiplicity correction. Equal program digests
  supply no independent evidence of a tie.

## 4. Can unused copies be omitted?

Let H=WX, Z=H² and Y=UZ, with elementwise square. The producer W uses
cyclic offsets 0 through max(1,n/32)−1. The first U uses offsets in the
first and third quarters. Its diagonal is present, so every logical
feature is used. The second consumer, when present, uses the other
quarters. All arithmetic outside the producer, including output order,
is fixed within the strict versus demand comparison.

For four shifted copies let h=n/4. At output row i a folded consumer
reads physical rows tn+i+k for k from 0 to h−1. The cyclic distance of
the physical feature read from i is k plus h times the *actual input
tile*, modulo n. This includes a possible carry into the next tile.
Only reads from tiles 0 and 2 have nonzero coefficients for the first U.
The pass infers the live slots from actual operations, without using
the quarter rule. The two hand controls compile full periodic or two-copy
representations with the same BSGS widths (2 or 8). All four options are
direct kernels. None is charged for artificial unpacking.

| Case | Full four-copy | Demand four-copy | Full periodic | Full two-copy |
|---|---:|---:|---:|---:|
| 8, one consumer | 50.355 | 32.721 | **24.756** | 28.579 |
| 8, two consumers | 62.809 | 62.809 | 41.644 | **41.609** |
| 128, one consumer | 188.825 | 158.603 | 229.079 | **150.857** |
| 128, one consumer, repeat | 194.532 | 162.156 | 225.307 | **155.699** |

Times in ms. At n=8 the one-consumer demand program improved by 35.02%
and 36.55% across the two runs relative to the full four-copy control.
At n=128 the reductions were **16.01% and 16.64%**. The first run saved a
median paired 31.50 ms [27.99, 32.45] against the matched control. Demand
lost a median paired 5.60 ms against two copies [−7.98, −1.40] for the
signed savings. The two-copy kernel also required fewer offsets.

| n=128 | Products | Rotations | Offsets | Rotation-key bytes | Peak live | Depth |
|---|---:|---:|---:|---:|---:|---:|
| Full four-copy | 48 | 18 | 15 | 94,399,751 | 13 | 3 |
| Demand four-copy | 40 | 16 | 13 | 81,813,279 | 13 | 3 |
| Full two-copy | 40 | 15 | 12 | 75,520,043 | 13 | 3 |

The pass omitted complete producer diagonals. It saved no masks or
multiplicative levels here. It freed 2,048 of 4,096 positions at each
private boundary. At n=8 the complementary consumer restored all 64
obligations. Strict and demand emitted identical programs. This is the
intended negative control. The special pass currently applies to the
direct linear–square–linear family. It is evaluated separately from
frontier DP. Integrating its candidates into the general search remains
future work.

![Median paired savings with two independent measurements per comparison](../results/phase22/paired.svg)

## 5. Does the checker distinguish wrong, equivalent and unsupported inputs?

Use exact sparse polynomial maps of every public output, treating finite
binary64 constants as exact rationals. The [oracle](../benchmarks/polynomials.py)
does not use the witness or validation rules. The local set contains four
originals, edits per instruction, swapped additions, stale labels, reversed
outputs and an intentionally stale branch obligation. The external set
uses the pinned [Rotom lowering](https://github.com/cmu-cryptosystems/Rotom/blob/e5823caf010690de425d0729f2f9b4bc4ac4af23/lower/lower_conversion.py).
Each supported conversion has one original and one edit removing the first
active bit in a mask. The conversion set is inherited from Phase 21. The
mutations add a new diagnostic, without increasing the external operator
coverage.

| Corpus | Equal accepted | Equal rejected | Different accepted | Different rejected | Unsupported |
|---|---:|---:|---:|---:|---:|
| [Local](../results/phase22/local.json) | 44 | 11 | 0 | 117 | 0 |
| [External](../results/phase22/external.json) | 37 | 0 | 0 | 37 | 2 |
| Total | 81 | 11 | 0 | 154 | 2 |

All 41 supported originals passed. Of 51 equivalent local edits, 40
passed. Nine rejections were edits to the witness alone. One changed
an unobservable coefficient but broke constant binding. One swapped
the ordered arguments of a residual addition. The latter two show
that even a functionally equivalent target can be outside the proof
rules. There were no UNKNOWN results in this corpus. The two unsupported
probes (multiple ciphertexts and subtraction) stopped at the adapter.
The absence of observed false acceptance is a regression result on these
specific edits. It cannot establish soundness by itself.

**Reproducible failure.** Reuse the one-consumer optimization after
adding the complementary second consumer. The [saved triple](../examples/phase22)
fails at source node 4, output slot 0, register 15, input slot 16. The
new branch reads an unconstrained location. Independently, the second
public output's slot 0 has lost a nonzero coefficient of input variable
4 squared. The first public output still agrees. Checking only that first
output would miss the bug.

## 6. Does composition scale?

Run the two methods in separate Python processes on identical decoded
triples. Dense positive integer maps alternate with one or two square
layers at batch one. A chain with s squares has s+1 linear maps.
The degree is 2 or 4. Each process uses a 768 MiB virtual-address limit.
Each invocation has six seconds. Medians cover three successful calls,
excluding loading. Peak Linux RSS includes the interpreter and documents.
A failed cell stops at the first cap. A timeout and an out-of-memory
outcome are censored observations. Neither is an inequivalence verdict.

| n | Squares | Block ms | Exact ms or limit | Peak RSS MiB, block / exact |
|---:|---:|---:|---:|---:|
| 2 | 1 | 0.133 | 0.078 | 16.9 / 16.8 |
| 8 | 1 | 0.663 | 1.847 | 16.9 / 16.9 |
| 32 | 1 | 7.322 | 452.577 | 17.2 / 177.0 |
| 64 | 1 | 27.905 | memory | 18.9 / 762.6 |
| 16 | 2 | 2.792 | 1,792.685 | 16.9 / 581.3 |
| 32 | 2 | 9.746 | timeout | 17.6 / 330.5 |
| 128 | 2 | 160.022 | timeout | 32.0 / 150.3 |

[All 14 cells](../results/phase22/scaling.json) and the
[repeat](../results/phase22/repeat/scaling.json) have identical completion
patterns. The block checker accepted 14. Exact expansion completed nine,
all equal. It timed out four times and hit the memory cap once. At n=128
with two squares the repeat took 159.277 ms for block validation. Small
linear combinations can favor the exact oracle. This comparison concerns
the bundled expansion implementation and gives no lower bound for other
equivalence methods.

## 7. How much comes from search and sharing?

New synthetic weights reuse the earlier graph shapes. The skip is
H + U(H²), H=WX. The small fork returns UH and VH. The large fork returns
U(X²) and V(X²). The [BERT weights](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f)
supply the first 128→512→128 FFN in an input residual with square and no
biases. These inputs are synthetic. The result says nothing about model
accuracy. DP and greedy have the same candidate pool. Canonical restricts
placement to periodic or contiguous packed. Private DP reoptimizes without
sharing converted or rotated results. Fixed-off keeps the DP choices and
removes that reuse. Hoisting remains active throughout.

| Case | Feasible plans | Canonical | Greedy | DP | Private DP | Fixed-off |
|---|---:|---:|---:|---:|---:|---:|
| Skip 8 | 21 | 71.831 | 71.831 | 71.831 | 71.831 | 71.831 |
| Fork 8 | 499 | 102.589 | 85.239 | 78.073 | 84.275 | 92.263 |
| Fork 128 | 144 | 857.753 | 242.404 | 242.404 | 284.272 | 284.272 |
| BERT residual | 48 | 810.712 | 810.712 | 810.712 | 810.712 | 810.712 |

Every DP minimum matched the corresponding unmerged enumeration under
the model, including the private variants. Enumeration shares the transition
function. [Small Cartesian-product tests](../tests/test_dag.py) also bypass
it. At n=8 the fork improved on greedy by 8.41% (repeat 8.36%). At n=128
the greedy program and DP program were identical. **Sharing** reduced
time by 14.73% (repeat 17.03%) at fixed choices. Median paired savings were
42.96 ms [31.93, 46.93] and 45.75 ms [42.94, 49.70]. The skip and BERT
rows each contain just one unique program. They supply no evidence for a
search advantage.

## 8. Costs, reproducibility and limits

The [first run](../results/phase22/policies.csv) and
[repeat](../results/phase22/repeat/policies.csv) provide Q1, median, Q3,
counts and setup costs for every policy. For example, the first demand
128 median of 158.603 ms spans Q1–Q3 of 151.863–163.962 ms. Its compile
and check/bind times were 135.192 and 387.166 ms. The BERT DP compilation
took 435.342 ms. Reading, validating and binding its unique triple took
2,786.963 ms, exceeding a single 810.712 ms online invocation. Compilation
includes candidate construction, selection and export in memory, with
exhaustive cross-checks outside that timer. Fixed-off timing reuses the
chosen plan. Check/bind is measured once per distinct triple, with aliases
marked. These are single setup observations. Repeated inference can reuse
the accepted immutable plan.

All 32 choices reproduced the same source, target and witness digests.
Both mutation tables reproduced byte for byte. Across 630 timed executions,
the largest observed public absolute error was below 2.05e-11. Across 136
separately measured layer boundaries, the maximum on promised slots was
below 1.39e-11. The threshold was 1e-6. See the [layer data](../results/phase22/layers.csv)
and [repeat](../results/phase22/repeat/layers.csv). Larger inputs, deeper
programs and other contexts may behave differently. The [Phase 19 stress
case](phases/19.md) remains relevant.

**Limitations.** The support pattern was designed to expose a physical
copy opportunity. Its frequency in ordinary trained models is unknown.
A hand layout won on the structured examples. No external compiler was
timed. Peak live counts exclude implementation buffers. A repeat on the
same CPU tests environment isolation, with no evidence of portability
to other hardware. The most useful next comparison is a demand-aware
candidate search against a matched hand and compiler baseline on unseen
graphs that naturally exhibit partial reads.
