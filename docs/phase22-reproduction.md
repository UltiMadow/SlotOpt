# Phase 22 reproduction checklist

Use Bash at the repository root, with new output directories. The
[report](evaluation.md) separates the proof assumptions, measurements
and open claims. The [protocol](../benchmarks/phase22/protocol.json)
and [selection manifest](../results/phase22/selection.json) identify
the inputs and decisions. No keys, ciphertexts, checkpoint weights or
external compiler sources are checked in.

## 1. Replay without site packages

Use Python 3.12 from a fresh checkout. The first command should accept a
pre-rotated external layout conversion. The second intentionally rejects
a stale producer after a new consumer is added. Exit status 1 means
REJECT, and 2 means UNKNOWN.

```bash
python3 -S -m slotopt.replay examples/phase21/rotom/{source,program,witness}.json
python3 -S -m slotopt.replay examples/phase22/{source,program,witness}.json
```

The second case must report `node 4: slot 0, r15, input slot 16: reads ANY`.
The [exact map difference](../results/phase22/local.json) is recorded
under `ignore-consumer`. Both the target and its v1 witness correspond
to the retained faulty optimization. The trusted source specifies both
ordered outputs.

## 2. Install the environment and reproduce small decisions offline

The measured configuration was CPython 3.12.3 on Ubuntu 24.04 x86-64
under WSL2. A Linux environment with `/proc` and POSIX resource limits
is needed for the isolated scaling measurement. Download wheels once,
then create a fresh environment. The recorded hashes below are for the
tested Linux wheels.

```bash
mkdir -p artifacts/wheels22
python3.12 -m pip download --only-binary=:all: -d artifacts/wheels22 -r requirements-bert.txt
(cd artifacts/wheels22 && sha256sum -c ../../benchmarks/phase22/wheels.sha256)
python3.12 -m venv artifacts/clean22
source artifacts/clean22/bin/activate
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install --no-index --find-links artifacts/wheels22 -r requirements-bert.txt
python -m benchmarks.phase22.reproduce
python -m unittest discover
python -S -m benchmarks.phase22.figure > artifacts/paired.svg
cmp artifacts/paired.svg results/phase22/paired.svg
```

The quick path regenerates the 18 small policy entries and all 172 local
corpus rows, checks the two archives, and compares all saved decisions.
It uses the archived BERT results without loading a model. The test suite
also exercises OpenFHE. The archived study passed 159 tests. Archive
checks verify digests, unique program aliases, input identities, round
orders, all timing rows and the derived summaries. Tests do not assert
that an optimization must be faster.

## 3. Regenerate all decisions and time a fresh pool

Obtain the [pinned BERT checkpoint](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f)
with the commands in the [earlier reproduction section](report.md#reproduction).
The SHA-256 in the protocol is checked before loading the model. Keep
the machine idle during timing. Both price tables are fixed. Do not
recalibrate when comparing the archived decisions.

```bash
model=artifacts/bert/model.safetensors
python -m benchmarks.phase22.reproduce --model "$model"
python -m benchmarks.phase22.freeze artifacts/new-pool --model "$model"
python -m benchmarks.phase22.online artifacts/new-pool artifacts/new-online
python -m benchmarks.phase22.summary artifacts/new-pool artifacts/new-online artifacts/new-report
python -m benchmarks.phase22.audit artifacts/new-pool artifacts/new-local
cmp artifacts/new-local/cases.json results/phase22/local.json
python -m benchmarks.phase22.scaling --output artifacts/new-report/scaling.json
```

The full regeneration checks all 32 policy entries. Freeze constructs
each triple and records a verified binding before the online benchmark
starts. Online runs one subprocess per workload and records failures or
timeouts with a nonzero overall exit. Summary requires all expected rows.
A new timing study has new cryptographic randomness. Compare program
identities, counts and the direction and uncertainty of measured changes.
Do not compare encrypted bytes or expect timing CSVs to match byte for
byte. Regenerating scaling may change which resource cap is hit first.

For the historical regression controls, use fresh output paths.

```bash
python -m benchmarks.audit --output artifacts/historical22
diff -qr results/report artifacts/historical22
python -m benchmarks.routes --controls --output artifacts/routes22.csv
cmp results/phase15/routes.csv artifacts/routes22.csv
python -m benchmarks.validation --output artifacts/ideal22
cmp results/phase18/cases.csv artifacts/ideal22/cases.csv
```

## 4. Rebuild the optional external corpus

Follow the [Phase 21 instructions](phases/21.md#regression-and-reproduction)
for the fixed Rotom source and tqdm wheel. The external Python path
applies only to this command. Avoid importing another Rotom checkout.

```bash
rev=e5823caf010690de425d0729f2f9b4bc4ac4af23
PYTHONPATH="$PWD/artifacts/Rotom-$rev:$PWD/artifacts/tqdm-4.67.1-py3-none-any.whl" \
  python -m benchmarks.phase22.audit artifacts/new-pool artifacts/new-external --rotom
cmp artifacts/new-external/cases.json results/phase22/external.json
```

The adapter constructs the relayouts independently of the local timing
pool. It recomputes the 37 supported originals and their single-bit edits,
plus two unsupported probes. Original program hashes are checked against
the [previous import table](../results/phase21/rotom.json) by the tests.

## 5. Read the archive

The [first archive](../results/phase22) and [repeat](../results/phase22/repeat)
contain separate raw and derived tables. Local and external semantic
tables are shared because they reproduced byte for byte.

| File | Unit and interpretation |
|---|---|
| selection.json | One record per policy including hashes, source dimensions via slot count, program counts, unpromised slots at each cut, compile and binding observations |
| status.json | Digest of the measured selection and success or failure per job |
| samples.csv | One row per distinct program per round, latency in ns, input identifier, order and maximum final slot error |
| warmup.csv | One row per program, serialized rotation keys in bytes and warmup error |
| layers.csv | Untimed warmup-input diagnostics per cut, including level, promised count, maximum and p95 error, magnitude in unspecified slots |
| policies.csv | Per-policy medians, inclusive quartiles, setup times in ms and physical resources |
| pairs.csv | Control minus selected latency per paired round in ns |
| contrasts.csv | Relative reduction of medians, wins, paired median saving and percentile interval in ms |
| scaling.json | Time samples in ns, worker peak RSS in KiB, status and checker work |

## Support matrix

| Component | Covered | Limits |
|---|---|---|
| Checker | Fixed one-input Linear, Square, Add, binary masks, rotations, copies, declared zeros and internal unknowns, v1/v2 witnesses | Conservative origin, order and coefficient obligations. No arbitrary algebraic rewriting or machine-checked proof |
| Copy pruning | Direct square matrices with a shared pointwise square and all immediate linear consumers, one physical ciphertext | Whole producer diagonals only. No general graph-wide elimination or data-dependent activation |
| DAG optimizer | Periodic, shifted and wide layouts, fixed topological order, sharing and optional key cap | No scheduling search, multi-hop conversion optimization or peak-memory objective |
| OpenFHE | Frozen context, checked execution, client-side diagnostics | No server attestation or general approximation guarantee |
| Rotom | Single-ciphertext relayout, pre-rotated PACK, mask, rotate and add | Multiple ciphertexts and SUB explicitly unsupported. No full network or speed comparison |
| Exact oracle | Small graphs with finite rational constants, all public coordinates | Exponential expansion can hit a resource cap. A cap supplies no semantic verdict |

The clean repeat exported tracked files from the staged tree into an
empty directory, created an environment from the verified wheels,
disabled user site packages, read the same pinned model and external
sources, regenerated all triples and repeated measurement. The main
run and repeat used one physical machine.
