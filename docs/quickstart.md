# Run the first CKKS layout examples

Run commands from the SlotOpt repository root. These examples cover the original projection study. For shared computation graphs see the [current project overview](../README.md) and [Phase 37 reproduction](phases/37.md).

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
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
```

With that environment in place, run either example input.

```bash
.venv/bin/python examples/ckks_dot.py
.venv/bin/python examples/ckks_dot.py --x 0 0 1 0
```

The plaintext row is always `[1, 2, 3, 4]`. The two expected dot products are 30 and 3, respectively, each replicated in all four logical slots. Each run uses fresh keys. For this local diagnostic the client decrypts each intermediate after evaluation and checks every slot against an independent arithmetic reference. The absolute tolerance of `1e-6` is specific to these small inputs. No keys are saved. This trace is for correctness checks only.

## 3. Choose a schedule

The first command minimizes rotations under an offset budget. The following two compare encrypted input layouts using an ordinary-rotation calibration. The last searches the BERT shape with [hoisting costs](phases/11.md). It uses only the public shape and primitive cost estimates. Calibrate locally before using a timing model for deployment.

```bash
.venv/bin/python -m slotopt --n 16 --max-offsets 6 --verify
.venv/bin/python -m slotopt --n 16 --fixed --verify --design results/phase4/n16-b1/design.json
.venv/bin/python -m slotopt --n 64 --fixed --gather-width 8 --design results/phase4/n64-b1/design.json
.venv/bin/python -m slotopt --n 128 --batch 8 --fixed --shifted --gather-width 11 --design results/phase11/design.json --verify-routes
```

The initial scope covers a single client, an honest-but-curious evaluator, public matrix dimensions and server-side plaintext weights. The [scheduler](phases/04.md) compares the online costs of different input layouts.

## 4. Check a compiled schedule

- `--verify` checks every input coefficient for a [small fixed integer instance](phases/03.md).
- `--verify-routes` checks [labelled weights and source features](phases/12.md) at every output slot. It works at the BERT dimensions without downloading the model.
- `python -m benchmarks.routes` also checks the concrete weight substitutions for the phase 10 and 11 schedules. Add `--controls` to check the [16 schedules in the side-by-side comparison](phases/15.md), including output separation and broadcast. Follow the [checkpoint setup](report.md#reproduction) first.

These checks cover ideal slot arithmetic. The CKKS benchmarks measure numerical error independently.

## 5. Reproduce the evidence

After base setup, compare the published measurements with a [second run from a clean checkout](phases/14.md). This reads local CSVs and manifests. It requires neither the BERT checkpoint nor a long timing run.

```bash
.venv/bin/python -m benchmarks.compare --output artifacts/comparison.json
```

To repeat all the experiments with fresh keys, install the optional dependencies and fetch the pinned public checkpoint as shown in [Reproduction](report.md#reproduction). Then run `.venv/bin/python -m benchmarks.reproduce --output artifacts/new`. Choose a fresh output path each time.

## Project notes

- [学习清单与第一个矩阵乘法例子](learning-path.md)
- [研究路线、实验基线与验收条件](research-plan.md)
