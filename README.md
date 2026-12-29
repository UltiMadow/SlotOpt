# SlotOpt

**How should a CKKS implementation pack inputs and reuse rotations across the Q, K and V projections of a Transformer?**

SlotOpt compiles linear maps with encrypted inputs and plaintext weights into rotations, products and additions. Run the same graph on NumPy or OpenFHE, verify fixed rational instances exactly, and compare CPU timings under different input layouts.

**[Read the technical report](docs/report.md)** · [Raw data](results) · [Phase plans and results](docs/phases)

![BERT QKV online latency with client packing or direct server gather](results/report/bert.svg)

On eight positions from a public 128-wide BERT checkpoint, sharing rotations saved 9.4% of median evaluation time. Client packing gave a further 3.19× speedup. Direct server conversion erased that gain. These single-threaded measurements cover the linear parts of Q, K and V. They exclude client work, network transfer and attention.

**What if the input is already encrypted?** With [grouped server conversion](docs/phases/06.md) and [hoisted rotations on both sides](docs/phases/07.md), conversion plus QKV took 491.11 ms versus 736.57 ms for unreplicated QKV. The 1.50× speedup cost an extra product level and five more distinct rotation offsets.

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

For a 16-dimensional projection, check an integer instance of the selected schedule. The first command minimizes rotations under a key budget. The second charges for encrypted layout conversion and uses the included depth-two calibration. Calibrate locally before using the timing model for deployment.

```bash
.venv/bin/python -m slotopt --n 16 --max-offsets 6 --verify
.venv/bin/python -m slotopt --n 16 --fixed --verify --design results/phase4/n16-b1/design.json
.venv/bin/python -m slotopt --n 64 --fixed --gather-width 8 --design results/phase4/n64-b1/design.json
```

The initial scope covers a single client, an honest-but-curious evaluator, public matrix dimensions and server-side plaintext weights. The [checker](docs/phases/03.md) covers ideal rational linear slot semantics for fixed weights. CKKS numerical error is measured independently. The [scheduler](docs/phases/04.md) compares the online costs of different input layouts.
