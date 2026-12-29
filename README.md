# SlotOpt

**How should a CKKS implementation pack inputs and reuse rotations across the Q, K and V projections of a Transformer?**

SlotOpt studies linear maps with encrypted inputs and plaintext weights. The first experiment compares three ways to compute a matrix–vector product using packed slots. The next step is to measure which schedules save time on actual ciphertexts and check that layout changes preserve the intended linear map.

**Status** — The integer slot example runs locally. The CKKS backend, optimizer and equivalence checker are planned. No encrypted performance results are reported yet.

## Run the example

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

## Project notes

- [学习清单与第一个矩阵乘法例子](docs/learning-path.md)
- [研究路线、实验基线与验收条件](docs/research-plan.md)

The initial scope covers a single client, an honest-but-curious evaluator, public matrix dimensions and server-side plaintext weights. The planned checker covers ideal linear slot semantics. CKKS numerical error will be measured independently.
