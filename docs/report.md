# When does replication help encrypted QKV?

**Technical report · SlotOpt · CPU, single thread**

On the same encrypted input, shifting four complete tiles and then evaluating three BERT projections took **221.77 ms** versus **286.18 ms** for a side-by-side matrix layout. Both spent two product levels and returned three separate ciphertexts. This **1.29×** CPU speedup covers eight positions from one checkpoint. In the same [paired comparison](phases/13.md), shared unreplicated BSGS took 727.61 ms and consumed only one level.

The input and output layouts matter. When the client controls packing, it can place multiple copies of each feature into spare slots. If an earlier layer supplies a fixed layout, forming those copies on the server can cost more than the savings. Alternatively the server can use spare slots to compute multiple projections in parallel and pay to separate the outputs.

## Scope and method

The main study evaluates three dense linear maps of a single encrypted input. A client retains the secret key. The evaluator follows the circuit using plaintext weights and evaluation keys. The input has n features and B tokens. All candidates return one ciphertext per projection in the same repeated, token-interleaved output order. A supplemental experiment varies the number of projections from one to four. One-stage and two-stage schedules may leave different modulus levels. A downstream layer may need to align them.

Each program is a directed acyclic graph with an input, rotations, products by plaintext vectors (including masks), and additions. OpenFHE and NumPy share the graph. An execution schedule releases a register after its last consumer. Static peak liveness counts registers and excludes library buffers. Rotation CSE merges only nodes with the same source register and offset. Offline encoding is separate from the timed call.

### Adjacent replication and correctness

Let S be the logical slot count, r a power of two dividing n, and nBr a divisor of S. At slot t, set j = floor(t/B) and token l = t mod B. Pack X[floor(j/r) mod n, l] and target output (WX)[j mod n, l]. For each k in [0, n/r), use:

- a left rotation of the input by kBr slots,
- a plaintext coefficient W[j mod n, (floor(j/r) + k) mod n],
- and summation across the k terms.

Before grouping, each slot accumulates a contiguous segment of n/r columns cyclically. Moving by nB slots preserves the output row and token and advances the input column by n/r. The r such segments partition all n columns. Successive rotate-and-add operations at offsets nB, 2nB, … complete the sum. The result repeats the full output block. At r=1 this is diagonal evaluation. At r=n it is column packing.

For baby width b, replace a rotation k=s+i with a shared small rotation i and an outer rotation s of the group sum, in units of Br. Pre-rotate the group's plaintexts by −sBr. With m projections, q=n/r and g=ceil(q/b), the shared schedule uses

$$
R=(b-1)+m(g-1+\log_2 r),\qquad P=mq.
$$

Independent projections pay m(b−1) for the small steps. Counts assume direct rotation keys. In the first fixed-input experiment we add a masked gather before the projection. Each destination j selects one rotated copy of the input, at offset B times ((floor(j/r)−j) mod n). One mask selects all destinations using the same offset. This direct implementation adds n mask products and n−1 rotations for the tested powers of two with r>1.

### Shifted tiles

For the later fixed-input experiments each complete input copy occupies a tile of nB slots. Mask l selects tile numbers congruent to l modulo r. It takes values from the input rotated left by lqB. This uses r masks for r>1. Projection rotations now use stride B. At position j the coefficient for term k must read column (j+k+q floor((j+k)/n)) mod n. This adjustment tracks which tile supplied the data, including wraparound. See [the argument and negative control](phases/09.md). The gather consumes an extra plaintext product level. The input, intermediate and output remain single ciphertexts per vector.

### Experimental protocol

- CPU identified by WSL as Intel Core Ultra 9 285H. Ubuntu x86-64, CPython 3.12.3, NumPy 2.6.0 and OpenFHE 1.6.2.0.24.4. OpenMP and OpenBLAS each used one thread. Ring dimension 16,384, logical slots 4,096, scaling modulus size 50, default OpenFHE security settings. Read the JSON for each run.
- The timing studies use one warmup per schedule followed by ten recorded rounds in phases 2, 4, 5, 10 and 11 or fifteen in phases 6, 7, 9, 13 and 16. Plan order is shuffled within every round. Equal input layouts share the same fresh ciphertext in a round. Synthetic features change per round except in phase 16, which fixes the input across projection counts. The BERT fixture is fixed and re-encrypted each round.
- Online wall time covers Python orchestration and homomorphic computation including any specified conversion. Offline weight encoding, client packing, encryption, key generation, decryption, validation and communication are excluded. A process uses the union of rotation keys for its cases. Offset counts describe requirements, not measured key bytes.
- Every output slot, including padding by periodic copies, is compared with NumPy. Across **2,870 recorded** and **265 warmup** evaluations through phase 13, the largest absolute error was below **1.51 × 10⁻¹⁰**. This is an empirical observation on the test inputs. It does not bound the worst-case error.
- Timings use medians and interquartile ranges. We make no significance claim for close medians. The original exploratory timings outside the repository are excluded.

## Results

### 1. Sharing versus changing the layout

[Depth-one pilot](phases/02.md) · n=64, B=1. At b=8, rotation sharing removed 14 of 42 rotations and reduced median latency from 344.34 to 298.27 ms. Searching b among 8, 13 and 16 had a smaller effect. The 15-rotation r=16 case took 47.54 ms. The 18-rotation r=64 case required only three weight products, down from twelve, and took 36.12 ms. Minimizing rotations alone missed this tradeoff.

### 2. Testing the scheduling model

[Depth-two policy study](phases/04.md) · The estimator times rotations, products and additions separately at the relevant product depths. Each primitive cost is the median of 25 measured calls after warmup. We freeze selections before timing full plans. The calibrated model selected the lowest measured median in five of six comparisons. At n=64, B=1, fixed input, it missed by 1.30%. Ignoring layout conversion produced a 21.59% gap at n=64, B=16, fixed input.

Only the two n=16 comparisons cover every shared schedule in our restricted template. The n=64 comparisons use predeclared shortlists of 9/127 or 5/112 schedules per boundary, including model picks. The minimum in a shortlist does not establish a global optimum. The model has no explicit cache or key-traffic term. Calibration and evaluation use the same CPU.

### 3. What the checker establishes

[Exact checker and negative controls](phases/03.md) · Propagating integer or rational input coefficients checks every logical column for the given weights. Two valid layouts passed. All five deliberate mistakes produced concrete witnesses. A seeded random input also exposed all five on this fixture. All-ones missed a reversed rotation and cross-token mixing. One failing unit input was replayed under CKKS. The proof covers ideal rational linear maps. We do not claim a symbolic proof for floating-point model weights.

### 4. Held-out pretrained weights

![Phase 5 median online latency and interquartile range with ordinary rotations and direct gather](../results/report/bert.svg)

The [Google two-layer uncased BERT checkpoint](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f) provides the embedding tables, layer-normalization parameters and first-layer Q/K/V matrices. We form eight embedded positions from fixed example token IDs in segment zero, use float64 layer normalization with epsilon 1e-12 and disable dropout. We omit the three output biases, attention, and subsequent layers. This measures the linear components only. The model license is marked Apache-2.0 on the [model page](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2). Neither weights nor activations are included in Git.

| Strategy | Rotations | Weight / mask products | Output level | Median ms | Q1–Q3 ms |
|---|---:|---:|---:|---:|---:|
| Independent b=11 | 63 | 384 / 0 | 1 | 862.32 | 850.36–865.78 |
| Shared b=11 | 43 | 384 / 0 | 1 | 781.59 | 775.27–786.92 |
| Client packs r=4, b=8 | 22 | 96 / 0 | 1 | 244.65 | 238.28–246.77 |
| Server gathers r=4, b=8 | 149 | 96 / 128 | 2 | 968.44 | 965.33–970.03 |

With this fixed example, sharing saved 9.4% of median projection time at b=11. Changing the client layout and projection schedule together gave a 3.19× ratio relative to shared b=11. Charging direct conversion to the server made the replicated path 23.9% slower than shared b=11. These ratios cannot be extrapolated to a full model or online service.

### 5. Can encrypted replication still win?

In a [separate paired experiment](phases/06.md) all schedules received the same unreplicated ciphertext in each round. Grouping the conversion reduced the BERT gather from 127 to 21 rotations. It retained 128 masks and used 96 weight products. The faster of two unreplicated baselines used 384 weight products. Even with 43 total rotations against the baseline's 36, conversion plus projection took **513.14 ms versus 764.37 ms**. The direct conversion path took 970.77 ms. The grouped path used 31 distinct offsets compared with 26 for the faster baseline, and returned level 2 instead of 1.

The grouped path also won for two synthetic n=64 inputs. Ratios of unreplicated to grouped medians were 2.00× at B=1 and 1.46× at B=16. Each comparison used 15 measured rounds. The [summary](../results/report/gather.csv) includes all comparisons, paired wins, quartiles, counts and errors. These trials are separate from the first 800 measurements. We tested one gather width per dimension.

### 6. Stronger rotation baseline

In [phase 7](phases/07.md) we paired ordinary and hoisted rotations, charging the per-ciphertext precomputation inside the timed region. Direct conversion plus projection fell from 966.69 to 749.18 ms. Unreplicated b=22 fell from 765.13 to 736.57 ms. Grouped conversion plus projection fell from 511.28 to 491.11 ms, winning all 15 rounds against both controls in each execution mode. Its 43 rotations include only 17 that can share preparation. These measurements keep widths fixed, so they do not establish optimal widths for hoisting.

### 7. Storage and request sizes

The [isolated storage runs](phases/08.md) measured OpenFHE binary sizes in separate processes. Two fresh key sets per schedule gave identical lengths. At n=64, sharing rotations across Q, K and V did not change key bytes for a fixed b. In the BERT study the grouped plan added 15.00 MiB of rotation keys over unreplicated evaluation. Its three output ciphertexts were smaller by 786,726 bytes in total because the result consumed another level. We did not normalize outputs to a common remaining level.

![Latency versus rotation key storage, two contexts](../results/report/storage.svg)

### 8. Change the intermediate layout

The earlier conversion replicates each feature in adjacent slots. With four tiled copies already present, an alternative is to rotate entire tiles by 0, 32, 64 and 96 features, respectively. This needs only four masks. A subsequent projection rotation can cross a tile boundary. We compensate by changing the plaintext weight indices. The [derivation and tests](phases/09.md) include a negative control for omitting this adjustment.

In the [new paired study](../results/report/tiles.csv), BERT conversion plus QKV took 222.65 ms with shifted tiles, compared with 481.09 ms for grouped adjacent replication and 739.14 ms for unreplicated b=22. All used hoisting. The two replication methods use the same product depth. Both shifted variants beat both controls in every measured round for each of three workloads. Direct and grouped shifted timings were close on BERT. We tested fixed widths here. These ratios do not characterize workloads lacking spare slots or a second available product level.

### 9. When do the copies fit?

The [held-out capacity study](phases/10.md) froze the schedules before timing. It varied feature width (32, 128 and 256) and batch size on synthetic inputs. At n=256 the observed ratio of baseline to shifted median was 3.49× with four copies at B=4 and 1.90× with two at B=8. At B=16 a single copy filled all 4,096 slots. At B=32 the input exceeded one ciphertext. We recorded unavailable schedules explicitly in the [capacity table](../results/report/capacity.csv).

All 11 feasible shifted schedules beat the unreplicated control in ten of ten matched rounds. These are same-batch latency comparisons. More tokens per ciphertext may be preferable when optimizing throughput. Both shifted schedules require an additional product level.

### 10. Does joint tuning help?

In the [hoisted scheduling study](phases/11.md) we timed rotation preparation and fast applications separately, then froze eight selection policies before running full QKV circuits. The joint model picked the lowest measured median on both exhaustive small studies (32 and 68 schedules). Its gaps on three larger shortlists were 1.28%, 0% and 0.08%. Choosing the layout first and then tuning the projection width returned the same five plans as joint search. The experiments support tuning the layout. They provide no evidence here that joint search improves on the layout-first policy.

The model underestimated the median of every measured schedule. Across all 120 plans the median absolute percentage error was 8.57%. The [policy comparison](../results/report/policies.csv) includes actual timings, levels and offset counts. Several policies use the same plan, so their timings are identical by construction.

### 11. Checking every term of the measured layouts

The [independent routing check](phases/12.md) rebuilt all 141 schedules from phases 10 and 11. It tracked input identities through disjoint masks and traced output paths back to independently labelled weights. Every physical output slot had exactly one contribution from each input feature, with the correct token, projection and row. A second compilation verified the concrete values substituted for the labels, including the seven BERT schedules. In total the checker inspected [69,599,232 terms and 43,524,096 weight positions](../results/phase12/routes.csv).

This result covers the reconstructed graphs under ideal arithmetic. These schedules use disjoint routing before a weight product and only additions and rotations thereafter. The checker does not verify OpenFHE encoding, execution or approximation error.

### 12. A stronger control that packs multiple outputs

The [side-by-side experiment](phases/13.md) uses four copies of the input for Q, K, V and a second K. It then masks and broadcasts each projection to restore the required output format. That cuts the BERT weight products from 384 for unreplicated BSGS to 128. Shifted tiles need 96 weight products plus four masks. Both paths return level 2. Across widths 32, 64, 128 and 256, the faster of two side-by-side widths took [1.26–1.31 times the shifted median](../results/report/stacked.csv). These comparisons require space for four complete input tiles. A system that accepts QKV in one ciphertext could omit unpacking, changing the comparison.

A [follow-up check of output separation](phases/15.md) tracked which physical slots survived each mask, including rotations that cross tile boundaries. All [16 comparison schedules](../results/phase15/routes.csv) passed the route and weight substitution checks, covering 23,592,960 terms. This includes both side-by-side widths for each workload.

### 13. Repeating the complete study

A [clean-environment rerun](phases/14.md) reproduced the 1.29× BERT speed ratio against the side-by-side control. The new medians were 288.45 ms and 223.50 ms. The ratios across all four widths ranged from 1.21× to 1.31×. The phase 11 model chose the same five plans, while two of the six earlier phase 4 picks changed. The phase 11 median absolute prediction error increased from 8.57% to 11.21%.

The [second set of raw records](../replications/phase14) has its own 2,870 timed evaluations and 265 warmups. The maximum observed absolute error was below 1.53 × 10⁻¹⁰. The comparison keeps this run separate from the first. Both ran on the same machine with the same seeds and software versions.

### 14. Filling the fourth tile

The [projection-count experiment](phases/16.md) holds n=128 and B=8 fixed. It adds independent outputs to the same input, using prefixes of four synthetic matrices. For three outputs, the faster side-by-side median divided by the shifted median was 1.286 and 1.268 across the two fixtures. With four distinct outputs, both families need 128 weight products and four masks. The ratios fell to **1.019 and 1.020**. Their interquartile ranges overlap. The three-output gain depends on how much work each tile can do.

This separate study adds [360 timed evaluations and 24 warmups](../results/report/projections.csv) with maximum observed absolute error below 1.09 × 10⁻¹⁰. It reuses the phase 13 grouping choices. The fourth output is synthetic and has no counterpart in the BERT QKV fixture.

## Related work and limitations

The experiment builds on [CKKS](https://doi.org/10.1007/978-3-319-70694-8_15), [Halevi and Shoup's linear transforms](https://eprint.iacr.org/2018/244.pdf) and the extended diagonals and reductions described in [GAZELLE](https://www.usenix.org/system/files/conference/usenixsecurity18/sec18-juvekar.pdf#page=11). The side-by-side baseline adapts the matrix packing in [HyDia §5.1](https://petsymposium.org/popets/2025/popets-2025-0146.pdf#page=7) and [De Micheli et al. §3.3](https://arxiv.org/html/2604.00546v1) to plaintext QKV weights and explicit output separation.

The shifted-tile index map is an instance of the [roll operation described by Rotom](https://www.usenix.org/system/files/usenixsecurity26-chen-edward.pdf#page=8). It adds the tile index to the feature-block index modulo r. The contribution here is a controlled comparison of schedules, input conversions, output requirements and verification methods. We make no claim of a new packing primitive or a performance result against an external compiler. All timings use local implementations with [OpenFHE](https://github.com/openfheorg/openfhe-python), one input ciphertext and individual direct rotation keys. Multi-ciphertext inputs, physical memory and network transfer have not been benchmarked.

## Reproduction

After [environment setup](../README.md), run these commands at the repository root. The [original raw data](../results) and [independent rerun](../replications/phase14) contain the reported digests, token IDs, run order and measurements. The audit and comparison below need no model download. The test suite uses fresh keys for small encrypted fixtures.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -v
python -m benchmarks.audit --output artifacts/report
python -m benchmarks.compare --output artifacts/comparison.json
```

### Fresh run

The complete run needs the optional model reader and the pinned public model. Choose a new output directory for every run. Each study creates fresh keys. Calibration can change which programs are timed. The driver runs each command in sequence and stops on the first failure.

```bash
uv pip install --python .venv/bin/python -r requirements-bert.txt
mkdir -p artifacts/bert
curl -fL --proto '=https' --proto-redir '=https' -o artifacts/bert/model.safetensors \
  https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/30b0a37ccaaa32f332884b96992754e246e48c5f/model.safetensors
python -m benchmarks.reproduce --output artifacts/new
python -m benchmarks.compare --replay artifacts/new --output artifacts/new/comparison.json
```

The BERT loader verifies the [published SHA-256 digest](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/blob/main/model.safetensors) before opening the file. The requirement files pin NumPy 2.6.0, OpenFHE 1.6.2.0.24.4 and safetensors 0.8.0. The comparison checks for the same phase 13 settings, including recorded software versions.

<details>
<summary>Individual commands used by the driver</summary>

Use these commands in place of the driver if you plan to run individual studies. The final audit expects a complete study tree. The two routing checks use the frozen choices from phases 10 and 11 and the comparison schedules from phase 13. The second check and the projection-count experiment were added after the phase 14 replay.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.run --output artifacts/new/phase2/pilot.csv
python -m benchmarks.verify --output artifacts/new/phase3/verification.json
python -m benchmarks.search --n 16 --batch 1 --output artifacts/new/phase4/n16-b1
python -m benchmarks.search --n 64 --batch 1 --output artifacts/new/phase4/n64-b1
python -m benchmarks.search --n 64 --batch 16 --output artifacts/new/phase4/n64-b16
python -m benchmarks.bert --output artifacts/new/phase5/bert.csv
for workload in n64-b1 n64-b16 bert; do
  python -m benchmarks.gather "$workload" --output artifacts/new/phase6
done
python -m benchmarks.hoist --output artifacts/new/phase7/bert.csv
python -m benchmarks.storage --output artifacts/new/phase8/storage.csv
for workload in n64-b1 n64-b16 bert; do
  python -m benchmarks.tiles "$workload" --output artifacts/new/phase9
done
python -m benchmarks.storage --tiles --output artifacts/new/phase9/storage.csv
python -m benchmarks.capacity --output artifacts/new/phase10
python -m benchmarks.joint --output artifacts/new/phase11
python -m benchmarks.routes --root artifacts/new --output artifacts/new/phase12/routes.csv
python -m benchmarks.stacked --output artifacts/new/phase13
python -m benchmarks.routes --controls --output artifacts/new/phase15/routes.csv
python -m benchmarks.projections --output artifacts/new/phase16
python -m benchmarks.audit --root artifacts/new --output artifacts/new/report
```

</details>
