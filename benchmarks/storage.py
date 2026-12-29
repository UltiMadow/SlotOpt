"""Binary sizes from a fresh OpenFHE process per schedule and repetition."""

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from benchmarks.bert import load_fixture
from benchmarks.hoist import CASES
from benchmarks.run import PILOT
from benchmarks.tiles import tile_plans
from slotopt.ckks import Client
from slotopt.compiler import Layout
from slotopt.schedule import compile_case, estimate


SCHEDULES = dict(zip(("independent8", "shared8", "shared13", "shared16",
                      "unreplicated", "direct", "grouped"), PILOT[:4] + CASES, strict=True))
TILE_SCHEDULES = dict(zip(("tiles_direct", "tiles_grouped"), tile_plans("bert")[2:], strict=True))


def spec(name):
    if name in TILE_SCHEDULES or SCHEDULES[name] in CASES:
        return 128, 8, 2, True
    return 64, 1, 1, False


def isolated(name, model):
    import openfhe as fhe

    case = (SCHEDULES | TILE_SCHEDULES)[name]
    n, batch, depth, hoist = spec(name)
    if hoist:
        w, x, _ = load_fixture(model)
    else:
        rng = np.random.default_rng(7)
        w, x = rng.uniform(-1, 1, (3, n, n)), rng.uniform(-1, 1, (n, batch))
    layout = Layout(n, batch, 4096)
    graph = compile_case(w, Layout(n, batch, 4096, case.r), case)
    client = Client(4096, depth)
    run = client.prepare(graph)
    stats = estimate(n, batch, 4096, case)
    if not graph.counts().offsets == tuple(sorted(client.offsets)) == stats.offsets:
        raise ValueError("unexpected key offset set")
    ct = client.encrypt(layout.pack(x))
    ys = run(ct, hoist=hoist)
    actual = np.array([client.decode(y) for y in ys])
    error = np.max(np.abs(actual - layout.expected(w @ x)))
    if len(ys) != 3 or not error < 1e-6:
        raise ArithmeticError("isolated execution failed")
    # Discard serialized buffers immediately. No private key serialization.
    key_bytes = len(fhe.SerializeEvalAutomorphismKeyString(fhe.BINARY, client.keys.publicKey.GetKeyTag()))
    output_bytes = [len(fhe.Serialize(y, fhe.BINARY)) for y in ys]
    if len(set(output_bytes)) != 1:
        raise ValueError("different ciphertext sizes for the three projections")
    return dict(schedule=name, n=n, batch=batch, depth=depth, slots=4096,
                ring_dimension=client.cc.GetRingDimension(), openfhe=version("openfhe"),
                hoist=int(hoist), r=case.r, b=case.b, share=int(case.share), fixed=int(case.fixed),
                gather_width=case.gather_width, rotations=graph.counts().rotations,
                offsets=len(client.offsets), rotation_key_bytes=key_bytes,
                input_bytes=len(fhe.Serialize(ct, fhe.BINARY)), output_bytes_each=output_bytes[0],
                output_bytes_total=sum(output_bytes), max_abs_error=float(error))


def measure(dest, model, *, tiles=False):
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("w", newline="") as stream:
        writer = None
        for trial in range(2):
            for name in (TILE_SCHEDULES if tiles else SCHEDULES):
                output = subprocess.check_output(
                    [sys.executable, "-m", "benchmarks.storage", "--worker", name,
                     "--model", str(model)], text=True)
                row = dict(trial=trial, **json.loads(output))
                if tiles:
                    row["shifted"] = int(TILE_SCHEDULES[name].shifted)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(trial, name, row["rotation_key_bytes"], "bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/bert/model.safetensors"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/storage.csv"))
    parser.add_argument("--tiles", action="store_true", help="measure only shifted BERT plans")
    parser.add_argument("--worker", choices=SCHEDULES | TILE_SCHEDULES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(isolated(args.worker, args.model)))
    else:
        measure(args.output, args.model, tiles=args.tiles)
