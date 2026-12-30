"""Linux isolated, bounded scaling comparison. The worker needs only Python."""

import argparse
import json
from math import isqrt
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
from time import perf_counter_ns

from benchmarks.polynomials import difference
from slotopt.replay import load
from slotopt.validation import validate


def chain(n, squares):
    import numpy as np
    from slotopt.chain_kernels import P, emit
    from slotopt.copies import direct
    from slotopt.dag import source_for
    from slotopt.lowering import Export
    from .design import CONFIG

    rng = np.random.default_rng(CONFIG["weights"]+n+squares)
    ex = Export(4*n)
    nodes = []
    for i in range(squares+1):
        w = rng.integers(1, 4, size=(n, n))
        edge = direct(w, n, 1, isqrt(n), P, P)
        names = list(range(n))*4
        ex.linear(len(nodes), w, lambda a: emit(edge, a, n, 1), names)
        nodes.append((w, len(nodes)))
        if i < squares:
            ex.pointwise("square", [len(nodes)], names)
            nodes.append(("square", len(nodes)))
    return ex.finish(source_for(n, 1, nodes, [len(nodes)]))


def worker(args):
    config = load(Path(__file__).with_name("protocol.json"))
    spec = config["scaling"]
    ceiling = spec["memory_mib"]*1024**2
    resource.setrlimit(resource.RLIMIT_AS, (ceiling, ceiling))
    case = load(args.worker)

    def timeout(*_):
        raise TimeoutError

    def compare():
        if args.method == "exact":
            return ("EQUAL" if difference(*case[:2]) is None else "DIFFERENT"), None
        verdict = validate(*case, budget=config["budget"])
        return verdict.status, verdict.work

    signal.signal(signal.SIGALRM, timeout)
    times, work = [], None
    for _ in range(spec["repeats"]):
        try:
            signal.setitimer(signal.ITIMER_REAL, spec["seconds"])
            start = perf_counter_ns()
            status, work = compare()
            times.append(perf_counter_ns()-start)
        except TimeoutError:
            status = "TIMEOUT"
            break
        except MemoryError:
            status = "MEMORY"
            break
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    # Linux VmHWM is reset at exec, unlike inherited high-water RSS on fork.
    rss = next(int(s.split()[1]) for s in Path("/proc/self/status").read_text().splitlines()
               if s.startswith("VmHWM:"))
    print(json.dumps(dict(status=status, work=work, peak_kib=rss, times_ns=times)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--method", choices=("exact", "blocks"))
    args = parser.parse_args()
    if args.worker:
        return worker(args)

    from .design import CONFIG, record
    spec = CONFIG["scaling"]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for depth in spec["squares"]:
            for n in spec["widths"]:
                path = Path(tmp) / f"{n}-{depth}.json"
                record(path, chain(n, depth))
                for method in ("blocks", "exact"):
                    command = [sys.executable, "-S", "-m", "benchmarks.phase22.scaling",
                               "--worker", str(path), "--method", method]
                    out = subprocess.check_output(command, text=True,
                                                  timeout=spec["seconds"]*spec["repeats"]+10)
                    row = dict(n=n, squares=depth, method=method, **json.loads(out))
                    print(n, depth, method, row["status"], row["peak_kib"], flush=True)
                    rows.append(row)
    record(args.output, rows)
    if any(r["status"] in ("DIFFERENT", "REJECT") for r in rows):
        raise SystemExit("unexpected disagreement")


if __name__ == "__main__":
    main()
