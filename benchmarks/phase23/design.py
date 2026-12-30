"""Sampling frame and reproducible identifiers. Importing this never loads Rotom."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path

PROTOCOL = Path(__file__).with_name("protocol.json")
CONFIG = json.loads(PROTOCOL.read_text())
ROOT = Path("artifacts") / ("Rotom-" + CONFIG["rotom"])
WHEEL = Path("artifacts/tqdm-4.67.1-py3-none-any.whl")


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(x):
    return sha256(canonical(x).encode()).hexdigest()


def polynomial_digest(outputs):
    return digest([[[[list(k), str(v)] for k,v in sorted(p.items())] for p in out]
                   for out in outputs])


def check(path, key):
    if sha256(Path(path).read_bytes()).hexdigest() != CONFIG[key]:
        raise ValueError(f"unexpected {key} digest")


def samples():
    for group in ("native", "unary", "regression"):
        for name in CONFIG[group]:
            yield dict(id=group+"-"+name.replace(" ", "-"), group=group, template=name, split="dev")
    grid = CONFIG["grid"]
    for split in ("dev", "held"):
        for name, n, g, b in product(grid[split], grid["n"], grid["g"], grid["batch"]):
            if n//g >= grid["min_groups"]:
                yield dict(id=f"{name}-{n}-{g}-{b}", group="grid", template=name,
                           n=n, g=g, batch=b, split=split)


def manifest():
    rows = list(samples())
    return dict(protocol=sha256(PROTOCOL.read_bytes()).hexdigest(), samples=rows,
                sample_digest=digest(rows))


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2))
