"""Measure the linear parts of Google's tiny BERT Q/K/V on 8 example positions."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

from benchmarks.run import measure
from slotopt.schedule import Case

MODEL = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
DIGEST = "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414"
TOKEN_IDS = [101, 2023, 2003, 1037, 3231, 6251, 1012, 102]
EPSILON = 1e-12
PLANS = (Case(1, 11, False), Case(1, 11), Case(4, 8), Case(4, 8, fixed=True))


def embeddings(tokens, positions, segment, gain, bias):
    """One sentence in segment 0. Layer normalization in float64, dropout disabled."""
    raw = tokens + positions + segment
    centered = raw - raw.mean(axis=-1, keepdims=True)
    denom = np.sqrt((centered**2).mean(axis=-1, keepdims=True) + EPSILON)
    return (centered / denom * gain + bias).T.copy()


def load_fixture(path):
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("unexpected model digest")
    from safetensors import safe_open

    with safe_open(str(path), framework="np") as f:
        def get(name):
            return f.get_tensor("bert." + name).astype(np.float64)

        x = embeddings(get("embeddings.word_embeddings.weight")[TOKEN_IDS],
                       get("embeddings.position_embeddings.weight")[:len(TOKEN_IDS)],
                       get("embeddings.token_type_embeddings.weight")[0],
                       get("embeddings.LayerNorm.weight"), get("embeddings.LayerNorm.bias"))
        w = np.stack([get(f"encoder.layer.0.attention.self.{name}.weight")
                      for name in ("query", "key", "value")])
    meta = dict(model=MODEL, revision=REVISION, sha256=DIGEST, token_ids=TOKEN_IDS,
                safetensors=version("safetensors"), layer=0, projection_bias=False,
                layer_norm_epsilon=EPSILON, segment=0, dropout=False)
    return w, x, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/bert/model.safetensors"))
    parser.add_argument("--output", default="artifacts/bert/timings.csv")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    measure(args.output, PLANS, n=128, batch=len(TOKEN_IDS), slots=4096, depth=2,
            repeats=args.repeats, seed=109, fixture=load_fixture(args.model))
