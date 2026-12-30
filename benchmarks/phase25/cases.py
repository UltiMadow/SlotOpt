"""Predeclared development examples. Manual controls never enter search."""

import json
from pathlib import Path

from benchmarks.phase24.cases import (SUM64, SUM256, block, branch, consecutive,
                                      linear, square, upstream)

CONFIG = json.loads(Path(__file__).with_name("protocol.json").read_text())


def fork256():
    src, target, proof = consecutive(256)
    n = len(src["nodes"][0]["weights"])
    src["nodes"].append(linear(1, [[1]*n]))
    output = [0]+["zero"]*255
    src["outputs"].append(dict(node=3, slots=output))
    ops = target["ops"]
    value = proof["blocks"][0]["end"]
    for k in range(8):
        ops.append(["rotate", value, 1 << k])
        ops.append(["add", value, len(ops)])
        value = len(ops)
    ops.append(["mask", value, [1]+[0]*255])
    target["outputs"].append(len(ops))
    proof["blocks"].append(block(len(ops), list(output)))
    return src, target, proof


def reordered():
    """Same logical problem but a different association in the first consumer."""
    case = branch("strict")
    for index, shift in zip((5, 7, 9), (8, 4, 16), strict=True):
        case[1]["ops"][index][2] = shift
    return case


def cases():
    pool = upstream()
    if len(pool) != CONFIG["upstream"]:
        raise ValueError("unexpected upstream pool")
    controls = {"fork64": branch("strict"), "fork256": fork256(),
                "fork64-reordered": reordered(), "batch2": consecutive(batch=2),
                "square": square(True)}
    if list(controls) != CONFIG["controls"]:
        raise ValueError("control list changed")
    return pool, controls


def references():
    return {SUM64: consecutive(compact=True), SUM256: consecutive(256, compact=True),
            "fork64": branch("shared"), "fork64-reordered": branch("shared"),
            "batch2": consecutive(batch=2, compact=True), "square": square(False)}
