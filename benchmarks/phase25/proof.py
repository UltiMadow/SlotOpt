"""Check Lean and compare the concrete suffix with a fresh Python search.

Run from the project root. The comparison is a test, not a verified parser.
"""

import argparse
import json
from pathlib import Path
import subprocess

from slotopt.reductions import search
from .cases import CONFIG, reordered


DUMP = """
open SlotOpt

def showFork (c : Instr 64 Int) : List Nat :=
  match c.op with
  | .rot a k => [c.dst, 0, a, k]
  | .add a b => [c.dst, 1, a, b]
  | .mask a m => [c.dst, 2, a] ++ (List.finRange 64).map (fun i => (m i).toNat)
  | _ => []

#eval ((forkSuffix Int).map showFork)
#eval (((forkSuffix Int).map (rewire (bypass 5 4))).map showFork)
"""


def encode(plan, removed):
    # Restore the old numbering in the compact Python graph.
    def old(r):
        return r+int(removed and r >= 5)
    if [old(r) for r in plan.graph.outputs] != [12, 15]:
        raise AssertionError("wrong output list")
    rows = []
    for r, op in enumerate(plan.graph.ops, 1):
        if old(r) <= 5:
            continue
        row = [old(r), ("rotate", "add", "mask").index(op.kind), *map(old, op.args)]
        if op.kind == "rotate":
            row.append(op.shift)
        rows.append(row+list(op.weights))
    return rows


def check(lean):
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    pin = Path("proofs/lean-toolchain").read_text().strip()
    if pin != CONFIG["lean"] or "version "+pin.split(":v")[1]+"," not in version:
        raise ValueError("unexpected Lean version")
    print(version)

    def compile_source(src, *, negative=False):
        proc = subprocess.run([lean, "-DwarningAsError=true", "--stdin"], input=src,
                              capture_output=True, text=True, timeout=90)
        if negative:
            if proc.returncode == 0 or "error:" not in proc.stdout:
                raise AssertionError("Lean accepted a broken proof or failed unexpectedly")
        elif proc.returncode or "sorryAx" in proc.stdout:
            raise AssertionError(proc.stdout+proc.stderr)
        return proc.stdout

    src = Path("proofs/SlotDemand.lean").read_text()
    lines = compile_source(src+DUMP).strip().splitlines()
    for theorem in ("demand_sound", "erase_mask", "fork_erasure"):
        expected = "'SlotOpt."+theorem+"' depends on axioms: [propext, Classical.choice, Quot.sound]"
        if expected not in lines:
            raise AssertionError(lines[:3])
        print(expected)

    result = search(reordered(), **CONFIG["limits"])
    strict, compact = result.winners["S"].plan, result.winners["J"].plan
    if strict.graph.ops[4].kind != "mask" or strict.graph.ops[4].args != (4,) or (
            strict.graph.ops[4].weights != tuple(int(i % 4 == 0) for i in range(64)) or
            compact.graph.ops[:4] != strict.graph.ops[:4]):
        raise AssertionError("different prefix or mask")
    text = "\n".join(lines[3:]).strip()
    decoder = json.JSONDecoder()
    before, end = decoder.raw_decode(text)
    after = json.loads(text[end:])
    if before != encode(strict, False) or after != encode(compact, True):
        raise AssertionError("Lean and Python suffixes disagree")
    print("Both concrete suffixes match, including masks, operands and outputs.")
    for old, new in (("⟨6, .rot 5 8⟩", "⟨6, .rot 5 9⟩"),
                     ("r ≠ c.dst ∧ D r j", "r ≠ c.dst ∧ False")):
        if src.count(old) != 1:
            raise AssertionError("mutation no longer targets exactly one expression")
        compile_source(src.replace(old, new), negative=True)
    print("Both negative changes failed Lean checking as expected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean")
    args = parser.parse_args()
    check(args.lean)
