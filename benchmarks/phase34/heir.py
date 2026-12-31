"""Structural HEIR capture plus a differential check on two different source functions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import zipfile

SHA = "0eec81efbd455bb1cbb72b3916a7df0555134960b8b9c06f2fc010f1f75952a1"
STAGES = ("layout-propagation","layout-optimization","convert-to-ciphertext-semantics")


def prepare(directory):
    wheel = directory / "heir.whl"
    if sha256(wheel.read_bytes()).hexdigest()!=SHA:
        raise ValueError("wrong HEIR wheel")
    with zipfile.ZipFile(wheel) as z:
        data = z.read("heir/heir-opt")
    exe = directory / "heir-opt"
    if not exe.exists():
        exe.write_bytes(data)
        exe.chmod(0o755)
    if sha256(exe.read_bytes()).digest()!=sha256(data).digest():
        raise ValueError("binary changed")
    return exe


def check(ir):
    # The server body has one integer-valued ciphertext input, rotates and adds
    # only, then doubles. Output unpacking selects slots without arithmetic.
    server = ir.split("func.func @main(",1)[1].split("\n  }",1)[0]
    commands = [s.strip().split(" : ")[0].split(" {")[0] for s in server.splitlines()
                if " = ckks." in s]
    if commands != ["%ct = ckks.rotate %extracted, %c1",
                    "%ct_0 = ckks.add %extracted, %ct",
                    "%ct_1 = ckks.rotate %ct_0, %c2",
                    "%ct_2 = ckks.add %ct_0, %ct_1",
                    "%ct_3 = ckks.add %ct_2, %ct_2"]:
        raise ValueError(commands)
    if ("tensor.insert %ct_3" not in server or "return %inserted" not in server or
            "arith.mulf" in ir or "arith.divf" in ir):
        raise ValueError("review changed client or result")
    return commands


def main(directory,out):
    exe = prepare(directory)
    out.mkdir()
    src = Path(__file__).with_name("join.mlir").read_text()
    table = []
    for width in (16,4096):
        finals = {}
        for name,code in (("join",src),("columns",src.replace("%a, %b","%a, %a"))):
            p = subprocess.run([str(exe),"--annotate-module=backend=openfhe",
                                "--mlir-to-ckks=min-slot-count="+str(width),
                                "--mlir-print-ir-after="+",".join(STAGES)],
                               input=code,text=True,capture_output=True,check=True,timeout=90)
            if "error:" in p.stderr:
                raise ValueError(p.stderr[:120])
            parts = re.split(r"(?m)^// -----// IR Dump After ",p.stderr)[1:]
            if len(parts)!=3 or any(stage not in part.splitlines()[0]
                                    for stage,part in zip(STAGES,parts)):
                raise ValueError("unexpected HEIR dump")
            tag = f"{name}-{width}"
            (out/(tag+"-stages.txt")).write_text(p.stderr.rstrip()+"\n")
            (out/(tag+".mlir")).write_text(p.stdout.rstrip()+"\n")
            finals[name] = p.stdout
            check(p.stdout)
            table.append(dict(name=name,width=width,source=sha256(code.encode()).hexdigest(),
                              conversions=[s.count("tensor_ext.convert_layout ") for s in parts],
                              remaps=parts[-1].count("tensor_ext.remap "),
                              final=sha256(p.stdout.encode()).hexdigest()))
        if finals["join"]!=finals["columns"]:
            raise ValueError("compiler outputs differ, inspect before drawing conclusions")
    (out/"comparison.json").write_text(json.dumps(table,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tools",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    main(args.tools,args.out)
