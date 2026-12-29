"""Four-slot CKKS dot product. Run from the repository root with Python 3.12."""

import argparse
import math

import openfhe as fhe


WEIGHTS = [1.0, 2.0, 3.0, 4.0]
SLOTS = len(WEIGHTS)
ABS_TOL = 1e-6  # Acceptance threshold for the small inputs in this example.


def make_context():
    params = fhe.CCParamsCKKSRNS()
    params.SetBatchSize(SLOTS)
    params.SetMultiplicativeDepth(1)
    params.SetScalingModSize(50)
    cc = fhe.GenCryptoContext(params)
    cc.Enable(fhe.PKESchemeFeature.PKE)
    cc.Enable(fhe.PKESchemeFeature.KEYSWITCH)
    cc.Enable(fhe.PKESchemeFeature.LEVELEDSHE)
    return cc


def evaluate(cc, encrypted_x, plain_w):
    """Server operations. Keep the trace only for this local teaching example."""
    product = cc.EvalMult(encrypted_x, plain_w)
    shifted = cc.EvalRotate(product, 1)
    pairs = cc.EvalAdd(product, shifted)
    other_pairs = cc.EvalRotate(pairs, 2)
    total = cc.EvalAdd(pairs, other_pairs)
    return product, shifted, pairs, other_pairs, total


def references(x):
    """Use ordinary arithmetic and an independent scalar reference for the sum."""
    p = [a * w for a, w in zip(x, WEIGHTS, strict=True)]
    a, b, c, d = p
    return [
        ("input", x),
        ("multiply", p),
        ("rotate +1", [b, c, d, a]),
        ("pairs", [a + b, b + c, c + d, d + a]),
        ("rotate +2", [c + d, d + a, a + b, b + c]),
        ("dot", [math.fsum(p)] * SLOTS),
    ]


def check_trace(cc, secret_key, x, trace):
    """Local client diagnostics. Decrypt only after all evaluation has finished."""
    print("stage       level  log2(scale)  max abs error   decoded slots (rounded)")
    for (name, expected), ct in zip(references(x), trace, strict=True):
        pt = cc.Decrypt(secret_key, ct)
        pt.SetLength(SLOTS)
        actual = pt.GetRealPackedValue()
        errors = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
        bits = math.log2(ct.GetScalingFactor())
        values = ", ".join(f"{v:.6f}" for v in actual)
        print(f"{name:11} {ct.GetLevel():>5} {bits:>12.2f} {max(errors):>14.3e}   [{values}]")
        if not all(err <= ABS_TOL for err in errors):
            raise ArithmeticError(f"{name} failed the absolute tolerance of {ABS_TOL}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x", nargs=SLOTS, type=float, default=[1.0, 2.0, 3.0, 4.0])
    x = parser.parse_args().x
    cc = make_context()
    keys = cc.KeyGen()
    cc.EvalRotateKeyGen(keys.secretKey, [1, 2])
    plain_w = cc.MakeCKKSPackedPlaintext(WEIGHTS)
    encrypted_x = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(x))
    print(f"CKKS ring dimension = {cc.GetRingDimension()}, logical slots = {SLOTS}")
    trace = evaluate(cc, encrypted_x, plain_w)
    check_trace(cc, keys.secretKey, x, (encrypted_x, *trace))


if __name__ == "__main__":
    main()
