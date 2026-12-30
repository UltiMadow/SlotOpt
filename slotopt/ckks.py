"""OpenFHE adapter for local client/evaluator experiments."""

import numpy as np
import openfhe as fhe

from .runtime import Prepared


class Evaluator:
    """Online operations take no secret key."""

    def __init__(self, context):
        self.cc = context

    def encode(self, v):
        return self.cc.MakeCKKSPackedPlaintext([float(i) for i in v])

    def rotate(self, x, k):
        return self.cc.EvalRotate(x, k)

    def precompute(self, x):
        return self.cc.EvalFastRotationPrecompute(x)

    def fast_rotate(self, x, k, digits):
        return self.cc.EvalFastRotation(x, k, self.cc.GetCyclotomicOrder(), digits)

    def add(self, x, y):
        return self.cc.EvalAdd(x, y)

    def mul(self, x, w):
        return self.cc.EvalMult(x, w)

    def square(self, x):
        return self.cc.EvalSquare(x)


class Client:
    def __init__(self, width, depth=1):
        if width < 1 or width & (width - 1) or depth < 1:
            raise ValueError("CKKS needs a power-of-two slot count and positive depth")
        params = fhe.CCParamsCKKSRNS()
        params.SetMultiplicativeDepth(depth)
        params.SetScalingModSize(50)
        params.SetBatchSize(width)
        cc = fhe.GenCryptoContext(params)
        for feature in (fhe.PKESchemeFeature.PKE, fhe.PKESchemeFeature.KEYSWITCH,
                        fhe.PKESchemeFeature.LEVELEDSHE):
            cc.Enable(feature)
        self.cc, self.keys = cc, cc.KeyGen()
        self.width, self.depth = width, depth
        self.evaluator = Evaluator(cc)
        self.offsets = set()
        self.mult_ready = False

    def ensure_keys(self, graph):
        counts = graph.counts()
        if graph.width != self.width or counts.depth > self.depth:
            raise ValueError("incompatible slot count or multiplicative depth")
        if counts.squares and not self.mult_ready:
            self.cc.EvalMultKeyGen(self.keys.secretKey)
            self.mult_ready = True
        missing = set(counts.offsets) - self.offsets
        if missing:
            self.cc.EvalRotateKeyGen(self.keys.secretKey, sorted(missing))
            self.offsets.update(missing)

    def prepare(self, graph):
        self.ensure_keys(graph)
        return Prepared(graph, self.evaluator)

    def encrypt(self, x):
        if np.shape(x) != (self.width,):
            raise ValueError("wrong input shape")
        return self.cc.Encrypt(self.keys.publicKey, self.evaluator.encode(x))

    def decode(self, ct):
        pt = self.cc.Decrypt(self.keys.secretKey, ct)
        pt.SetLength(self.width)
        return np.array(pt.GetRealPackedValue())
