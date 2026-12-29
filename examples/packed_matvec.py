"""Trace three ways to compute W x with ideal integer slots. No encryption."""


def rotate(v, k):
    """Rotate all slots left by k positions."""
    k %= len(v)
    return v[k:] + v[:k]


def add(a, b):
    return [x + y for x, y in zip(a, b, strict=True)]


def mul_plain(v, weights):
    return [x * w for x, w in zip(v, weights, strict=True)]


def reduce_blocks(v, width):
    """Sum a power-of-two number of consecutive blocks, preserving each lane."""
    if width < 1 or not v or len(v) % width:
        raise ValueError("Expected nonempty blocks of equal width")
    count = len(v) // width
    if count & (count - 1):
        raise ValueError("This reduction needs a power-of-two block count")
    step = width
    while step < len(v):
        v = add(v, rotate(v, step))
        step *= 2
    return v


def row_dots(w, x):
    # A list of separate outputs. Slot 0 is read only after simulated decryption.
    return [reduce_blocks(mul_plain(x, row), 1) for row in w]


def packed_columns(w, x):
    # Client repeats x[j] for all output rows. Each block holds one column of W.
    packed_x = [value for value in x for _ in w]
    columns = [weight for col in zip(*w, strict=True) for weight in col]
    return reduce_blocks(mul_plain(packed_x, columns), len(w))


def diagonal(w, x):
    n = len(x)
    if len(w) != n or any(len(row) != n for row in w):
        raise ValueError("The diagonal example expects a square matrix")
    y = [0] * n
    for k in range(n):
        weights = [row[(i + k) % n] for i, row in enumerate(w)]
        y = add(y, mul_plain(rotate(x, k), weights))
    return y


def main():
    w = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
    x = [1, 2, 3, 4]
    reference = [sum(a * b for a, b in zip(row, x, strict=True)) for row in w]
    product = mul_plain(x, w[0])
    pairs = add(product, rotate(product, 1))
    total = add(pairs, rotate(pairs, 2))
    print("Row 0 | elementwise products  ", product)
    print("      | add left rotation by 1", pairs)
    print("      | add left rotation by 2", total)

    rows = row_dots(w, x)
    packed = packed_columns(w, x)
    diag = diagonal(w, x)
    assert total == rows[0]
    assert rows == [[y] * len(x) for y in reference]
    assert packed == reference * len(x)
    assert diag == reference
    print("Separate row outputs (first slot of each) ", [v[0] for v in rows])
    print("Packed columns (all 16 slots)             ", packed)
    print("Cyclic diagonals (all 4 slots)            ", diag)


if __name__ == "__main__":
    main()
