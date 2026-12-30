"""Per-validation summaries for previously checked, unweighted dependency slices."""

from .contracts import ANY, ZERO


class Summaries:
    def __init__(self):
        self.cache = {}
        self.slices = set()
        self.hits = self.fallbacks = self.slice_hits = 0

    def matches(self, checker, parent, inp, end, slot, y, required, route):
        # Terminal padding is common and never calls for a subgraph lookup.
        # Do not inspect a parent's generating instruction across the cut.
        if y is ZERO and end != parent:
            last = checker.ops[end-1]
            if last[0] == "mask" and last[2][slot] == 0:
                checker.charge(1)
                return True
        terms = self.read(checker, parent, inp, end, slot)
        if terms is not None:
            checker.charge(len(terms))
            if y is ZERO:
                if not terms:
                    return True
            else:
                expected = {y.feature} if route else required[y.feature]
                if len(terms) == len(expected) and all(
                        t.token == y.token and t.feature in expected for t in terms):
                    return True
        # Fall back to an ordinary diagnostic on this unproved output only.
        self.fallbacks += 1
        return False

    def read(self, checker, parent, inp, end, slot):
        """Distinct live input coordinates, or None for ANY or a repeated term.

        Each parent uniquely identifies one contract in the current snapshot.
        Cache contributions only. A consumer still checks its own row and lane.
        """
        pending = [(end, slot, False)]
        while pending:
            checker.charge(1)
            r, s, ready = pending.pop()
            key = parent, r, s
            if key in self.cache:
                self.hits += 1
                continue
            if r == parent:
                value = inp.slots[s]
                self.cache[key] = (None if value is ANY else frozenset() if value is ZERO
                                   else frozenset((value,)))
                continue
            kind, a, b = checker.ops[r-1]
            if kind == "mask" and b[s] == 0:
                self.cache[key] = frozenset()
                continue
            pos = (s+b) % checker.width if kind == "rotate" else s
            if not ready:
                pending.append((r, s, True))
                if kind == "add":
                    pending.append((b, s, False))
                pending.append((a, pos, False))
                continue
            left = self.cache[parent, a, pos]
            if kind != "add":
                self.cache[key] = left
                continue
            right = self.cache[parent, b, s]
            if left is None or right is None:
                self.cache[key] = None
            elif not left or not right:
                self.cache[key] = left or right
            else:
                checker.charge(len(left)+len(right))
                self.cache[key] = left | right if left.isdisjoint(right) else None
        return self.cache[parent, end, slot]
