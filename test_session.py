"""Exercise acceptance, stale suffix replacement and conversion without model files."""

import unittest

try:
    from convert import lookup, symbols
    from decode import reference
    from session import Session, np
except (ModuleNotFoundError, OSError):
    Session = None


class Counter:
    def __init__(self):
        self.cache = []

    def forward(self, tokens, pos):
        self.cache[pos:] = tokens
        return np.array(tokens)[:, None]

    def head(self, row):
        logits = np.zeros(64)
        logits[int(row[0]) + 1] = 1
        return logits


@unittest.skipUnless(Session, "build native libraries and install requirements first")
class SessionTests(unittest.TestCase):
    def setUp(self):
        s = Session.__new__(Session)
        s.tokens = []
        s.taps = np.zeros((2048, 1))
        s.batch = 4
        s.usual = 0.0
        s.draft_pos = 0
        s.m = Counter()
        self.s = s

    def test_rejection(self):
        s = self.s
        s.propose = lambda seed, n: [seed + 1] + [42] * (n - 1)
        got, stats = s.generate([0, 1, 2], 12, 4, adaptive=False)
        self.assertEqual(got, list(range(3, 15)))
        self.assertGreater(stats["accepted"], 0)
        self.assertLess(stats["accepted"], stats["attempted"])
        self.assertEqual(s.tokens, list(range(14)))
        got, stats = s.generate([0, 1, 8], 3)
        self.assertEqual(stats["cached"], 2)
        self.assertEqual(got, [9, 10, 11])
        self.assertEqual(s.m.cache, [0, 1, 8, 9, 10])

    def test_auto_disable(self):
        s = self.s
        s.propose = lambda seed, n: [42] * n
        got, stats = s.generate([0], 10, 2)
        self.assertTrue(stats["disabled"])
        self.assertEqual(stats["rounds"], 1)
        self.assertEqual(got, list(range(1, 11)))

    def test_full_acceptance(self):
        self.s.propose = lambda seed, n: list(range(seed + 1, seed + n + 1))
        got, stats = self.s.generate([0], 20, 16, adaptive=False)
        self.assertEqual(got, list(range(1, 21)))
        self.assertEqual(stats["accepted"], stats["attempted"])

    def test_limit(self):
        with self.assertRaises(ValueError):
            self.s.generate([0] * 2048, 1)

    def test_expert_expansion(self):
        rng = np.random.default_rng(5)
        table = rng.integers(-127, 128, (65536, 4), dtype="i1")
        for rate in range(4, 9):
            data = rng.integers(0, 256, (32, 72 * rate), dtype="u1")
            expected = reference(data, rate, table)
            np.testing.assert_array_equal(lookup(symbols(data, rate), table), expected)
