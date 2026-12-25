import itertools
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from install_model import select, verify
from npu.retrieval import checkpoints, next_cut
from power_sample import sample
from quality import grade


class ReleaseTests(unittest.TestCase):
    def test_pick(self):
        self.assertEqual(select(True, 48 << 30, 50 << 30), "htp")
        self.assertEqual(select(False, 48 << 30, 50 << 30), "int8")
        self.assertEqual(select(False, 24 << 30, 50 << 30), "packed")
        self.assertEqual(select(False, 48 << 30, 15 << 30), "packed")

    def test_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "neutrino-x2-htp.x2"
            path.write_bytes(b"partial")
            with self.assertRaises(ValueError):
                verify(path)
            self.assertEqual(path.read_bytes(), b"partial")

    def test_context(self):
        class Tok:
            def encode(self, s, **kw):
                n = 1 if s.startswith("The") else 2 if s.startswith("At") else 3
                return SimpleNamespace(ids=[n] * 7)

        cases = list(checkpoints(Tok(), 131072))
        self.assertEqual([len(c) for c in cases], [1 << i for i in range(10, 18)])
        for a, b in itertools.pairwise(cases):
            self.assertEqual(a, b[: len(a)])
        once = list(checkpoints(Tok(), 2048, False))[-1]
        self.assertEqual(once.count(3), 7)
        self.assertEqual(cases[1].count(3), 14)
        self.assertEqual(once[-7:], cases[1][-7:])

    def test_query_rollback(self):
        for size in (1, 7, 16):
            pos = 0
            for limit in (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072):
                while pos < limit:
                    end = next_cut(pos, limit, size)
                    self.assertTrue(0 < end - pos <= 17)
                    if end == limit:
                        self.assertEqual(end - pos, size + 1)
                    pos = end
                pos -= size
        with self.assertRaises(ValueError):
            next_cut(0, 1024, 17)

    def test_graders(self):
        self.assertTrue(grade("gsm", {"answer": "#### 1,020"}, "Answer 1020."))
        self.assertFalse(grade("mgsm", {"answer_number": 10}, ""))
        self.assertTrue(grade("math", {"answer": "(1,2)"}, "$(1, 2)$"))
        self.assertFalse(
            grade("ifeval", {"instruction_id_list": ["punctuation:no_comma"]}, "a,b")
        )

    def test_power(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "status").write_text("Full")
            (path / "power_now").write_text("-20000")
            self.assertEqual(
                sample(path), {"status": "Full", "power_w": -0.02, "energy_wh": None}
            )
