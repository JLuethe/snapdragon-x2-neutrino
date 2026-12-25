import unittest

from npu.cache_layout import MODES, Layout, M, plane


class CacheTests(unittest.TestCase):
    def test_arenas(self):
        self.assertEqual(Layout(8192, "fp16", False).target, 438829056)
        self.assertEqual(Layout(8192, "compact", True).target, 171417600)
        self.assertEqual(
            Layout(8192, "balanced", True).size, (8192 * 8 + 1040 * 40) * 2112 + 192 * M
        )
        for args in [
            (0, "fp16", False),
            (8193, "int4", False),
            (8192, "fp16", True),
            (8192, "fp32", False),
            (1, "unknown", False),
        ]:
            with self.assertRaises(ValueError):
                Layout(*args)

    def test_alignment_and_window(self):
        for k, v in MODES.values():
            for n in (1, 17, 1023, 1024, 1039, 1040, 1041):
                for b in (k, v):
                    size = plane(n, b)
                    self.assertEqual(size % 128, 0)
                    self.assertTrue(0 <= size - n * (128 * b + 32 * (b < 16)) < 128)
        for mode, (k, v) in MODES.items():
            delta = Layout(1044, mode, False).target - Layout(1040, mode, False).target
            self.assertEqual(delta, 8 * (plane(4, k) + plane(4, v)))

    def test_rejection(self):
        for start in (0, 4, 1023, 1039, 1040, 8175):
            for kept in range(1, 18):
                for width in (4, 1024):
                    capacity = width + 16
                    first = max(0, start + kept - width)
                    retained = {i % capacity for i in range(first, start + kept)}
                    rejected = {i % capacity for i in range(start + kept, start + 17)}
                    self.assertFalse(retained & rejected)


class DeviceEvidence(unittest.TestCase):
    @staticmethod
    def results(name):
        import json
        from pathlib import Path

        path = Path(__file__).parent / "results" / f"kv-{name}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_attention(self):
        expected = {
            (n, k, v, full, rollback)
            for n in (1024, 2048, 4096, 8192)
            for k, v in set(MODES.values())
            for full, rollback in ((True, 0), (False, 0), (False, 16))
        }
        for row in self.results("check"):
            n, k, v, full, _rollback = key = (
                row["context"],
                row["k"],
                row["v"],
                row["full"],
                row["rollback"],
            )
            expected.remove(key)
            slots = n if full else min(n, 1040)
            self.assertEqual(row["bytes_per_visit"], plane(slots, k) + plane(slots, v))
            self.assertLess(row["kernel_max_diff"], 3e-6)
            self.assertLessEqual(row["codec_max_diff"], 6.11e-5)
            self.assertGreater(row["read_MB_s"], 0)
            self.assertGreater(row["write_MB_s"], 0)
        self.assertFalse(expected)

    def test_histories(self):
        rows = self.results("stress")
        self.assertEqual([r["context"] for r in rows], [1024, 2048, 4096, 8192])
        for r in rows:
            n = r["context"]
            self.assertEqual(r["bytes"], Layout(n, r["kv"], False).target)
            self.assertEqual(r["verified_heads"], 8 * (8 * n + 40 * min(n, 1040)))
            self.assertEqual(r["written_heads"], 48 * 8 * n)

    def test_generation(self):
        rows = self.results("smoke")
        self.assertEqual({r["context"] for r in rows}, {1024, 2048, 4096, 8192})
        for r in rows:
            self.assertTrue(r["match"])
            self.assertEqual(
                r["target_kv_bytes"],
                Layout(r["context"], r["kv"], bool(r["depth"])).target,
            )
            if r["forced_rejection"]:
                self.assertGreater(r["rejected_rounds"], 0)
                self.assertGreater(r["profile"]["13"]["calls"], 0)
        multi = [r for r in rows if r["prompt"] > 20]
        self.assertTrue(multi)
        for r in multi:
            self.assertEqual(r["plain_ids"], r["ids"])
        _, plain, draft = self.results("reference")
        self.assertTrue(plain["match"] and draft["match"])
        self.assertEqual(plain["ids"], draft["ids"])
