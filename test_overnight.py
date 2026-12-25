import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from npu.analysis_report import bottlenecks, popularity
from overnight import update
from parity import prompts, route_metrics
from quality_probe import END, EOS, MODEL, TEXT, THINK, boxed, final_ids, number
from visit_probe import WIDTH, divergence


class OvernightTests(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len({text for _, text in prompts()}), 100)
        ids = np.tile(np.arange(8), (2, 48, 1))
        other = ids[:, :, ::-1].copy()
        self.assertEqual(route_metrics(ids, other)["exact"], 96)
        other[0, 0, 0] = 10
        self.assertEqual(route_metrics(ids, other)["exact"], 95)
        other[0, 1, 0] = 0
        with self.assertRaises(ValueError):
            route_metrics(ids, other)
        stats = popularity([{"routes": ids.tolist()}])
        self.assertEqual(stats["loop_reuse"], 1)
        self.assertEqual(sum(n for _, n in stats["expert_counts"]), 96 * 8)

    def test_trace(self):
        a = np.ones((2, 48, WIDTH), "f")
        b = a.copy()
        b[1, 10, :2304] *= 1.02
        report = divergence(a, b)
        self.assertEqual(report["hidden"]["first_token_visit"], [1, 10])
        self.assertIsNone(report["messages"]["first_token_visit"])
        b[1, 30, 0] = np.nan
        with self.assertRaises(ValueError):
            divergence(a, b)

    def test_stops(self):
        trace = [MODEL, THINK, 12, END, MODEL, TEXT, 56, END]
        self.assertEqual(final_ids(trace, True), ([56], True))
        self.assertEqual(final_ids(trace[:4], True), ([], False))
        self.assertEqual(final_ids([7, EOS], False), ([7], True))
        self.assertEqual(final_ids([7], False), ([7], False))
        self.assertEqual(final_ids([MODEL, THINK, 12, EOS], True), ([], True))

    def test_answer(self):
        self.assertEqual(boxed(r"x \boxed{\frac{1}{2}}"), r"\frac{1}{2}")
        self.assertEqual(number(r"x \boxed{-1,234}"), -1234)
        self.assertEqual(number("#### 42."), 42)
        for text in ("1/3", "12,45", "", r"\boxed{123"):
            self.assertIsNone(number(text))

    def test_profile(self):
        path = Path(__file__).parent / "results" / "v81-profile.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        staged, resident = bottlenecks(rows)
        self.assertLess(
            resident["decode_stage_bytes_per_token"],
            staged["decode_stage_bytes_per_token"],
        )
        self.assertAlmostEqual(sum(resident["percent"].values()), 100, places=2)
        with self.assertRaises(ValueError):
            bottlenecks(rows[1:])

    def test_dashboard(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "validation-test"
            folder.mkdir()
            (folder / "long.jsonl").write_bytes(b'{"tokens":')
            update(folder)
            self.assertIn("pending", (folder / "overnight.html").read_text())

    def test_cache_replay(self):
        from npu.replay import demands, replay

        tokens = [[list(range(8)) for _ in range(48)]] * 2
        self.assertEqual(len(next(demands(tokens))), 8)
        for policy in ("lfu", "lru", "adaptive"):
            data = replay([[1, 2], [2, 1], [2]], {1: 2, 2: 3}, 3, policy)
            self.assertLessEqual(data["final_bytes"], 3)
            self.assertEqual(data["cold_bytes"], 13)
            self.assertEqual(data["hits"], 2)
            self.assertEqual(data["avoided_bytes"], 6)
            self.assertEqual(replay([[1], [1]], {1: 3}, 2, policy)["hits"], 0)

    def test_rows(self):
        path = Path(__file__).parent / "results" / "v81-rows.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual(
            [(row["columns"], row["exact_products"]) for row in rows],
            [(1152, 448), (2304, 448)],
        )

    def test_image_checks(self):
        from io import BytesIO

        from npu.sections import compare, digest

        with self.assertRaises(ValueError):
            digest(BytesIO(b"123"), 0, 4)
        x = {
            "version": 1,
            "size": 12,
            "directory": "xx",
            "sections": {"global": "a", "tail": "b"},
        }
        y = {**x, "version": 2, "sections": {"global": "c", "tail": "b"}}
        self.assertEqual(compare(x, y, True), 1)
        with self.assertRaises(ValueError):
            compare(x, y)
        y["sections"]["tail"] = "d"
        with self.assertRaises(ValueError):
            compare(x, y, True)

    def test_wide_selection(self):
        from npu.selection import select_flags

        rows = [
            {
                "build": "fixture",
                "tuning": i,
                "checked": True,
                "ids": [1, 2, 3],
                "visits": 144,
                "decode_tps": 1 + i / 10,
            }
            for i in [*range(8), *reversed(range(8))]
        ]
        self.assertEqual(select_flags(rows, "fixture"), 7)
        rows[8]["decode_tps"] = 0.5
        self.assertEqual(select_flags(rows, "fixture"), 6)
        with self.assertRaises(ValueError):
            select_flags(rows, "stale")
        with self.assertRaises(ValueError):
            select_flags(rows[:-1], "fixture")
        rows[8]["checked"] = False
        with self.assertRaises(ValueError):
            select_flags(rows, "fixture")

    def test_correction_traces(self):
        root = Path(__file__).parent / "results"
        totals = []
        for name in ("route-control-legacy", "route-corrected"):
            records = list(
                map(json.loads, (root / f"{name}.jsonl").read_text().splitlines())
            )
            rows = [r for r in records if not r["approx"]]
            self.assertEqual([r["case"] for r in rows], [0, 8, 20, 40, 60])
            self.assertEqual(sum(r["visits"] for r in rows), 1536)
            totals.append(sum(r["exact_sets"] for r in rows))
        self.assertEqual(totals, [1305, 1520])

    def test_rounding(self):
        from unittest.mock import patch

        from parity import Trace
        from rounding_probe import Rounded

        model = Rounded.__new__(Rounded)
        model.cache = {}

        def populate(self, prefix, name, x):
            w = self.cache.setdefault(
                prefix + "attn." + name + ".", np.array([[1.0001]], dtype="f")
            )
            return w @ x

        with patch.object(Trace, "linear", populate):
            self.assertEqual(model.linear("L06.", "q", np.ones(1))[0], 1)
            self.assertEqual(model.linear("L06.", "q", np.ones(1))[0], 1)

    def test_strategy(self):
        from npu.selection import select_strategy

        path = Path(__file__).parent / "results" / "v81-depths.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual(select_strategy(rows), (0, False))
        for r in rows:
            if r["depth"] == 2:
                r["seconds"] = r["ttft"] + 1
        self.assertEqual(select_strategy(rows), (2, False))
        next(r for r in rows if r["depth"] == 2)["match"] = False
        self.assertEqual(select_strategy(rows), (0, False))
        with self.assertRaises(ValueError):
            select_strategy(rows[1:])

    def test_hardware_int8(self):
        path = Path(__file__).parent / "results" / "v81-hmx-int8.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual([r["k"] for r in rows], [32, 64, 128, 256, 1152, 2304])
        self.assertTrue(all(r["exact"] == 2048 and r["max_error"] == 0 for r in rows))

    def test_numpy_import_from_npu(self):
        import subprocess
        import sys

        subprocess.run(
            [sys.executable, "-c", "import concurrent.futures, numpy.testing"],
            cwd=Path(__file__).parent / "npu",
            check=True,
        )

    def test_hardware_selection(self):
        from npu.selection import select_flags

        path = Path(__file__).parent / "results" / "v81-wide.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual(select_flags(rows, rows[0]["build"]), 3)
