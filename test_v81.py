import json
import tempfile
import unittest
from pathlib import Path

from npu.cache_layout import Layout, M
from npu.directory import NAMES, START, decode, encode
from npu.progress import CATEGORIES, DEPTHS, progress, rank_depths


def evidence(name):
    file = Path(__file__).parent / "results" / f"v81-{name}.jsonl"
    return [json.loads(line) for line in file.read_text().splitlines()]


class HardwareTests(unittest.TestCase):
    def test_first_checkpoint(self):
        config, *steps, result = evidence("retrieval-1k")
        self.assertEqual(config["kv"], "balanced")
        self.assertEqual(sum(r["chunk"] for r in steps), 1024)
        self.assertEqual(steps[-1]["tokens"], result["length"])
        self.assertEqual(result["length"], 1024)
        self.assertTrue(result["match"])
        self.assertEqual(result["token"], config["expected"])
        self.assertEqual(result["rank"], 1)

    def test_paired_profiles(self):
        rows = evidence("profile")
        staged, pinned = [r for r in rows if "ids" in r]
        self.assertEqual(staged["ids"], pinned["ids"])
        self.assertEqual(pinned["dense_layers"], 24)
        self.assertGreater(pinned["expert_layers"], 0)
        for run in (staged, pinned):
            visits = [r for r in rows if "visit" in r and r["budget"] == run["budget"]]
            self.assertEqual([r["visit"] for r in visits], list(range(48)) * 3)
            self.assertEqual(
                sum(r["dense_bytes"] for r in visits), run["profile"]["5"]["bytes"]
            )
            self.assertEqual(
                sum(r["expert_bytes"] for r in visits),
                sum(v["bytes"] for k, v in run["profile"].items() if k in ("6", "18")),
            )
            self.assertAlmostEqual(
                run["seconds"] * 1e6,
                run["host_us"] + run["rpc_extra_us"] + run["dsp_us"],
            )
        self.assertEqual(pinned["profile"]["5"]["bytes"], 0)

    def test_native(self):
        draft, plain, continued = evidence("native")
        self.assertGreater(draft["attempted"], 0)
        self.assertEqual((plain["ids"] + continued["ids"]), draft["ids"][:4])
        self.assertEqual(continued["cached"], 6)
        self.assertEqual(evidence("async")[0]["ids"], draft["ids"][:3])

    def test_banks(self):
        trials = [r for r in evidence("metrics") if "banks" in r]
        self.assertEqual(len(trials), 3)
        for row in trials:
            self.assertEqual(row["total_mib"], sum(row["banks"]) + row["arena"])
            self.assertGreater(row["total_mib"], row["arena"])
            self.assertEqual(row["pointer_bits"], 32)

    def test_experts(self):
        rows = evidence("experts")[1:]
        self.assertEqual(
            {(r["cols"], r["rate"]) for r in rows},
            {(n, r) for n in [1152, 2304] for r in range(4, 9)},
        )
        for r in rows:
            self.assertEqual(r["max_error"], 0)
            self.assertLess(r["hmx_error"], 0.002)


class LayoutTests(unittest.TestCase):
    def test_binary_directory(self):
        segments = {name: (START + 128 * i, 128) for i, name in enumerate(NAMES)}
        buf = bytearray(START + 128 * len(NAMES))
        header = encode(segments, len(buf), True)
        buf[: len(header)] = header
        self.assertEqual(decode(buf), (segments, True))
        with self.assertRaises(ValueError):
            decode(buf[:-1])
        buf[24] ^= 1
        with self.assertRaises(ValueError):
            decode(buf)

    def test_draft(self):
        self.assertEqual(
            Layout(8192, "balanced", True, True).size
            - Layout(8192, "balanced", False).size,
            49.5 * M,
        )

    def test_pages(self):
        for n in (16384, 32768, 65536, 131072):
            layout = Layout(n, "int4", False, paged=True, global_mode="compact")
            self.assertEqual(
                layout.target, layout.size + (n // 4096 - 1) * layout.page_bytes
            )
            self.assertEqual(layout.page_bytes, 50 * M)
            self.assertEqual(layout.initial, 4096)
        for n, mode, draft in [
            (8193, "int4", False),
            (16384, "int4", True),
            (131072, "fp16", False),
        ]:
            with self.assertRaises(ValueError):
                Layout(n, mode, draft, paged=True)

    def test_recent_slack(self):
        fp = Layout(1024, "int4", False, recent=32)
        self.assertEqual(fp.target - Layout(1024, "int4", False).target, 48 * 48 * 4096)
        with self.assertRaises(ValueError):
            Layout(1024, "int8", False, recent=257)
        with self.assertRaises(ValueError):
            Layout(128, "int8", False, global_mode="invalid")

    def test_simulator(self):
        self.assertEqual(
            [r["slots"] for r in evidence("pages")], [16384, 32768, 65536, 131072]
        )
        for row in evidence("pages"):
            self.assertEqual(row["checked_boundaries"], row["slots"] // 2048)
            self.assertEqual(row["uniform_output"], row["slots"] // 4096)
        for row in evidence("tree"):
            self.assertTrue(row["sibling_match"] and row["continuation_match"])


class ValidationTests(unittest.TestCase):
    def sweep(self):
        return [
            {
                "category": c,
                "depth": d,
                "tokens": 5,
                "ttft": 1,
                "seconds": 4 if d else 5,
                "match": True,
                "attempted": 4 if d else 0,
                "accepted": 3 if d else 0,
            }
            for c in CATEGORIES
            for d in sorted(DEPTHS)
        ]

    def test_ranking(self):
        cases = self.sweep()
        cases[0]["match"] = False
        ranking = rank_depths(cases[:-1])
        self.assertEqual({r["depth"] for r in ranking}, set(range(16)))
        self.assertEqual(ranking[-1]["depth"], 0)
        self.assertIsNone(ranking[-1]["acceptance"])
        self.assertAlmostEqual(ranking[0]["decode_tps"], 16 / 12)
        self.assertEqual(ranking[0]["acceptance"], 0.75)

    def test_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def save(name, rows):
                (folder / f"{name}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows)
                )

            save("long", [{"length": 1024 << i, "match": i != 2} for i in range(4)])
            save("prefill", [{"chunk": 8 << i, "token": 123} for i in range(5)])
            cases = self.sweep()
            save("depths", cases)
            with (folder / "depths.jsonl").open("a") as f:
                f.write('{"unfinished"')
            self.assertTrue(progress(folder)["soak_complete"])
            self.assertIsNone(progress(folder)["output_checks_passed"])
            for name, count in {
                "kv": 72,
                "profile": 290,
                "concurrent": 7,
                "pages": 5,
                "hot": 1,
                "verify": 6,
            }.items():
                save(name, [{"match": True}] * count)
            save(
                "overlap",
                [
                    {"overlap": i, "seconds": 2 if i else 3}
                    for i in (False, True, True, False)
                ],
            )
            save(
                "tune",
                [{"tuning": i, "decode_tps": 1} for i in [0, 1, 2, 3, 3, 2, 1, 0]],
            )
            save("controls", [{"rank": 1}] * 6)
            status = progress(folder)
            self.assertEqual(status["overlap_speedup"], 1.5)
            self.assertTrue(status["complete"])
            self.assertFalse(status["output_checks_passed"])
            self.assertEqual(status["retrieval_misses"], [4096])
            save("depths", cases[:-1] + cases[:1])
            self.assertFalse(progress(folder)["soak_complete"])
