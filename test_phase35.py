import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from npu.adaptive import LOCAL, SLOT, Policy
from npu.int8_pack import pack_rows, packed_size, sections
from npu.phase_report import cache_summary, progress, rows
from npu.retrieval import PROBES, checkpoints
from npu.selection import validated_precision
from trace_report import first_change
from visit_probe import WIDTH


class TestPhase35(unittest.TestCase):
    def test_routes_protect_live_weights(self):
        p = Policy(128)
        p.route(5, range(128))
        before = p.entries[(5, 0)]
        self.assertFalse(list(p.reserve(6, 5, 4)))
        p.route(6, range(1, 128))
        self.assertEqual(len(p.entries), 128)
        self.assertEqual(len(set(p.entries.values())), 128)
        p = Policy(128)
        p.route(5, range(128))
        p.route(6, [1])
        entries = p.route(5, [0, 1, 2])
        self.assertEqual(entries, [(0, 3, False), (1, 1, True), (2, 2, True)])
        self.assertEqual(before, 0)
        self.assertLessEqual(LOCAL * SLOT, 256 << 20)
        self.assertEqual(SLOT % 4096, 0)
        with self.assertRaises(ValueError):
            p.route(5, [1, 1])

    def test_prefetch_only_evicts_inactive(self):
        p = Policy(128)
        p.route(3, range(8))
        p.route(1, range(100))
        p.route(2, range(28))
        live = {key: value for key, value in p.entries.items() if key[0] == 2}
        self.assertEqual(len(list(p.reserve(3, 2, 4))), 4)
        self.assertTrue(all(p.entries[k] == v for k, v in live.items()))
        self.assertEqual(len(set(p.entries.values())), 128)
        self.assertTrue(all(hit for _, _, hit in p.route(3, range(4))))

    def test_precision_gate(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            binary = folder / "test.so"
            binary.write_bytes(b"trial")
            digest = hashlib.sha256(binary.read_bytes()).hexdigest()
            (folder / "builds").write_text(
                f"{digest}  npu/build/lab/libghosthtp_skel.so\n"
            )
            (folder / "status").write_text("time parity 0\n")
            log = folder / "parity.jsonl"
            data = [
                {
                    "case": i,
                    "seconds": 1,
                    "flags": 3,
                    "dma": False,
                    "npu_python": {"top1_match": i < 98, "rmse": 0.1},
                }
                for i in range(100)
            ]

            def save():
                log.write_text("".join(json.dumps(r) + "\n" for r in data))

            save()
            self.assertEqual(validated_precision(folder, binary), 3)
            data[0]["npu_python"]["top1_match"] = False
            save()
            with self.assertRaises(ValueError):
                validated_precision(folder, binary)
            data[0]["npu_python"]["top1_match"] = True
            save()
            binary.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                validated_precision(folder, binary)

    def test_packed_cache_evidence(self):
        directory = Path(__file__).parent / "results"
        data = rows(directory / "v81-adaptive.jsonl")
        report = cache_summary(data)
        self.assertEqual(report["mean_expert_bytes"], 214493184)
        self.assertGreater(report["peak_expert_bytes"], 250_000_000)
        self.assertTrue(report["mean_below_250_MB"])
        with self.assertRaises(ValueError):
            cache_summary(data[:-1])
        data[4]["token"] += 1
        with self.assertRaises(ValueError):
            cache_summary(data)

    def test_no_early_success(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            log = folder / "parity.jsonl"
            lines = [
                json.dumps({"case": i, "npu_python": {"top1_match": i < 98}}) + "\n"
                for i in range(100)
            ]
            log.write_text("".join(lines[:-1]) + "{")
            self.assertIsNone(progress(folder)["parity"]["target_met"])
            log.write_text("".join(lines))
            self.assertIsNone(progress(folder)["parity"]["target_met"])
            (folder / "status").write_text("time parity 0\n")
            self.assertTrue(progress(folder)["parity"]["target_met"])
            log.write_text("".join(lines) + lines[0])
            with self.assertRaises(ValueError):
                progress(folder)

    def test_matrix_format(self):
        rng = np.random.default_rng(37)
        for n in (2304, 3072):
            w = rng.standard_normal((64, n)).astype("f2")
            w[0] = 0
            tiles = pack_rows(w)
            self.assertEqual(tiles.nbytes, packed_size(64, n))
            for i, t in enumerate(tiles):
                scale = t[:128].view("<f4")
                boundary = 128 + 128 * (n // 256)
                sums = t[128:boundary].view("<i4").reshape(-1, 32)
                q = (
                    t[boundary:]
                    .view("i1")
                    .reshape(-1, 32, 4)
                    .transpose(1, 0, 2)
                    .reshape(32, n)
                )
                np.testing.assert_array_equal(q.reshape(32, -1, 256).sum(-1).T, sums)
                self.assertTrue(
                    np.all(
                        abs(w[i * 32 : i * 32 + 32] - q * scale[:, None])
                        <= 0.501 * scale[:, None]
                    )
                )
        self.assertEqual(
            sum(packed_size(m, n) for group in sections() for _, m, n in group),
            885620736,
        )
        with self.assertRaises(ValueError):
            pack_rows(w[:31])
        w[0, 0] = np.nan
        with self.assertRaises(ValueError):
            pack_rows(w)

    def test_batched_order(self):
        ref = np.ones((2, 48, WIDTH), dtype="f")
        target = ref.copy()
        target[0, 3, :2304] = 2
        target[1, 0, 2048 + 2 * 2304 : 2048 + 3 * 2304] = 2
        route = np.tile(np.arange(8), (2, 48, 1))
        r = first_change(ref, target, route, route)
        self.assertEqual(r["first"], "mlp")
        self.assertEqual(r["visit_token"]["mlp"], [0, 1])
        self.assertIsNone(first_change(ref, ref, route, route)["first"])

    def test_retrieval_preserves_kv_prefix(self):
        class Tok:
            def encode(self, s, **kwargs):
                return SimpleNamespace(ids=list(s.encode())[:10])

        for name in PROBES:
            last = []
            for ids in checkpoints(Tok(), 131072, False, name):
                self.assertEqual(last, ids[: len(last)])
                last = ids[:-10]
