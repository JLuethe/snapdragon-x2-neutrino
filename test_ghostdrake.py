import hashlib
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from experts import check_offsets
from ghostdrake import inspect


def mac(entries):
    raw = json.dumps({"entries": entries}).encode()
    return (b"FV51MAC1" + struct.pack("<Q", len(raw)) + raw).ljust(512, b"\0") + b"abcd"


def wire(magic, data):
    raw = zlib.compress(json.dumps(data).encode())
    return magic + struct.pack("<I", len(raw)) + hashlib.sha256(raw).digest() + raw


class DirectoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "example.weights"
        self.entry = dict(name="A", offset=512, nbytes=4)

    def test_mac_manifest(self):
        blob = mac([self.entry])
        self.path.write_bytes(blob)
        spec = {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
        manifest = {"files": {self.path.name: spec}}
        self.assertEqual(inspect(self.path, manifest)[1], [(512, 4, "A")])
        self.path.write_bytes(blob[:-1] + b"x")
        with self.assertRaisesRegex(ValueError, "manifest"):
            inspect(self.path, manifest)

    def test_overlap(self):
        self.path.write_bytes(mac([self.entry, self.entry]))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            inspect(self.path)

    def test_short_and_invalid(self):
        for blob in (b"invalid!", b"FV51MAC1", mac([self.entry])[:-1],
                     b"FV51MAC1" + b"\xff" * 8):
            self.path.write_bytes(blob)
            with self.assertRaises(ValueError):
                inspect(self.path)

    def test_server(self):
        desc = ["L00", "dn::rates", "array", "|i1", [4]]
        raw = wire(b"FERMV510", {"header_bytes": 512, "entries": [[desc, 4, None]]})
        self.path.write_bytes(raw.ljust(512, b"\0") + b"test")
        self.assertEqual(inspect(self.path)[1], [(512, 4, "L00.dn::rates")])

    def test_draft_server(self):
        raw = wire(b"FERMSPC1", {"entries": [{"name": "A", "size": 4}]})
        self.path.write_bytes(raw + b"test")
        self.assertEqual(inspect(self.path)[1], [(len(raw), 4, "A")])
        self.path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]) + b"test")
        with self.assertRaisesRegex(ValueError, "checksum"):
            inspect(self.path)

    def test_expert_offsets(self):
        records = [(4, 5, 0, 0), (6, 7, 4, 5)]
        check_offsets(records, 0, (2, 4, 8), 10)
        check_offsets(records, 1, (2, 4, 8), 12)
        with self.assertRaisesRegex(ValueError, "offset"):
            check_offsets(records[::-1], 0, (2, 4, 8), 10)
