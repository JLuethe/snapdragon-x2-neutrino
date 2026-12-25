import unittest
from pathlib import Path

try:
    import decode

    np = decode.np
except ModuleNotFoundError:
    decode = None


@unittest.skipUnless(
    decode and Path(__file__).with_name("packed.so").exists(),
    "install inference dependencies and build packed.so on ARM64",
)
class ProjectionTests(unittest.TestCase):
    def test_packed(self):
        rng = np.random.default_rng(42)
        table = decode.codebook(rng.integers(-127, 128, (1024, 4), dtype=np.int8))
        for cols in (1152, 2304):
            x = rng.standard_normal((5, cols), dtype="f")
            rates = list(range(4, 9))
            blocks = [
                rng.integers(256, size=(8, cols * r // 32), dtype="u1") for r in rates
            ]
            expected = np.stack(
                [
                    decode.reference(block, r, table) @ v
                    for block, r, v in zip(blocks, rates, x)
                ]
            )
            actual = decode.packed(blocks, rates, x, table, 2)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)
            with self.assertRaises(ValueError):
                decode.packed(blocks, [4] * 5, x, table, 2)

    def test_dense_levels(self):
        for bits in (3, 4, 5):
            size = 40 if bits == 5 else 16 * bits
            data = np.array([[0] * size, [255] * size], dtype=np.uint8)
            unpacked = decode.unpack(data, bits)
            self.assertTrue((unpacked[0] == 0).all())
            self.assertTrue((unpacked[1] == (1 << bits) - 1).all())

    def test_rotation_and_dense_gemv(self):
        import ctypes as ct

        from scipy.linalg import hadamard

        model = decode.Model.__new__(decode.Model)
        model.threads = 2
        model.lib = ct.CDLL(str(Path(__file__).with_name("packed.so")))
        model.lib.hadamard.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
        model.lib.gemv.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3
        model.lib.gemv.restype = model.lib.hadamard.restype = None
        rng = np.random.default_rng(17)
        for groups, n in ((9, 128), (9, 256), (3, 1024)):
            q, _ = np.linalg.qr(rng.standard_normal((groups, groups)))
            signs = rng.choice([-1, 1], groups * n).astype("f")
            model.t = {"Q": q.astype("f"), "sg": signs}
            x = rng.standard_normal(groups * n, dtype="f")
            expected = (
                q @ (x * signs).reshape(groups, n) @ hadamard(n)
            ).ravel() / np.sqrt(n)
            y = model.rotate(x, "")
            np.testing.assert_allclose(y, expected, atol=2e-6)
            np.testing.assert_allclose(model.rotate(y, "", inverse=True), x, atol=2e-6)
            w = rng.standard_normal((32, groups * n), dtype="f")
            np.testing.assert_allclose(model.gemv(w, x), w @ x, atol=1e-4)
