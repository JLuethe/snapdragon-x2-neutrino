import numpy as np
from image import pack
from session_htp import HTP

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    x, w = rng.integers(-5, 6, (2, 32, 32)).astype("f2")
    with HTP() as s:
        b = s.buf[:6144].view("f2").reshape(3, 16, 32, 2)
        b[1] = x.reshape(16, 2, 32).transpose(0, 2, 1)
        b[2] = pack(w).reshape(16, 32, 2)
        print(s.run(2, 6144))
        y = b[0].transpose(0, 2, 1).reshape(32, 32)
        print(y[0, :6], (x @ w.T)[0, :6])
        np.testing.assert_array_equal(y, x @ w.T)
