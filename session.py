"""Single-owner resident session. Cache position is shared by attention and convolution."""

from decode import Tokenizer
from native import Native, ct, lib, np, root, time

ptr = ct.c_void_p
integer = ct.c_int
lib.draft_create.argtypes = [ptr]
lib.draft_create.restype = ptr
lib.draft_free.argtypes = [ptr]
lib.draft_free.restype = None
lib.draft_tokens.argtypes = [ptr, integer, ptr, integer, integer, integer, ptr]
lib.draft_tokens.restype = integer


class Session:
    def __init__(self, layout="int8", threads=12, approx=False, batch=4):
        self.m = Native(layout, threads, approx)
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json")).compile()
        self.tokens = []
        self.taps = np.empty((2048, 4, 2304), "f")
        self.draft = None
        self.batch = batch
        self.draft_pos = 0
        self.usual = 0

    def close(self):
        if self.draft:
            lib.draft_free(self.draft)
            self.draft = None
        self.m.close()

    def prefill(self, ids, reuse=True):
        prefix = 0
        if reuse:
            for a, b in zip(ids, self.tokens):
                if a != b:
                    break
                prefix += 1
        self.tokens = self.tokens[:prefix]
        self.draft_pos = min(prefix, self.draft_pos)
        # Preserve only the verified target prefix. Stale suffix slots are inaccessible.
        for pos in range(prefix, len(ids), self.batch):
            segment = ids[pos : pos + self.batch]
            self.taps[pos : pos + len(segment)] = self.m.forward(segment, pos)
            self.tokens.extend(segment)
        return prefix

    def propose(self, seed, count):
        if not self.draft:
            self.draft = lib.draft_create(self.m.ptr)
            if not self.draft:
                raise ValueError("draft missing from file")
        pos = len(self.tokens)
        begin = min(pos - 1, self.draft_pos)
        out = np.empty(count, "i4")
        if lib.draft_tokens(
            self.draft,
            begin,
            self.taps[begin].ctypes.data,
            pos - begin,
            seed,
            count,
            out.ctypes.data,
        ):
            raise ValueError("draft generation failed")
        self.draft_pos = pos
        return out.tolist()

    def generate(self, ids, count=16, depth=0, reuse=True, adaptive=True):
        if not ids or not 1 <= count <= len(self.taps) - len(ids) or not 0 <= depth <= 16:
            raise ValueError("invalid length")
        start = time.perf_counter()
        cached = self.prefill(ids, reuse)
        token = int(self.m.head(self.taps[len(ids) - 1]).argmax())
        first = time.perf_counter()
        output = [token]
        accepted = attempted = rounds = 0
        disabled = False
        while len(output) < count and token not in (200006, 200010):
            begin = time.perf_counter()
            # Calibrate on one ordinary step before choosing a draft path.
            n = min(depth, count - len(output) - 1) if self.usual or not adaptive else 0
            seq = [token]
            if n:
                seq += self.propose(token, n)
                attempted += n
                rounds += 1
            pos = len(self.tokens)
            states = self.m.forward(seq, pos)
            used = 0
            for j, x in enumerate(states):
                token = int(self.m.head(x).argmax())
                output.append(token)
                used += 1
                if j == n or token != seq[j + 1]:
                    break
                accepted += 1
                if token in (200006, 200010):
                    break
            # Discard every unverified slot. Next forward overwrites the rejected suffix.
            self.tokens.extend(seq[:used])
            self.taps[pos : pos + used] = states[:used]
            dt = (time.perf_counter() - begin) / used
            if not n:
                self.usual = 0.8 * self.usual + 0.2 * dt if self.usual else dt
            elif adaptive and (dt > self.usual or used == 1):
                disabled = True
                depth = 0
        elapsed = time.perf_counter() - first
        return output, {
            "cached": cached,
            "ttft": first - start,
            "tps": (len(output) - 1) / max(1e-9, elapsed),
            "accepted": accepted,
            "attempted": attempted,
            "rounds": rounds,
            "disabled": disabled,
        }

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def complete(self, prompt, count=16, depth=0):
        ids = self.encode(prompt)
        output, stats = self.generate(ids, count, depth)
        return (
            self.tok.decode(output, skip_special_tokens=True),
            len(ids),
            len(output),
            stats,
        )
