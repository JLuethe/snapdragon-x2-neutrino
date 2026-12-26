"""Demand-filled packed expert slots. Keys are physical layer and expert ID."""

from collections import OrderedDict

SLOT = 2304 * (2304 + 1152) // 4
LOCAL = (256 << 20) // SLOT


class Policy:
    def __init__(self, capacity):
        if capacity < 128:
            raise ValueError("need room for a complete routed set")
        self.capacity = capacity
        self.entries = OrderedDict()
        self.last = {}
        self.hits = self.predicted = self.selected = 0

    def reserve(self, layer, protected, count):
        """Reserve only evictable slots, never the set being read by the DSP."""
        for key in sorted(self.last.get(layer, set())):
            if not count:
                break
            if key in self.entries:
                continue
            slot = len(self.entries)
            if slot == self.capacity:
                victim = next(
                    (k for k in self.entries if k[0] not in (protected, layer)), None
                )
                if victim is None:
                    break
                slot = self.entries.pop(victim)
            self.entries[key] = slot
            count -= 1
            yield key[1], slot

    def route(self, layer, experts):
        keys = [(layer, e) for e in experts]
        if not keys or len(set(keys)) != len(keys) or len(keys) > 128:
            raise ValueError("invalid route")
        predicted = self.last.get(layer, set())
        self.last[layer] = set(keys)
        self.predicted += len(predicted.intersection(keys))
        self.selected += len(keys)
        # Protect every hit in this batch before evicting any older entry.
        for key in keys:
            if key in self.entries:
                self.entries.move_to_end(key)
        result = []
        for key in keys:
            hit = key in self.entries
            if hit:
                slot = self.entries[key]
                self.hits += 1
            else:
                slot = len(self.entries)
                if slot == self.capacity:
                    _, slot = self.entries.popitem(last=False)
                self.entries[key] = slot
            result.append((key[1], slot, hit))
        return result


class PackedCache:
    def __init__(self, g, extra=300, executor=None):
        from session_htp import attach

        if g.layout.paged or g.hot or g.packed or len(g.dense) != 24 or g.pos:
            raise ValueError("cache requires dense-only residency before generation")
        self.local = g.s.buf[96 << 20 : 352 << 20]
        self.external = None
        while extra > 0:
            self.external = attach(g.s, extra * SLOT)
            if self.external is not None:
                break
            extra = max(0, extra - 16)
        self.policy = Policy(LOCAL + extra)
        g.ctl[1:3] = [g.bank_count, extra]
        g.call(33, 0)
        g.bank_count += int(extra > 0)
        self.loaded = 0
        self.executor = executor
        self.dirty = set()
        self.prefetched = self.useful = 0
        g.adaptive = self

    def load(self, g, layer, e, slot):
        dest = self.local if slot < LOCAL else self.external
        off = (slot if slot < LOCAL else slot - LOCAL) * SLOT
        start = off
        for kind in ("gu", "dn"):
            data = g.file[f"L{layer:02}.{kind}{e}"]
            if off + len(data) > start + SLOT:
                raise ValueError("expert too large")
            dest[off : off + len(data)] = data
            off += len(data)
        self.loaded += off - start
        self.dirty.add(slot)

    def prefetch(self, g, layer, protected):
        # A wide prompt union overpredicts the next decode step.
        if len(self.policy.last.get(layer, ())) > 8:
            return
        for e, slot in self.policy.reserve(layer, protected, 4):
            self.load(g, layer, e, slot)
            self.prefetched += 1

    def fill(self, g, layer, experts):
        for e, slot, hit in self.policy.route(layer, experts):
            if not hit:
                self.load(g, layer, e, slot)
            elif slot in self.dirty:
                self.useful += 1
            g.ctl[200 + e] = slot | (65536 if slot in self.dirty else 0)
            self.dirty.discard(slot)
