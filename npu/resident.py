"""Persistent dense banks first, then whole experts for repeated layers."""

from image import M
from session_htp import attach

ORDER = [*range(6, 18), *range(6), *range(18, 24)]


def pin(model, budget):
    if model.pos or model.trace[-1][0] != 3:
        raise ValueError("pin once before inference")
    used = index = 0
    for kind in (0, 1):
        step = 1 if kind else 3
        for start in range(0, 24, step):
            group = ORDER[start : start + step]
            items = []
            offset = 0
            for i in group:
                names = (
                    [str(i)]
                    if not kind
                    else [f"L{i:02}.{k}{j}" for k in ("gu", "dn") for j in range(128)]
                )
                chunks = [model.file[name] for name in names]
                size = sum(map(len, chunks))
                items.append((i, offset, size, chunks))
                offset = (offset + size + 127) & ~127
            aligned = (offset + 4095) & ~4095
            if used + aligned > budget * M:
                continue
            bank = attach(model.s, aligned)
            if bank is None:
                return used
            for i, offset, size, chunks in items:
                model.ctl[1:5] = [index, i, kind, offset]
                for data in chunks:
                    bank[offset : offset + len(data)] = data
                    offset += len(data)
                model.s.check()
                model.call(17, size)
                (model.packed if kind else model.dense).add(i)
            index += 1
            model.bank_count = index
            used += aligned
        if len(model.dense) < 24:
            break
    return used


def expand_hot(model, count):
    """Freeze a bounded selection from completed routes, between requests."""
    from probe import File

    if model.layout.paged or model.ctl[32] or not 1 <= count <= 128:
        raise ValueError("expanded cache needs HVX and unpaged storage")
    keys = [k for k, _ in model.routes.most_common() if k not in model.hot][:count]
    expanded = File("int8")
    for start in range(0, len(keys), 16):
        group = keys[start : start + 16]
        size = len(group) * 2304 * (2304 + 1152)
        bank = attach(model.s, size)
        if bank is None:
            break
        offset = 0
        for j, (i, e) in enumerate(group):
            model.ctl[64 + j] = 128 * i + e
            for kind, n in (("gu", 2304), ("dn", 1152)):
                a = expanded[f"L{i:02}.{kind}{e}"]
                if a.shape != (2304, n) or a.dtype != "i1":
                    raise ValueError("bad expanded matrix")
                bank[offset : offset + a.nbytes] = a.view("u1").reshape(-1)
                offset += a.nbytes
        model.ctl[1:3] = [model.bank_count, len(group)]
        model.s.check()
        model.call(25, size)
        model.hot.update(group)
        model.bank_count += 1
        model.pinned += size
    return len(model.hot)
