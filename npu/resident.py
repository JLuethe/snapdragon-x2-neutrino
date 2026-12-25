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
            used += aligned
        if len(model.dense) < 24:
            break
    return used
