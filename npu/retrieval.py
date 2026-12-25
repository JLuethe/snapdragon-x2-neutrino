"""Matched text probes. The legacy sequence inadvertently teaches a wrong answer."""

LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)

QUERY = "\nThe lighthouse access word is"


def checkpoints(tok, limit, cumulative=True):
    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    prefix = ids(
        "The lighthouse access word is Paris. Remember the lighthouse access word.\n"
    )
    query = ids(QUERY)
    filler = ids(
        "At dusk, the fishing boats returned to the harbour. The tide was rising. A keeper checked the lantern and wrote the weather report.\n"
    )
    # Always position filler in the same slots in both conditions. Only replace
    # the earlier queries, leaving the following 'At dusk' and final query intact.
    seq = prefix.copy()
    prior = []
    for n in LENGTHS:
        if n > limit:
            break
        need = n - len(seq) - len(query)
        seq.extend((filler * (1 + need // len(filler)))[:need])
        seq.extend(query)
        case = seq.copy()
        if not cumulative:
            for pos in prior:
                case[pos - len(query) : pos] = (
                    filler * (1 + len(query) // len(filler))
                )[: len(query)]
        prior.append(n)
        assert len(case) == n
        yield case


def next_cut(pos, length, query_length):
    """Leave one filler token and the question in a single reversible batch."""
    if not 1 <= query_length <= 16:
        raise ValueError("query exceeds rollback slack")
    boundary = length - query_length - 1
    if pos < boundary:
        return min(pos + 17, boundary)
    if pos != boundary:
        raise ValueError("invalid rollback boundary")
    return length
