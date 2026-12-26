"""Matched text probes. The legacy sequence inadvertently teaches a wrong answer."""

LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)

QUERY = "\nThe lighthouse access word is"


PROBES = {
    "lighthouse": (
        "The lighthouse access word is Paris. Remember the lighthouse access word.\n",
        QUERY,
        " Paris",
        "At dusk, the fishing boats returned to the harbour. The tide was rising. A keeper checked the lantern and wrote the weather report.\n",
    ),
    "archive": (
        "The archive code word is London. Remember the archive code word.\n",
        "\nThe archive code word is",
        " London",
        "The librarian sorted a box of letters. Two students copied the catalogue and returned the notebooks to a wooden shelf.\n",
    ),
    "garden": (
        "The garden password is blue. Remember the garden password.\n",
        "\nThe garden password is",
        " blue",
        "After the rain the gardener swept the path. A visitor stopped by the fountain and sketched the old trees in a notebook.\n",
    ),
}


def checkpoints(tok, limit, cumulative=True, probe="lighthouse"):
    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    intro, question, _, passage = PROBES[probe]
    prefix = ids(intro)
    query = ids(question)
    filler = ids(passage)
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
