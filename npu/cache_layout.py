"""Byte accounting for the v81 target, including alignment and rollback slack."""

from dataclasses import dataclass

M = 1 << 20
MODES = {
    "fp32": (32, 32),
    "fp16": (16, 16),
    "int8": (8, 8),
    "int4": (4, 4),
    "k8v4": (8, 4),
    "k4v8": (4, 8),
    "balanced": (8, 8),
    "compact": (8, 4),
}


def plane(n, bits):
    return n * 128 * bits + (((n * 32 + 127) // 128) * 128 if bits < 16 else 0)


@dataclass(frozen=True)
class Layout:
    context: int = 128
    mode: str = "fp32"
    draft: bool = True
    draft_int8: bool = False

    def __post_init__(self):
        if not 1 <= self.context <= 8192 or self.mode not in MODES:
            raise ValueError("unsupported context or KV precision")
        if self.mib > 2032:
            raise ValueError(
                "cache exceeds the HTP arena budget, use a smaller context or lower KV precision"
            )

    @property
    def target(self):
        return sum(
            8 * plane(self.context, b) + 40 * plane(min(self.context, 1040), b)
            for b in MODES[self.mode]
        )

    @property
    def size(self):
        bank = 2 * plane(self.context, 8) if self.draft_int8 else self.context * 8192
        return self.target + (3 * bank if self.draft else 0)

    @property
    def mib(self):
        return 392 + 1168 + (self.size + M - 1) // M
