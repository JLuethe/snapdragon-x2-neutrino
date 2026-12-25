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
    paged: bool = False
    global_mode: str | None = None
    recent: int = 0

    def __post_init__(self):
        if not 0 <= self.recent <= min(256, self.context):
            raise ValueError("recent FP16 window outside 0..256 or context")
        if self.paged and (self.draft or self.context % 4096):
            raise ValueError("paged mode requires a multiple of 4096 without draft")
        if (
            not 1 <= self.context <= (131072 if self.paged else 8192)
            or self.mode not in MODES
            or self.global_mode is not None
            and self.global_mode not in MODES
        ):
            raise ValueError("unsupported context or KV precision")
        if self.paged and self.mib * M + self.target - self.size > 3950 * M:
            raise ValueError("paged cache exceeds measured address budget")
        if self.mib > 2032:
            raise ValueError(
                "cache exceeds the HTP arena budget, use a smaller context or lower KV precision"
            )

    @property
    def initial(self):
        return 4096 if self.paged else self.context

    @property
    def global_bits(self):
        return MODES[self.global_mode or self.mode]

    @property
    def page_bytes(self):
        return 8 * sum(plane(4096, b) for b in self.global_bits)

    def storage(self, n):
        ring = 48 * (self.recent + 16) * 4096 if self.recent else 0
        return (
            ring
            + 8 * sum(plane(n, b) for b in self.global_bits)
            + 40 * sum(plane(min(n, 1040), b) for b in MODES[self.mode])
        )

    @property
    def target(self):
        return self.storage(self.context)

    @property
    def size(self):
        bank = 2 * plane(self.context, 8) if self.draft_int8 else self.context * 8192
        return self.storage(self.initial) + (3 * bank if self.draft else 0)

    @property
    def mib(self):
        return 392 + 1168 + (self.size + M - 1) // M
