"""Reorder a single packed Mac expert into server row order without dequantizing."""


def server_order(block, rows, cols, rate):
    if rate not in range(4, 9) or rows % 32 or cols % 64:
        raise ValueError("unsupported tile dimensions or rate")
    width = 2 * rate
    stride = cols // 64 * width
    if len(block) != rows * stride:
        raise ValueError("wrong expert block length")
    # Each 32-row tile groups the first eight bytes by lane, then
    # the optional 4-byte and 2-byte tails. Reverse each word independently.
    groups = {4: (8,), 5: (8, 2), 6: (8, 4), 7: (8, 4, 2), 8: (16,)}[rate]
    out = bytearray(len(block))
    for start in range(0, len(block), 32 * stride):
        for col in range(0, stride, width):
            tile = start + col * 32
            pos = 0
            for group in groups:
                word = min(group, 4)
                for byte in range(group):
                    src = tile + 32 * pos + (byte ^ (word - 1))
                    dst = start + col + pos + byte
                    out[dst:dst + stride * 32:stride] = block[src:src + group * 32:group]
                pos += group
    return out
