"""Public scorer controls. Python integer arithmetic supplies expected u64 results."""

MAX = 2**64 - 1
INPUTS = (
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 1),
    (2, 3),
    (3, 2),
    (7, 4),
    (8, 8),
    (15, 16),
    (50, 5),
    (64, 63),
    (127, 64),
    (255, 17),
    (256, 255),
    (0x123456789ABCDEF0, 0xFEDCBA9876543210),
    (2**63, 2),
    (MAX, 0),
    (MAX, 1),
    (MAX - 1, MAX),
    (MAX, MAX),
)


def examples():
    tasks = {}

    def add(name, rust, expected):
        tasks["public-" + name] = {
            "family": family,
            "requirement": name.replace("-", " "),
            "arguments": ["x", "y"],
            "control": rust,
            "vectors": [[x, y, int(expected(x, y))] for x, y in INPUTS],
        }

    family = "overflow"
    add("wrapping-sum", "x.wrapping_add(y)", lambda x, y: (x + y) & MAX)
    add("wrapping-difference", "x.wrapping_sub(y)", lambda x, y: (x - y) & MAX)
    add("wrapping-product", "x.wrapping_mul(y)", lambda x, y: (x * y) & MAX)
    add("saturated-sum", "x.saturating_add(y)", lambda x, y: min(MAX, x + y))
    add("saturated-product", "x.saturating_mul(y)", lambda x, y: min(MAX, x * y))
    add(
        "positive-remainder-after-debit",
        "x.saturating_sub(y)",
        lambda x, y: max(0, x - y),
    )
    add(
        "carry-out-of-sum", "(x.wrapping_add(y) < x) as u64", lambda x, y: (x + y) >> 64
    )
    add(
        "upper-product-word",
        "(((x as u128)*(y as u128)) >> 64) as u64",
        lambda x, y: (x * y) >> 64,
    )
    add("negate-modulo-word", "0u64.wrapping_sub(x)", lambda x, y: (-x) & MAX)
    add(
        "square-or-zero-on-overflow",
        "x.checked_mul(x).unwrap_or(0)",
        lambda x, y: x * x if x * x <= MAX else 0,
    )

    family = "division"
    add(
        "quotient-or-zero",
        "x.checked_div(y).unwrap_or(0)",
        lambda x, y: x // y if y else 0,
    )
    add(
        "remainder-or-dividend",
        "if y == 0 { x } else { x % y }",
        lambda x, y: x % y if y else x,
    )
    add("floor-average", "x.midpoint(y)", lambda x, y: (x + y) // 2)
    add("round-half-up", "(x >> 1) + (x & 1)", lambda x, y: (x + 1) // 2)
    add("last-decimal-digit", "x % 10", lambda x, y: int(str(x)[-1]))
    add("whole-minutes", "x / 60", lambda x, y: x // 60)
    add("bytes-for-bits", "x.div_ceil(8)", lambda x, y: (x + 7) // 8)
    add(
        "multiple-of-nonzero-divisor",
        "(y != 0 && x % y == 0) as u64",
        lambda x, y: y and x % y == 0,
    )
    add(
        "round-down-to-block",
        "x - (x % y.max(1))",
        lambda x, y: (x // y) * y if y else x,
    )
    add("floor-three-quarters", "((x as u128)*3/4) as u64", lambda x, y: 3 * x // 4)

    family = "bits"
    add("common-bits", "x & y", lambda x, y: x & y)
    add("combined-bits", "x | y", lambda x, y: x | y)
    add("different-bits", "x ^ y", lambda x, y: x ^ y)
    add("remove-mask", "x & (y ^ u64::MAX)", lambda x, y: x & ~y)
    add("lowest-set-bit", "x & 0u64.wrapping_sub(x)", lambda x, y: x & -x)
    add("clear-lowest-set-bit", "x & x.wrapping_sub(1)", lambda x, y: x & (x - 1))
    add(
        "fill-through-lowest-set-bit",
        "x | x.wrapping_sub(1)",
        lambda x, y: (x | (x - 1)) & MAX,
    )
    add(
        "set-lowest-zero-bit", "x | x.wrapping_add(1)", lambda x, y: (x | (x + 1)) & MAX
    )
    add("binary-to-gray-code", "x ^ (x >> 1)", lambda x, y: x ^ (x // 2))
    add("invert-word", "u64::MAX - x", lambda x, y: ~x & MAX)

    family = "fields"
    add("low-byte", "x as u8 as u64", lambda x, y: x % 256)
    add("high-byte", "x >> 56", lambda x, y: x // 2**56)
    add(
        "join-low-bytes",
        "((x & 255) << 8) | (y & 255)",
        lambda x, y: (x % 256) * 256 + y % 256,
    )
    add(
        "swap-word-halves",
        "(x << 32) | (x >> 32)",
        lambda x, y: x % 2**32 * 2**32 + x // 2**32,
    )
    add(
        "replace-low-nibble",
        "x - (x & 15) + (y & 15)",
        lambda x, y: x // 16 * 16 + y % 16,
    )
    add("indexed-bit", "(x >> (y % 64)) & 1", lambda x, y: (x >> (y & 63)) % 2)
    add("toggle-indexed-bit", "x ^ (1u64 << (y & 63))", lambda x, y: x ^ 2 ** (y % 64))
    add(
        "little-endian-byte-index",
        "(x >> ((y & 7)*8)) & 255",
        lambda x, y: x.to_bytes(8, "little")[y % 8],
    )
    add(
        "pack-two-flags",
        "((x != 0) as u64)*2 + (y != 0) as u64",
        lambda x, y: 2 * bool(x) + bool(y),
    )
    add(
        "rotate-left-one",
        "(x << 1) | (x >> 63)",
        lambda x, y: (2 * x & MAX) + x // 2**63,
    )

    family = "predicates"
    add(
        "power-of-two",
        "(x != 0 && x & (x-1) == 0) as u64",
        lambda x, y: x.bit_count() == 1,
    )
    add(
        "one-bit-apart",
        "((x ^ y) != 0 && (x ^ y) & (x ^ y).wrapping_sub(1) == 0) as u64",
        lambda x, y: (x ^ y).bit_count() == 1,
    )
    add("fits-in-byte", "(x <= 255) as u64", lambda x, y: x.bit_length() <= 8)
    add("same-parity", "((x ^ y) & 1 == 0) as u64", lambda x, y: x % 2 == y % 2)
    add(
        "nonzero-disjoint-masks",
        "(x != 0 && y != 0 && x & y == 0) as u64",
        lambda x, y: bool(x and y and not x & y),
    )
    add("mask-includes-all", "(x & y == y) as u64", lambda x, y: x | y == x)
    add("ascii-digit", "(x >= 48 && x <= 57) as u64", lambda x, y: 48 <= x <= 57)
    add(
        "strictly-between-zero-and-y", "(x > 0 && x < y) as u64", lambda x, y: 0 < x < y
    )
    add(
        "leap-year",
        "(x%4 == 0 && (x%100 != 0 || x%400 == 0)) as u64",
        lambda x, y: x % 400 == 0 or (x % 4 == 0 and x % 100 != 0),
    )
    add(
        "even-nonzero-pair",
        "(x != 0 && y != 0 && (x | y) & 1 == 0) as u64",
        lambda x, y: bool(x and y and x % 2 == y % 2 == 0),
    )

    family = "ranges"
    add("absolute-distance", "x.max(y) - x.min(y)", lambda x, y: abs(x - y))
    add("larger-endpoint", "core::cmp::max(x,y)", lambda x, y: max(x, y))
    add("smaller-endpoint", "core::cmp::min(x,y)", lambda x, y: min(x, y))
    add("clamp-to-byte", "x.clamp(0,255)", lambda x, y: min(255, x))
    add(
        "distance-to-next-nonzero-boundary",
        "y - x % y.max(1)",
        lambda x, y: y - x % y if y else 0,
    )
    add("reverse-byte-intensity", "255 - x.min(255)", lambda x, y: max(0, 255 - x))
    add("circular-hour-distance", "(y%24 + 24 - x%24) % 24", lambda x, y: (y - x) % 24)
    add(
        "strict-interior-count",
        "(x.max(y)-x.min(y)).saturating_sub(1)",
        lambda x, y: max(0, abs(y - x) - 1),
    )
    add("centered-byte-distance", "x.max(128) - x.min(128)", lambda x, y: abs(x - 128))
    add(
        "inclusive-span-saturating",
        "(x.max(y)-x.min(y)).saturating_add(1)",
        lambda x, y: min(MAX, abs(y - x) + 1),
    )
    # Pair each operation with a different valid expression from the same family.
    for name in {t["family"] for t in tasks.values()}:
        group = [t for t in tasks.values() if t["family"] == name]
        for i, task in enumerate(group):
            task["wrong"] = group[i - 1]["control"]
    return tasks
