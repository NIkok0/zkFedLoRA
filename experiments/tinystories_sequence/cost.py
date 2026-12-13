"""Independent byte count for the current BN254 joint proof wire format."""
import csv
import sys
from functools import cache

WIDTH = 64
LENGTHS = (4, 8, 16, 32, 64)
RANKS = (5, 9, 15, 17, 31, 33)


def ceil_power(x):
    return 1 << (x - 1).bit_length()


def opening(size):
    return 196 + 64 * (size.bit_length() - 1)


@cache
def cost(n, blocks):
    # X,G shared. Each block adds A,B,GradA,GradB,U,V,DeltaY,DeltaX.
    matrix = 4 + 2 * opening(n * WIDTH)
    for b in blocks:
        matrix += 4 * opening(b * WIDTH) + 2 * opening(n * b) + 2 * opening(n * WIDTH)
        matrix += 6 * 192
    for inner in {n, WIDTH, *blocks}:
        matrix += 64 + 416 * (inner.bit_length() - 1)
    header = 12 + 32 * (6 + 8 * len(blocks) + WIDTH * max(n, blocks[0]))
    return matrix, header, matrix + header + 164


@cache
def candidates(rank, limit=WIDTH, room=12):
    # At width 64 each block costs at least 4*580 + 2*196 + 2*580 + 1152
    # bytes. Thirteen blocks alone exceed the matrix wire cap.
    result = []
    while limit:
        if limit >= rank:
            result.append((limit,))
        elif room > 1:
            result.extend((limit, *tail) for tail in candidates(rank-limit, limit, room-1))
        limit //= 2
    return result


def best(n, rank, bounded=False):
    return min((b for b in candidates(rank) if cost(n, b)[0] <= 65536
                and (not bounded or sum(b) <= ceil_power(rank))),
               key=lambda b: cost(n, b)[2])


def label(blocks):
    return "+".join(map(str, blocks))


def grid():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["tokens", "rank", "blocks", "matrix_formula", "header_formula",
                     "bundle_formula", "padded_bundle_formula", "fixed8_policy_formula",
                     "bounded_blocks", "bounded_bundle_formula"])
    for n in LENGTHS:
        for r in range(1, WIDTH + 1):
            blocks = best(n, r)
            fixed = cost(n, best(8, r))
            bounded = best(n, r, bounded=True)
            writer.writerow([n, r, label(blocks), *cost(n, blocks), cost(n, (ceil_power(r),))[2],
                             fixed[2] if fixed[0] <= 65536 else "over_cap", label(bounded), cost(n, bounded)[2]])


if __name__ == "__main__":
    grid()
