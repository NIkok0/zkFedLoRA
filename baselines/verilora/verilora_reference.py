"""CPU reference for published VeriLoRA arithmetic, using only synthetic data."""

from random import Random


FR = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
FP = 0x1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F6241EABFFFEB153FFFFB9FEFFFFFFFFAAAB
G1 = (
    0x17F1D3A73197D7942695638C4FA9AC0FC3688C4F9774B905A14E3A3F171BAC586C55E83FF97A1AEFFB3AF00ADB22C6BB,
    0x08B3F481E3AAA0F1A09E30ED741D8AE4FCF5E095D5D00AF600DB18CB2C04B3EDD03CC744A2888AE40CAA232946C5E7E1,
)
Q16 = 1 << 16


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def transpose(matrix):
    return list(zip(*matrix, strict=True))


def matmul(left, right, scalar=lambda x: x % FR):
    if len(left[0]) != len(right):
        raise ValueError("incompatible matrix dimensions")
    columns = transpose(right)
    return [
        [scalar(sum(a * b for a, b in zip(row, col, strict=True))) for col in columns]
        for row in left
    ]


def q16_round(x):
    return (x + Q16 // 2) // Q16


def mle_weights(point):
    """Little-endian index order for the Boolean hypercube."""
    weights = [1]
    for coordinate in point:
        weights = (
            [weight * (1 - coordinate) % FR for weight in weights]
            + [weight * coordinate % FR for weight in weights]
        )
    return weights


def field_dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True)) % FR


def fold(values, challenge):
    half = len(values) // 2
    return [
        (a + challenge * (b - a)) % FR
        for a, b in zip(values[:half], values[half:], strict=True)
    ]


def sumcheck_transcript(left, right, challenges):
    """Generate degree-two messages for the inner product of two MLEs."""
    size = 1 << len(challenges)
    left = left + [0] * (size - len(left))
    right = right + [0] * (size - len(right))
    messages = []
    for challenge in reversed(challenges):
        half = len(left) // 2
        coeffs = [0, 0, 0]
        for i in range(half):
            a, b = left[i], right[i]
            delta_a, delta_b = left[i + half] - a, right[i + half] - b
            coeffs[0] += a * b
            coeffs[1] += a * delta_b + b * delta_a
            coeffs[2] += delta_a * delta_b
        messages.append(tuple(coefficient % FR for coefficient in coeffs))
        left, right = fold(left, challenge), fold(right, challenge)
    return messages


def check_transcript(claim, messages, challenges, terminal):
    if len(messages) != len(challenges):
        return False
    for (c0, c1, c2), challenge in zip(messages, reversed(challenges), strict=True):
        if claim != (2 * c0 + c1 + c2) % FR:
            return False
        claim = (c0 + challenge * (c1 + challenge * c2)) % FR
    return claim == terminal


def check_matrix_relation(left, right, output, rng):
    rows, shared, cols = len(left), len(right), len(right[0])
    points = [
        [rng.randrange(FR) for _ in range((size - 1).bit_length())]
        for size in (rows, shared, cols)
    ]
    u, q, v = points
    u_weights, q_weights, v_weights = map(mle_weights, points)
    left_eval = [field_dot(col, u_weights[:rows]) for col in transpose(left)]
    right_eval = [field_dot(row, v_weights[:cols]) for row in right]
    claim = field_dot(
        [field_dot(row, v_weights[:cols]) for row in output], u_weights[:rows]
    )
    transcript = sumcheck_transcript(left_eval, right_eval, q)
    # This CPU test evaluates from the actual fixtures. A real verifier
    # needs authenticated openings for the terminal evaluations.
    terminal = (
        field_dot(left_eval, q_weights[:shared])
        * field_dot(right_eval, q_weights[:shared])
    ) % FR
    return check_transcript(claim, transcript, q, terminal)


def add_points(left, right):
    if left is None:
        return right
    if right is None:
        return left
    x1, y1 = left
    x2, y2 = right
    if x1 == x2 and (y1 + y2) % FP == 0:
        return None
    numerator, denominator = (3 * x1 * x1, 2 * y1) if left == right else (y2 - y1, x2 - x1)
    slope = numerator * pow(denominator % FP, -1, FP) % FP
    x3 = (slope * slope - x1 - x2) % FP
    return x3, (slope * (x1 - x3) - y1) % FP


def scale_point(value, point):
    result = None
    for bit in bin(value)[2:]:
        result = add_points(result, result)
        if bit == "1":
            result = add_points(result, point)
    return result


def msm(scalars, generators):
    result = None
    for scalar, generator in zip(scalars, generators, strict=True):
        result = add_points(result, scale_point(scalar % FR, generator))
    return result


def check_commitment_fold():
    """Check the row-MSM and one folding step using the real G1 group."""
    x, y = G1
    check((y * y - x * x * x - 4) % FP == 0, "G1 fixture off curve")
    check(scale_point(FR, G1) is None, "wrong G1 subgroup")
    generators = [scale_point(k, G1) for k in (3, 5, 11, 17)]
    rows = [[2, -1, 7, 3], [11, 0, 4, -9]]
    row_at = 13
    folded_row = [(a + row_at * (b - a)) % FR for a, b in zip(*rows, strict=True)]
    row_commitments = [msm(row, generators) for row in rows]
    folded_commitment = msm([1 - row_at, row_at], row_commitments)
    check(folded_commitment == msm(folded_row, generators), "row MLE mismatch")

    u = 19
    even_values, odd_values = folded_row[::2], folded_row[1::2]
    even_generators, odd_generators = generators[::2], generators[1::2]
    next_values = [(a + u * (b - a)) % FR for a, b in zip(even_values, odd_values, strict=True)]
    next_generators = [msm([u, 1 - u], [a, b]) for a, b in zip(even_generators, odd_generators, strict=True)]
    left, right = msm(even_values, odd_generators), msm(odd_values, even_generators)
    expected = msm([u * (1 - u), (1 - u) ** 2, u**2], [folded_commitment, left, right])
    check(msm(next_values, next_generators) == expected, "G1 opening-fold identity failed")


def check_lookup_identity():
    table = [(-2, 4), (-1, 1), (0, 0), (1, 1)]
    indices = [0, 1, 1, 3, 2, 2, 2, 3]
    multiplicities = [indices.count(i) for i in range(len(table))]
    compression, beta = 11, 97
    compressed = [(x + compression * y) % FR for x, y in table]
    inverses = [pow((beta + value) % FR, -1, FR) for value in compressed]
    queries = [compressed[i] for i in indices]
    query_sum = sum(pow((beta + value) % FR, -1, FR) for value in queries) % FR
    check(query_sum == field_dot(multiplicities, inverses), "lookup sum mismatch")
    check(all((beta + value) * inv % FR == 1 for value, inv in zip(compressed, inverses, strict=True)), "lookup inverse mismatch")


def main():
    rng = Random(20261209)

    def fixture(rows, cols):
        return [[rng.randint(-100, 100) for _ in range(cols)] for _ in range(rows)]

    # Non-square and non-power-of-two shapes exercise layout and zero padding.
    shapes = [(1, 1, 1, 1), (3, 5, 7, 2), (8, 16, 32, 4), (17, 31, 37, 3), (32, 64, 64, 8)]
    checks = 0
    for n, d_in, d_out, rank in shapes:
        for _ in range(4):
            x = fixture(n, d_in)
            g = fixture(n, d_out)
            a = fixture(rank, d_out)
            b = fixture(d_in, rank)
            xt, at = transpose(x), transpose(a)
            dense = matmul(xt, g)
            reduced = matmul(g, at)
            xb = matmul(x, b)
            dense_gb, low_rank_gb = matmul(dense, at), matmul(xt, reduced)
            dense_ga, low_rank_ga = matmul(transpose(b), dense), matmul(transpose(xb), g)
            check(dense_gb == low_rank_gb and dense_ga == low_rank_ga, "field mismatch")
            for left, right, output in [(xt, g, dense), (dense, at, dense_gb), (g, at, reduced), (xt, reduced, low_rank_gb), (x, b, xb), (transpose(xb), g, low_rank_ga)]:
                check(check_matrix_relation(left, right, output, rng), "sumcheck relation mismatch")
                checks += 1
    invalid_output = [[3]]
    check(not check_matrix_relation([[1]], [[2]], invalid_output, rng), "invalid fixture accepted")
    print(f"Field equivalence: {len(shapes) * 4} fixtures; Sumcheck: {checks} relations and 1 rejection.")

    x, g, a = [[Q16 // 2]], [[1]], [[2 * Q16]]
    dense_q16 = matmul(matmul(x, g, q16_round), a, q16_round)[0][0]
    low_rank_q16 = matmul(x, matmul(g, a, q16_round), q16_round)[0][0]
    full_scale = Q16 * Q16
    once_dense = (matmul(matmul(x, g), a)[0][0] + full_scale // 2) // full_scale
    once_low_rank = (matmul(x, matmul(g, a))[0][0] + full_scale // 2) // full_scale
    check((dense_q16, low_rank_q16) == (2, 1), "Q16 counterexample mismatch")
    check(once_dense == once_low_rank, "common final rescaling mismatch")
    for value in range(-2 * Q16, 2 * Q16, 977):
        quotient = q16_round(value)
        check(-Q16 // 2 <= value - Q16 * quotient < Q16 // 2, "remainder out of range")
    print(f"Q16 intermediate rounding: dense={dense_q16}, low-rank={low_rank_q16} (encoded units).")

    check_commitment_fold()
    check_lookup_identity()
    print("BLS12-381 G1 row commitment/fold identities and tLookup mapping identity: passed.")

    n, d, r = 128, 4096, 8
    print(f"One adapter gradient at n={n}, d={d}, r={r}: "
          f"{(n + r) * d**2:,} -> {2 * n * d * r:,} field multiply terms (analytical).")
    print(f"Intermediate tensor: {d**2:,} -> {n * r:,} field elements (analytical).")


if __name__ == "__main__":
    main()
