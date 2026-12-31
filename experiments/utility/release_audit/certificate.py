"""Real rank lower bound using only exact integer comparisons for the certificate."""
from fractions import Fraction
import hashlib
import numpy as np


def inertia(matrix, threshold):
    """# eigenvalues strictly above threshold via signs of leading minors.

    Bareiss elimination, symmetric upper triangle only. Reject a zero pivot
    rather than infer a sign. Each pivot is a leading principal determinant.
    """
    a = matrix.tolist()
    m = len(a)
    for i in range(m):
        a[i][i] -= threshold
    prev, positive = 1, 0
    for k in range(m):
        pivot = a[k][k]
        if not pivot:
            raise ArithmeticError("zero leading minor")
        positive += (pivot > 0) == (prev > 0)
        for i in range(k+1, m):
            v = a[k][i]
            for j in range(i, m):
                a[i][j], rest = divmod(pivot*a[i][j] - v*a[k][j], prev)
                assert rest == 0
        prev = pivot
    return positive


def scaled_gram(total, n, t, x, w):
    """T' M_w T = A / denominator, with T the Q16 product mean."""
    u, v = w.as_integer_ratio()
    x = x.astype(object)
    d = len(total)
    length = d*t + int(np.sum(x*x))
    z = x @ total
    a = ((v-u)*length + u*d*t)*(total.T @ total) + (u*d)*(z.T @ z)
    return a, (n*2**32)**2 * length * v


def lower_bound(total, n, t, x, w, rank=8):
    a, den = scaled_gram(total, n, t, x, w)
    trace = int(np.trace(a))
    # Eigenvalue approximations propose integer upper endpoints only.
    approx = np.linalg.eigvalsh(a.astype(float))[::-1]
    checks = []
    for j in range(rank):
        for exponent in (44, 39, 34, 29, 24, 19, 14):
            cap = int(approx[j]) + (trace >> exponent) + 1
            try:
                count = inertia(a, cap)
            except ArithmeticError:
                continue
            if count <= j:
                checks.append(dict(index=j+1, upper=cap, above=count))
                break
        else:
            raise ArithmeticError("no certified upper endpoint")
    lower = trace - sum(row["upper"] for row in checks)
    return dict(weight=w.as_integer_ratio(), rank=rank, trace=trace, denominator=den,
                matrix_sha256=hashlib.sha256(str(a.tolist()).encode()).hexdigest(),
                upper_checks=checks, tail_lower_numerator=lower, tail_lower=float(Fraction(lower, den)),
                excludes_rank=(250000*lower > den), margin_integer=250000*lower-den)


def recheck(total, n, t, x, result):
    u, v = result["weight"]
    a, den = scaled_gram(total, n, t, x, Fraction(u, v))
    assert 0 <= u <= v and v > 0 and den == result["denominator"]
    assert hashlib.sha256(str(a.tolist()).encode()).hexdigest() == result["matrix_sha256"]
    checks = result["upper_checks"]
    assert len(checks) == result["rank"] == 8
    for j, row in enumerate(checks):
        assert row["index"] == j+1 and inertia(a, row["upper"]) == row["above"] <= j
    assert int(np.trace(a)) == result["trace"]
    low = int(np.trace(a)) - sum(c["upper"] for c in checks)
    assert low == result["tail_lower_numerator"]
    assert 250000*low-den == result["margin_integer"]
    assert result["excludes_rank"] == (250000*low > den)
