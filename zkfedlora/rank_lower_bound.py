"""Offline rank-infeasibility witnesses. These subspaces are NOT zero knowledge.

For column prefix Q_k, Q_k^T (M^T M - b_k I) Q_k positive definite
implies sigma_k(M)^2 > b_k by the min-max principle. Eckart-Young
then lower-bounds every rank-r squared Frobenius residual by the sum
of the certified bounds k=r+1,...,s. No orthogonality assumption.
"""
import numpy as np


def positive_definite(matrix):
    """Sylvester criterion using exact fraction-free elimination."""
    a = matrix.copy()
    previous = 1
    for i in range(len(a)):
        pivot = a[i, i]
        if pivot <= 0:
            return False
        a[i+1:, i+1:] = (pivot*a[i+1:, i+1:] -
                          a[i+1:, i:i+1]*a[i:i+1, i+1:]) // previous
        previous = pivot
    return True


def verify_bound(target, rank, threshold, witness):
    """Use arbitrary precision integers throughout verification, fail closed."""
    m = np.asarray(target, dtype=object)
    q = np.asarray(witness["columns"], dtype=object)
    bounds = witness["bounds"]
    if (type(rank) is not int or rank < 0 or type(threshold) is not int or threshold < 0
            or m.ndim != 2 or not bounds or rank+len(bounds) > min(m.shape)
            or q.shape != (m.shape[1], rank+len(bounds))
            or any(type(v) is not int for a in (m, q) for v in a.flat)
            or any(type(v) is not int or v < 0 for v in bounds)
            or sum(bounds) <= threshold):
        raise ValueError("invalid or insufficient integer lower bound")
    y = m @ q
    gram, metric = y.T @ y, q.T @ q
    for k, bound in enumerate(bounds, rank+1):
        if not positive_definite(gram[:k, :k] - bound*metric[:k, :k]):
            raise ValueError(f"unproven singular value bound at index {k}")
    return sum(bounds)


def propose_bound(target, rank, threshold):
    """SVD proposes a short witness. Only the exact verifier decides."""
    _, singular, vt = np.linalg.svd(np.asarray(target, dtype=float), full_matrices=False)
    for bits in (20, 28, 36):
        bounds = []
        for k in range(rank+1, len(singular)+1):
            bounds.append(int(singular[k-1]**2 * 0.99999))
            if sum(bounds) <= threshold:
                continue
            witness = dict(columns=np.rint(vt[:k].T*(1 << bits)).astype(np.int64).tolist(), bounds=bounds)
            try:
                verify_bound(target, rank, threshold, witness)
                return witness
            except ValueError:
                break
    raise ValueError("could not certify infeasibility")


def verify_dominance(factors, rank, threshold, witness, *, client_rank=None):
    """Check strict diagonal dominance directly on low-rank integer products.

    factors are unweighted (B, A) pairs. The decision uses no floating point.
    The caller binds these pairs to the accepted client updates.
    """
    client_rank = rank if client_rank is None else client_rank
    q = np.asarray(witness["columns"], dtype=object)
    bounds = witness["bounds"]
    if (type(client_rank) is not int or client_rank <= 0 or type(rank) is not int or rank <= 0 or type(threshold) is not int or threshold < 0
            or not factors or not bounds or q.ndim != 2 or q.shape[1] != rank+len(bounds)
            or q.shape[0] < q.shape[1] or any(type(x) is not int for x in q.flat)
            or any(type(t) is not int or t < 0 for t in bounds) or sum(bounds) <= threshold):
        raise ValueError("invalid dominance witness")
    y = None
    for left, right in factors:
        b, a = np.asarray(left, dtype=object), np.asarray(right, dtype=object)
        if (b.ndim != 2 or b.shape[1] != client_rank or a.shape != (client_rank, q.shape[0])
                or b.shape[0] < q.shape[1] or (y is not None and b.shape[0] != y.shape[0])
                or any(type(x) is not int for mat in (b, a) for x in mat.flat)):
            raise ValueError("invalid client factors")
        partial = b @ (a @ q)
        y = partial if y is None else y + partial
    gram, metric = y.T @ y, q.T @ q
    for k, bound in enumerate(bounds, rank+1):
        if bound == 0:
            continue
        h = gram[:k, :k] - bound*metric[:k, :k]
        for i in range(k):
            if h[i, i] <= sum(abs(h[i, j]) for j in range(k) if i != j):
                raise ValueError("insufficient diagonal margin")
    return sum(bounds)


def propose_dominance(target, factors, rank, threshold, *, client_rank=None):
    """Pick a spectral margin, then search for a small integer subspace."""
    _, singular, vt = np.linalg.svd(np.asarray(target, dtype=float), full_matrices=False)
    for k in range(rank+1, len(singular)+1):
        tail = singular[rank:k]**2
        if tail.sum() <= threshold:
            continue
        bounds = [int(v*(1+threshold/tail.sum())/2) for v in tail]
        for bits in range(4, 41):
            q = np.rint(vt[:k].T*(1 << bits)).astype(np.int64).tolist()
            witness = dict(columns=q, bounds=bounds)
            try:
                verify_dominance(factors, rank, threshold, witness, client_rank=client_rank)
            except ValueError:
                continue
            verify_bound(target, rank, threshold, witness)
            return witness, bits
    raise ValueError("no diagonally dominant witness found")


def prefix_bounds(target, first, terms, shift, *, balance=False):
    """Conservative integer bounds for nested singular subspaces.

    For each prefix ensure G_ii - sum|G_ij| > b*(H_ii + sum|H_ij|).
    The circuit checks the sharper inequality on G-bH itself.
    """
    if not (first >= 1 and terms >= 1 and first+terms-1 <= min(np.shape(target))
            and 1 <= shift <= 25):
        raise ValueError("invalid prefix dimensions or precision")
    _, singular, vt = np.linalg.svd(np.asarray(target, dtype=float), full_matrices=False)
    directions = vt[:first+terms-1].T
    scale = 1 << shift
    if balance:
        # Rescale columns to reduce cross terms from large singular directions.
        # SVD and scaling are untrusted. Only integer inequalities decide.
        s = singular[:directions.shape[1]]
        relative = np.maximum(s[first-1], 1.0) / np.maximum(s, 1.0)
        scale = ((1 << 26)-1) / np.max(abs(directions), axis=0) * np.minimum(relative, 1.0)
    q = np.asarray(np.rint(directions * scale).astype(np.int64).tolist(), dtype=object)
    if any(abs(v) >= 1 << 26 for v in q.flat):
        raise ValueError("direction outside signed 27-bit range")
    y = np.asarray(target, dtype=object) @ q
    g, h = y.T @ y, q.T @ q
    bounds = []
    for k in range(first, first+terms):
        bound = 2**64-1
        for i in range(k):
            margin = g[i, i] - sum(abs(g[i, j]) for j in range(k) if j != i)
            divisor = sum(abs(h[i, j]) for j in range(k))
            if divisor == 0 or margin <= 0:
                bound = 0
                break
            bound = min(bound, (margin-1)//divisor)
        bounds.append(int(bound))
    return dict(columns=q.tolist(), bounds=bounds)


def select_certificate(target, factors, first, threshold, client_rank, sizes=(3, 6, 9)):
    """Select a compiled shape before proving. None means inconclusive."""
    if type(threshold) is not int or threshold < 0:
        raise ValueError("invalid threshold")
    for n in sizes:
        witness = prefix_bounds(target, first, n, 25, balance=True)
        if sum(witness["bounds"]) > threshold:
            verify_dominance(factors, first-1, threshold, witness, client_rank=client_rank)
            return witness
    return None
