"""Order-0 Ordered Statistics Decoding (OSD-0) post-processing (Roffe et al., 2020)."""

import numpy as np

from src.models.steancode import SteaneCode


def osd0_recovery(
    syndrome: np.ndarray,
    posteriors: np.ndarray,
    check_matrix: np.ndarray = SteaneCode.H,
) -> np.ndarray:
    """Resolves syndrome mismatch using BP's posterior flip-probability ranking.

    Ranks qubits from most to least likely to have flipped (`posteriors`), picks a full-rank
    basis of columns of `check_matrix` from the highest-ranked qubits, sets all remaining
    qubits to 0, and solves `H[:, basis] @ x = syndrome (mod 2)` via GF(2) elimination.
    """
    h = np.asarray(check_matrix, dtype=np.int8) % 2
    syn = np.asarray(syndrome, dtype=np.int8) % 2
    probs = np.asarray(posteriors, dtype=float)
    m, n = h.shape

    if not np.any(syn):
        return np.zeros(n, dtype=np.int8)

    # Order qubits from highest posterior error probability to lowest.
    order = np.argsort(-probs, kind="stable")

    # Select linearly independent columns of H in descending posterior order.
    pivot_cols: list[int] = []
    basis: list[tuple[int, np.ndarray]] = []
    for q_idx in order:
        col = h[:, int(q_idx)].copy()
        for pivot_row, basis_vec in basis:
            if col[pivot_row]:
                col ^= basis_vec
        nonzero = np.flatnonzero(col)
        if len(nonzero) > 0:
            basis.append((int(nonzero[0]), col))
            pivot_cols.append(int(q_idx))
            if len(pivot_cols) == m:
                break

    # Solve H[:, pivot_cols] @ x = syn (mod 2) via Gauss-Jordan elimination.
    rank = len(pivot_cols)
    mat = h[:, pivot_cols].copy()
    rhs = syn.copy()
    pivot_rows: list[int] = []

    row_cursor = 0
    for col_idx in range(rank):
        candidates = np.flatnonzero(mat[row_cursor:, col_idx])
        if len(candidates) == 0:
            continue
        piv = row_cursor + int(candidates[0])
        if piv != row_cursor:
            mat[[row_cursor, piv]] = mat[[piv, row_cursor]]
            rhs[row_cursor], rhs[piv] = rhs[piv], rhs[row_cursor]
        for row in range(m):
            if row != row_cursor and mat[row, col_idx]:
                mat[row] ^= mat[row_cursor]
                rhs[row] ^= rhs[row_cursor]
        pivot_rows.append(row_cursor)
        row_cursor += 1

    recovery = np.zeros(n, dtype=np.int8)
    for col_idx, row_idx in enumerate(pivot_rows):
        recovery[pivot_cols[col_idx]] = rhs[row_idx]
    return recovery
