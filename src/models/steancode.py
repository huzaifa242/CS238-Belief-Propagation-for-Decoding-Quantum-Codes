"""Math and data structures for the Steane [[7,1,3]]."""

import numpy as np

_STEANE_H = np.array(
    [
        [1, 0, 1, 0, 1, 0, 1],  # Check 1: {Q1, Q3, Q5, Q7}
        [0, 1, 1, 0, 0, 1, 1],  # Check 2: {Q2, Q3, Q6, Q7}
        [0, 0, 0, 1, 1, 1, 1],  # Check 3: {Q4, Q5, Q6, Q7}
    ],
    dtype=np.int8,
)
_STEANE_L = np.ones(7, dtype=np.int8)
_STEANE_H.flags.writeable = False
_STEANE_L.flags.writeable = False


class SteaneCode:
    """Stateless specification of the 7-qubit Steane CSS X-error sector."""

    H: np.ndarray = _STEANE_H
    L: np.ndarray = _STEANE_L
    num_checks: int = 3
    num_qubits: int = 7
    check_qubits: tuple[tuple[int, ...], ...] = tuple(
        tuple(int(i) for i in np.flatnonzero(_STEANE_H[j])) for j in range(3)
    )
    qubit_checks: tuple[tuple[int, ...], ...] = tuple(
        tuple(int(j) for j in np.flatnonzero(_STEANE_H[:, i])) for i in range(7)
    )

    def __init__(self) -> None:
        # Precompute all 8 syndrome cosets (E_0, E_1) and min-weight recoveries.
        ints = np.arange(128, dtype=np.uint8)[:, None]
        all_e = ((ints >> np.arange(7, dtype=np.uint8)) & 1).astype(np.int8)
        all_syn = (all_e @ self.H.T) % 2
        parities = (all_e @ self.L) % 2

        self._cosets: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
        self._min_recovery: dict[tuple[int, ...], np.ndarray] = {}

        for s_int in range(8):
            key = (s_int & 1, (s_int >> 1) & 1, (s_int >> 2) & 1)
            mask = np.all(all_syn == np.array(key, dtype=np.int8), axis=1)
            e0 = all_e[mask & (parities == 0)]
            e1 = all_e[mask & (parities == 1)]
            e0.flags.writeable = False
            e1.flags.writeable = False
            self._cosets[key] = (e0, e1)

            cands = all_e[mask]
            best = cands[int(np.argmin(np.sum(cands, axis=1)))].copy()
            best.flags.writeable = False
            self._min_recovery[key] = best

    def syndrome(self, error: np.ndarray) -> np.ndarray:
        """Computes 3-bit syndrome o = H @ e (mod 2)."""
        return (self.H @ np.asarray(error, dtype=np.int8)) % 2

    def logical_parity(self, error: np.ndarray) -> int:
        """Computes logical parity L @ e (mod 2) in {0, 1}."""
        return int(np.dot(self.L, np.asarray(error, dtype=np.int8)) % 2)

    def cosets(self, syndrome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (E_0(o), E_1(o)), each of shape (8, 7)."""
        key = tuple(int(x) for x in syndrome)
        return self._cosets[key]

    def min_weight_recovery(self, syndrome: np.ndarray) -> np.ndarray:
        """Returns unique weight-0/1 error matching `syndrome`."""
        return self._min_recovery[tuple(int(x) for x in syndrome)].copy()

    def is_corrupted(self, error: np.ndarray) -> bool:
        """True if `error` projects to a logical flip upon ideal readout."""
        err = np.asarray(error, dtype=np.int8)
        proj = err ^ self.min_weight_recovery(self.syndrome(err))
        return self.logical_parity(proj) == 1
