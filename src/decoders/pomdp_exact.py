"""Exact 128-state belief-space POMDP decoder for the 7-qubit Steane code.

Because the Steane code has only n = 7 qubits, all 2^7 = 128 joint regime states
theta_t in {low, high}^7 can be tracked exactly via HMM forward filtering without oracle
access. This provides the Bayes-optimal non-oracle upper bound against which scalable
O(n) factored Sequential BP can be benchmarked.
"""

from functools import lru_cache

import numpy as np

from src.clients.base_decoder import BaseDecoder
from src.clients.quantum_client import QuantumClient
from src.models.steancode import SteaneCode

_INTS_128 = np.arange(128, dtype=np.uint8)[:, None]
_THETAS_128 = ((_INTS_128 >> np.arange(7, dtype=np.uint8)) & 1).astype(np.int8)
_THETAS_128_FLOAT = _THETAS_128.astype(float)
_HAMMING_128 = np.sum(_THETAS_128[:, None, :] != _THETAS_128[None, :, :], axis=2)


@lru_cache(maxsize=64)
def _precompute_hmm_tables(
    p_low: float, p_high: float, q_switch: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precomputes exact coset likelihoods and regime transition matrix for Steane.

    Returns:
        (coset_member_probs, coset_sums, obs_probs, transition_matrix) where:
          - coset_member_probs: shape (8, 2, 8, 128) -> P(e | theta) per syndrome, family, member
          - coset_sums:         shape (8, 2, 128)    -> sum_{e in E_k(o)} P(e | theta)
          - obs_probs:          shape (8, 128)       -> P(o | theta)
          - transition_matrix:  shape (128, 128)     -> P(theta_{t+1} | theta_t)
    """
    code = SteaneCode()
    flip_probs = np.where(_THETAS_128 == 1, p_high, p_low)  # (128, 7)

    coset_member_probs = np.zeros((8, 2, 8, 128), dtype=float)
    for syn_idx in range(8):
        syn = np.array([(syn_idx >> bit) & 1 for bit in range(3)], dtype=np.int8)
        families = code.cosets(syn)
        for fam_idx, family in enumerate(families):
            flipped = family.astype(bool)[:, None, :]  # (8, 1, 7)
            coset_member_probs[syn_idx, fam_idx] = np.prod(
                np.where(flipped, flip_probs[None, :, :], 1.0 - flip_probs[None, :, :]),
                axis=2,
            )

    coset_sums = coset_member_probs.sum(axis=2)  # (8, 2, 128)
    obs_probs = coset_sums.sum(axis=1)  # (8, 128)
    transition = (q_switch**_HAMMING_128) * ((1.0 - q_switch) ** (7 - _HAMMING_128))
    return coset_member_probs, coset_sums, obs_probs, transition


def _syndrome_index(syndrome: np.ndarray) -> int:
    return int(syndrome[0]) + 2 * int(syndrome[1]) + 4 * int(syndrome[2])


class ExactSteanePOMDPDecoder(BaseDecoder):
    """Exact joint-belief POMDP decoder over all 2^7 = 128 Steane noise regimes.

    Tracks `b_t(theta) = P(theta_t = theta | o_{1:t-1})` across all 128 joint regime states
    and selects a recovery action from the coset E_k(o_t) maximizing the exact posterior
    logical-equivalence probability `sum_theta b_t(theta) sum_{e in E_k(o_t)} P(e | theta)`.
    """

    def reset(self, client: QuantumClient) -> None:
        if client.code.num_qubits != 7 or client.code.num_checks != 3:
            raise ValueError("ExactSteanePOMDPDecoder is specific to the 7-qubit Steane code.")
        p = client.params
        (
            self._member_probs,
            self._coset_sums,
            self._obs_probs,
            self._transition,
        ) = _precompute_hmm_tables(p.p_low, p.p_high, p.q_switch)

        n_high = _THETAS_128.sum(axis=1)
        self.belief = (p.init_high_prob**n_high) * ((1.0 - p.init_high_prob) ** (7 - n_high))
        self.seen = 0

    @property
    def marginal_high(self) -> np.ndarray:
        """Per-qubit marginal belief P(theta_{t,i} = high | o_{1:t-1}) of shape (7,)."""
        return self.belief @ _THETAS_128_FLOAT

    def advance_belief(self, client: QuantumClient) -> np.ndarray:
        """Folds all unobserved past syndromes into the 128-state joint belief."""
        past = client.syndrome_history()[:-1]
        for syn in past[self.seen :]:
            syn_idx = _syndrome_index(syn)
            post = self.belief * self._obs_probs[syn_idx]
            total = float(post.sum())
            if total > 0.0:
                post /= total
            else:
                post = self.belief
            self.belief = post @ self._transition
        self.seen = len(past)
        return self.belief

    def decode(self, syndrome: np.ndarray, client: QuantumClient) -> np.ndarray:
        self.advance_belief(client)
        syn_idx = _syndrome_index(syndrome)
        family_scores = self._coset_sums[syn_idx] @ self.belief  # shape (2,)
        best_family = int(family_scores[1] > family_scores[0])

        member_scores = self._member_probs[syn_idx, best_family] @ self.belief  # shape (8,)
        best_member = int(np.argmax(member_scores))
        return client.code.cosets(syndrome)[best_family][best_member].copy()
