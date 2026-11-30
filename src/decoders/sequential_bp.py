"""Sequential BP: one-shot BP whose per-qubit priors track each qubit's noise regime."""

import numpy as np

from src.clients.quantum_client import QuantumClient
from src.decoders.bp import BPDecoder, bp_llr_messages
from src.models.params import Params

_LLR_LIMIT = 50.0


class SequentialBPDecoder(BPDecoder):
    """BP with prior p_i = b_i * p_high + (1 - b_i) * p_low, where b_i = P(qubit i is high).

    Each past syndrome gives b_i a Bayes update from BP's extrinsic evidence that qubit i
    flipped (`exp(-extrinsic_llr)`), and then qubit i may switch regime with probability
    `q_switch`. The current syndrome is left out of b_i, since BP already uses it.
    """

    def reset(self, client: QuantumClient) -> None:
        super().reset(client)
        self.high = np.full(client.code.num_qubits, client.params.init_high_prob, dtype=float)
        self.seen = 0  # Number of past syndromes already folded into `high`.
        self._cached_index: int = -1
        self._cached_syndrome: np.ndarray | None = None
        self._cached_extrinsic: np.ndarray | None = None

    def _fold_evidence(self, extrinsic_llr: np.ndarray, params: Params) -> None:
        """Applies one Bayesian measurement update + Markov regime transition step."""
        flip_ratio = np.exp(np.clip(-extrinsic_llr, -_LLR_LIMIT, _LLR_LIMIT))
        like_high = self.high * ((1.0 - params.p_high) + params.p_high * flip_ratio)
        like_low = (1.0 - self.high) * ((1.0 - params.p_low) + params.p_low * flip_ratio)
        denom = like_high + like_low
        high = np.where(denom > 0.0, like_high / denom, self.high)
        self.high = high * (1.0 - params.q_switch) + (1.0 - high) * params.q_switch

    def priors(self, client: QuantumClient) -> np.ndarray:
        p = client.params
        past = client.syndrome_history()[:-1]
        for idx, syndrome in enumerate(past[self.seen :], start=self.seen):
            if (
                idx == self._cached_index
                and self._cached_syndrome is not None
                and self._cached_extrinsic is not None
                and np.array_equal(self._cached_syndrome, syndrome)
            ):
                extrinsic_llr = self._cached_extrinsic
            else:
                prior = self.high * p.p_high + (1.0 - self.high) * p.p_low
                _, extrinsic_llr = bp_llr_messages(
                    syndrome,
                    prior,
                    check_matrix=client.code.H,
                    iterations=self.iterations,
                    stop_early=self.stop_early,
                )
            self._fold_evidence(extrinsic_llr, p)
        self.seen = len(past)
        return self.high * p.p_high + (1.0 - self.high) * p.p_low

    def decode(self, syndrome: np.ndarray, client: QuantumClient) -> np.ndarray:
        posteriors, extrinsic_llr = self._run_bp(syndrome, client)
        history_len = len(client.syndrome_history())
        if history_len > 0:
            self._cached_index = history_len - 1
            self._cached_syndrome = syndrome.copy()
            self._cached_extrinsic = extrinsic_llr.copy()
        return self._select_action(syndrome, posteriors, client)
