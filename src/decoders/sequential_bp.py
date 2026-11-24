"""Sequential BP: one-shot BP whose per-qubit priors track each qubit's noise regime."""

import numpy as np

from src.clients.quantum_client import QuantumClient
from src.decoders.bp import BPDecoder, bp_marginals


class SequentialBPDecoder(BPDecoder):
    """BP with prior p_i = b_i * p_high + (1 - b_i) * p_low, where b_i = P(qubit i is high).

    Each past syndrome gives b_i a Bayes update from BP's evidence that qubit i flipped (its
    posterior odds over its prior odds), and then qubit i may switch regime with probability
    q_switch. The current syndrome is left out of b_i, since BP already uses it.
    """

    def reset(self, client: QuantumClient) -> None:
        self.high = np.full(7, client.params.init_high_prob)
        self.seen = 0  # Number of past syndromes already folded into `high`.

    def priors(self, client: QuantumClient) -> np.ndarray:
        p = client.params
        past = client.syndrome_history()[:-1]
        for syndrome in past[self.seen :]:
            prior = self.high * p.p_high + (1.0 - self.high) * p.p_low
            posteriors = bp_marginals(
                syndrome,
                prior,
                check_matrix=client.code.H,
                iterations=self.iterations,
                stop_early=self.stop_early,
            )
            flip_ratio = (posteriors / (1.0 - posteriors)) / (prior / (1.0 - prior))
            like_high = self.high * ((1.0 - p.p_high) + p.p_high * flip_ratio)
            like_low = (1.0 - self.high) * ((1.0 - p.p_low) + p.p_low * flip_ratio)
            high = like_high / (like_high + like_low)
            self.high = high * (1.0 - p.q_switch) + (1.0 - high) * p.q_switch
        self.seen = len(past)
        return self.high * p.p_high + (1.0 - self.high) * p.p_low
