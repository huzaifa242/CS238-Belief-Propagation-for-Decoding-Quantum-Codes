"""Sum-product belief propagation (BP) decoder on the Steane code's Tanner graph."""

import numpy as np

from src.clients.base_decoder import BaseDecoder
from src.clients.quantum_client import QuantumClient
from src.models.steancode import SteaneCode

_TANH_LIMIT = 1.0 - 1e-12


def bp_marginals(
    syndrome: np.ndarray,
    priors: np.ndarray,
    *,
    check_matrix: np.ndarray = SteaneCode.H,
    iterations: int = 10,
    stop_early: bool = False,
) -> np.ndarray:
    """Posterior probability that each qubit flipped, given the syndrome and prior flip odds.

    Messages are log-likelihood ratios LLR = log((1 - p) / p), where p is a flip probability.
    Each check tells its qubits what parity it needs from them, and each qubit adds up its
    prior with what its other checks said. The result is exact on a loop-free graph and
    approximate otherwise. With `stop_early`, iteration stops as soon as the thresholded guess
    matches the syndrome.
    """
    h = np.asarray(check_matrix, dtype=bool)
    syndrome = np.asarray(syndrome)
    check_sign = 1.0 - 2.0 * syndrome
    prior_llr = np.log((1.0 - priors) / priors)

    check_to_qubit = np.zeros(h.shape)
    posterior_llr = prior_llr.copy()
    for _ in range(iterations):
        qubit_to_check = np.where(h, posterior_llr - check_to_qubit, 0.0)
        tanh_half = np.tanh(qubit_to_check / 2.0)
        for c, q in zip(*np.nonzero(h), strict=True):
            others = h[c].copy()
            others[q] = False
            product = np.clip(np.prod(tanh_half[c, others]), -_TANH_LIMIT, _TANH_LIMIT)
            check_to_qubit[c, q] = check_sign[c] * 2.0 * np.arctanh(product)
        posterior_llr = prior_llr + check_to_qubit.sum(axis=0)
        guess = (posterior_llr < 0).astype(int)
        if stop_early and np.array_equal(h.astype(int) @ guess % 2, syndrome):
            break
    return 1.0 / (1.0 + np.exp(posterior_llr))


class BPDecoder(BaseDecoder):
    """One-shot BP with a single fixed prior for every qubit.

    The thresholded guess is used when it matches the syndrome; otherwise the decoder falls back
    to the lightest matching error, so every correction matches its syndrome. If `prior` is not
    given, it is the average flip probability under the starting regime mix. Subclasses can
    override `priors` to supply a different prior per qubit and cycle.
    """

    def __init__(
        self, prior: float | None = None, iterations: int = 10, stop_early: bool = False
    ) -> None:
        self.prior = prior
        self.iterations = iterations
        self.stop_early = stop_early

    def priors(self, client: QuantumClient) -> np.ndarray:
        """Prior flip probability of each of the 7 qubits for this cycle."""
        if self.prior is not None:
            return np.full(7, self.prior)
        p = client.params
        mix = p.init_high_prob * p.p_high + (1.0 - p.init_high_prob) * p.p_low
        return np.full(7, mix)

    def decode(self, syndrome: np.ndarray, client: QuantumClient) -> np.ndarray:
        posteriors = bp_marginals(
            syndrome,
            self.priors(client),
            check_matrix=client.code.H,
            iterations=self.iterations,
            stop_early=self.stop_early,
        )
        guess = (posteriors > 0.5).astype(np.int8)
        if np.array_equal(client.code.syndrome(guess), syndrome):
            return guess
        return client.code.min_weight_recovery(syndrome)
