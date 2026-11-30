"""Sum-product belief propagation (BP) decoder on the Steane code's Tanner graph."""

import numpy as np

from src.clients.base_decoder import BaseDecoder
from src.clients.quantum_client import QuantumClient
from src.models.steancode import SteaneCode

_TANH_LIMIT = 1.0 - 1e-12
_PROB_EPS = 1e-12
_LLR_LIMIT = 50.0


def bp_llr_messages(
    syndrome: np.ndarray,
    priors: np.ndarray,
    *,
    check_matrix: np.ndarray = SteaneCode.H,
    iterations: int = 10,
    stop_early: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Runs sum-product LLR belief propagation and returns `(posterior_llr, extrinsic_llr)`.

    Messages are log-likelihood ratios LLR = log((1 - p) / p), where p is a flip probability.
    `extrinsic_llr` is the sum of check-to-qubit messages arriving at each qubit (excluding
    the qubit's own prior LLR), so `posterior_llr = prior_llr + extrinsic_llr`.
    """
    h = np.asarray(check_matrix, dtype=bool)
    h_int = h.astype(np.int8)
    syn = np.asarray(syndrome, dtype=np.int8)
    check_sign = 1.0 - 2.0 * syn

    clipped_priors = np.clip(np.asarray(priors, dtype=float), _PROB_EPS, 1.0 - _PROB_EPS)
    prior_llr = np.log((1.0 - clipped_priors) / clipped_priors)

    m, n = h.shape
    check_to_qubit = np.zeros((m, n), dtype=float)
    extrinsic_llr = np.zeros(n, dtype=float)
    posterior_llr = prior_llr.copy()
    ones_col = np.ones((m, 1), dtype=float)

    for _ in range(iterations):
        tanh_half = np.where(h, np.tanh((posterior_llr - check_to_qubit) / 2.0), 1.0)

        # Leave-one-out row products via prefix * suffix (exact even when an entry is 0).
        prefix = np.concatenate((ones_col, np.cumprod(tanh_half[:, :-1], axis=1)), axis=1)
        suffix = np.concatenate((np.cumprod(tanh_half[:, :0:-1], axis=1)[:, ::-1], ones_col), axis=1)

        product = np.clip(prefix * suffix, -_TANH_LIMIT, _TANH_LIMIT)
        check_to_qubit = np.where(h, check_sign[:, None] * 2.0 * np.arctanh(product), 0.0)
        extrinsic_llr = check_to_qubit.sum(axis=0)
        posterior_llr = prior_llr + extrinsic_llr

        if stop_early:
            guess = (posterior_llr < 0.0).astype(np.int8)
            if np.array_equal((h_int @ guess) % 2, syn):
                break

    return posterior_llr, extrinsic_llr


def bp_marginals(
    syndrome: np.ndarray,
    priors: np.ndarray,
    *,
    check_matrix: np.ndarray = SteaneCode.H,
    iterations: int = 10,
    stop_early: bool = False,
) -> np.ndarray:
    """Posterior probability that each qubit flipped, given the syndrome and prior flip odds."""
    posterior_llr, _ = bp_llr_messages(
        syndrome,
        priors,
        check_matrix=check_matrix,
        iterations=iterations,
        stop_early=stop_early,
    )
    return 1.0 / (1.0 + np.exp(np.clip(posterior_llr, -_LLR_LIMIT, _LLR_LIMIT)))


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
            return np.full(client.code.num_qubits, self.prior)
        p = client.params
        mix = p.init_high_prob * p.p_high + (1.0 - p.init_high_prob) * p.p_low
        return np.full(client.code.num_qubits, mix)

    def _run_bp(
        self, syndrome: np.ndarray, client: QuantumClient
    ) -> tuple[np.ndarray, np.ndarray]:
        """Runs BP using `self.priors(client)` and returns `(posteriors, extrinsic_llr)`."""
        posterior_llr, extrinsic_llr = bp_llr_messages(
            syndrome,
            self.priors(client),
            check_matrix=client.code.H,
            iterations=self.iterations,
            stop_early=self.stop_early,
        )
        posteriors = 1.0 / (1.0 + np.exp(np.clip(posterior_llr, -_LLR_LIMIT, _LLR_LIMIT)))
        return posteriors, extrinsic_llr

    def _select_action(
        self, syndrome: np.ndarray, posteriors: np.ndarray, client: QuantumClient
    ) -> np.ndarray:
        guess = (posteriors > 0.5).astype(np.int8)
        if np.array_equal(client.code.syndrome(guess), syndrome):
            return guess
        return client.code.min_weight_recovery(syndrome)

    def decode(self, syndrome: np.ndarray, client: QuantumClient) -> np.ndarray:
        posteriors, _ = self._run_bp(syndrome, client)
        return self._select_action(syndrome, posteriors, client)
