"""Unit tests for belief propagation and the one-shot BP decoder."""

import itertools
import unittest

import numpy as np

from src.clients.quantum_client import QuantumClient
from src.decoders.bp import BPDecoder, bp_marginals
from src.models.params import Params
from src.models.steancode import SteaneCode
from src.simulator.quantum_memory import QuantumMemory

CODE = SteaneCode()
ALL_SYNDROMES = [np.array(s, dtype=np.int8) for s in itertools.product([0, 1], repeat=3)]


def _client(params: Params | None = None) -> QuantumClient:
    return QuantumClient(QuantumMemory(params or Params(seed=0)))


def _flips(*qubits: int) -> np.ndarray:
    """Error vector with the given qubits (numbered from 1) flipped."""
    error = np.zeros(7, dtype=np.int8)
    for q in qubits:
        error[q - 1] = 1
    return error


def _exact_marginals(h: np.ndarray, syndrome: np.ndarray, priors: np.ndarray) -> np.ndarray:
    """Exact flip probabilities by enumerating every error that matches the syndrome."""
    weighted = np.zeros(h.shape[1])
    total = 0.0
    for bits in itertools.product([0, 1], repeat=h.shape[1]):
        error = np.array(bits)
        if np.array_equal(h @ error % 2, syndrome):
            weight = np.prod(np.where(error == 1, priors, 1.0 - priors))
            total += weight
            weighted += weight * error
    return weighted / total


class _PerQubitPriorDecoder(BPDecoder):
    """Test-only BP decoder whose per-qubit priors are chosen by the test."""

    def __init__(self, priors: list[float]) -> None:
        super().__init__()
        self._priors = np.asarray(priors, dtype=float)

    def priors(self, client: QuantumClient) -> np.ndarray:
        return self._priors.copy()


class TestBPMarginals(unittest.TestCase):
    def test_exact_on_a_loop_free_graph(self) -> None:
        chain = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
        rng = np.random.default_rng(0)
        for _ in range(30):
            priors = rng.uniform(0.02, 0.45, size=4)
            error = (rng.random(4) < priors).astype(int)
            syndrome = chain @ error % 2
            np.testing.assert_allclose(
                bp_marginals(syndrome, priors, check_matrix=chain),
                _exact_marginals(chain, syndrome, priors),
                atol=1e-9,
            )

    def test_loops_make_it_approximate_on_the_steane_graph(self) -> None:
        # A known limitation, not a bug: the Steane checks overlap, so messages double count.
        priors = np.full(7, 0.067)
        gap = max(
            np.abs(
                bp_marginals(s, priors) - _exact_marginals(np.array(CODE.H, dtype=int), s, priors)
            ).max()
            for s in ALL_SYNDROMES
        )
        self.assertGreater(gap, 0.1)

    def test_extreme_priors_produce_finite_marginals(self) -> None:
        priors = np.array([1e-12, 0.499, 1e-12, 0.499, 1e-12, 0.0, 0.2])
        for syn in ALL_SYNDROMES:
            marginals = bp_marginals(syn, priors)
            self.assertTrue(np.all(np.isfinite(marginals)))
            self.assertTrue(np.all((marginals >= 0.0) & (marginals <= 1.0)))


class TestBPDecoder(unittest.TestCase):
    def test_correction_always_matches_the_syndrome(self) -> None:
        client = _client()
        for prior, stop_early in itertools.product((0.01, 0.1, 0.3, 0.45), (False, True)):
            decoder = BPDecoder(prior=prior, stop_early=stop_early)
            for syndrome in ALL_SYNDROMES:
                action = decoder.decode(syndrome, client)
                np.testing.assert_array_equal(CODE.syndrome(action), syndrome)

    def test_uniform_prior_equals_the_lookup_decoder(self) -> None:
        client = _client()
        for prior in np.arange(0.01, 0.5, 0.03):
            decoder = BPDecoder(prior=float(prior))
            for syndrome in ALL_SYNDROMES:
                np.testing.assert_array_equal(
                    decoder.decode(syndrome, client), CODE.min_weight_recovery(syndrome)
                )

    def test_stopping_early_can_accept_a_wrong_family(self) -> None:
        syndrome = CODE.syndrome(_flips(7))
        client = _client()
        run_all = BPDecoder(prior=0.067).decode(syndrome, client)
        early = BPDecoder(prior=0.067, stop_early=True).decode(syndrome, client)
        np.testing.assert_array_equal(run_all, _flips(7))
        np.testing.assert_array_equal(early, _flips(3, 5, 6, 7))

    def test_default_prior_is_the_average_noise_under_the_starting_mix(self) -> None:
        params = Params(p_low=0.01, p_high=0.2, init_high_prob=0.3, seed=0)
        np.testing.assert_allclose(
            BPDecoder().priors(_client(params)), np.full(7, 0.3 * 0.2 + 0.7 * 0.01)
        )
        np.testing.assert_allclose(BPDecoder(prior=0.05).priors(_client()), np.full(7, 0.05))

    def test_per_qubit_priors_change_the_answer(self) -> None:
        syndrome = CODE.syndrome(_flips(7))
        client = _client()
        quiet = _PerQubitPriorDecoder([0.01] * 7).decode(syndrome, client)
        noisy_pair = _PerQubitPriorDecoder([0.01, 0.01, 0.2, 0.2, 0.01, 0.01, 0.01])
        np.testing.assert_array_equal(quiet, _flips(7))
        np.testing.assert_array_equal(noisy_pair.decode(syndrome, client), _flips(3, 4))

    def test_osd0_fallback_always_matches_syndrome_and_tracks_fallback_count(self) -> None:
        client = _client()
        for prior in (0.01, 0.1, 0.3, 0.45):
            decoder = BPDecoder(prior=prior, fallback="osd0")
            decoder.reset(client)
            for syndrome in ALL_SYNDROMES:
                action = decoder.decode(syndrome, client)
                np.testing.assert_array_equal(CODE.syndrome(action), syndrome)
        self.assertGreater(decoder.fallback_count, 0)

    def test_raw_bp_without_fallback_can_leave_syndrome_mismatch(self) -> None:
        client = _client()
        decoder = BPDecoder(prior=0.067, fallback="none")
        mismatches = sum(
            not np.array_equal(CODE.syndrome(decoder.decode(s, client)), s) for s in ALL_SYNDROMES
        )
        self.assertGreater(mismatches, 0)

    def test_invalid_fallback_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            BPDecoder(fallback="invalid")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
