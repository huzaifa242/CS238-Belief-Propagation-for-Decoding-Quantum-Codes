"""Unit tests for the sequential BP decoder."""

import unittest

import numpy as np

from src.clients.quantum_client import QuantumClient
from src.decoders.bp import BPDecoder
from src.decoders.sequential_bp import SequentialBPDecoder
from src.models.params import Params
from src.models.steancode import SteaneCode
from src.simulator.quantum_memory import QuantumMemory
from src.simulator.runner import run_episode

CODE = SteaneCode()
PARAMS = Params(p_low=0.01, p_high=0.2, q_switch=0.01, init_high_prob=0.3, seed=0)
QUIET = np.zeros(3, dtype=np.int8)
QUBIT_7 = np.ones(3, dtype=np.int8)  # Syndrome of a single flip on qubit 7.


class _FixedHistoryClient(QuantumClient):
    """QuantumClient whose syndrome history is chosen by the test."""

    def __init__(self, params: Params, history: list[np.ndarray]) -> None:
        super().__init__(QuantumMemory(params))
        self.history = list(history)

    def syndrome_history(self) -> list[np.ndarray]:
        return [s.copy() for s in self.history]


def _client(params: Params = PARAMS) -> QuantumClient:
    return QuantumClient(QuantumMemory(params))


def _high_after(syndromes: list[np.ndarray], params: Params = PARAMS) -> np.ndarray:
    """Belief that each qubit is high in the cycle after the given syndromes."""
    client = _FixedHistoryClient(params, [*syndromes, QUIET])
    decoder = SequentialBPDecoder()
    decoder.reset(client)
    decoder.priors(client)
    return decoder.high


class TestSequentialBPDecoder(unittest.TestCase):
    def test_first_cycle_prior_is_the_one_shot_prior(self) -> None:
        client = _client()
        decoder = SequentialBPDecoder()
        decoder.reset(client)
        np.testing.assert_allclose(decoder.priors(client), BPDecoder().priors(client))

    def test_quiet_cycles_lower_every_belief(self) -> None:
        self.assertTrue(np.all(_high_after([QUIET] * 20) < PARAMS.init_high_prob))

    def test_repeated_syndrome_points_at_the_noisy_qubit(self) -> None:
        high = _high_after([QUBIT_7] * 10)
        self.assertEqual(int(np.argmax(high)), 6)
        self.assertGreater(high[6], PARAMS.init_high_prob)

    def test_coin_flip_switching_forgets_the_history(self) -> None:
        params = Params(p_low=0.01, p_high=0.2, q_switch=0.5, init_high_prob=0.3, seed=0)
        np.testing.assert_allclose(_high_after([QUBIT_7] * 5, params), np.full(7, 0.5))

    def test_current_syndrome_is_left_to_bp(self) -> None:
        client = _FixedHistoryClient(PARAMS, [QUIET, QUIET, QUBIT_7])
        decoder = SequentialBPDecoder()
        decoder.reset(client)
        np.testing.assert_allclose(decoder.priors(client), decoder.priors(client))
        np.testing.assert_allclose(decoder.high, _high_after([QUIET, QUIET]))

    def test_updates_incrementally_as_history_grows(self) -> None:
        history = [QUBIT_7, QUIET, QUBIT_7, QUIET, QUIET]
        client = _FixedHistoryClient(PARAMS, [])
        decoder = SequentialBPDecoder()
        decoder.reset(client)
        for t in range(1, len(history) + 1):
            client.history = history[:t]
            decoder.priors(client)
            np.testing.assert_allclose(decoder.high, _high_after(history[: t - 1]))

    def test_priors_stay_between_the_two_noise_levels(self) -> None:
        rng = np.random.default_rng(0)
        client = _FixedHistoryClient(PARAMS, [])
        decoder = SequentialBPDecoder()
        decoder.reset(client)
        for _ in range(100):
            client.history.append(rng.integers(0, 2, size=3).astype(np.int8))
            priors = decoder.priors(client)
            self.assertTrue(np.all((priors >= PARAMS.p_low) & (priors <= PARAMS.p_high)))

    def test_correction_always_matches_the_syndrome(self) -> None:
        for log in run_episode(PARAMS, SequentialBPDecoder()).logs:
            np.testing.assert_array_equal(CODE.syndrome(log.e_end), QUIET)

    def test_beats_one_shot_bp_on_persistent_noise(self) -> None:
        def mean_lifetime(decoder_cls: type) -> float:
            lifetimes = [
                run_episode(
                    Params(
                        p_low=0.002,
                        p_high=0.25,
                        q_switch=0.002,
                        init_high_prob=0.2,
                        horizon=200,
                        seed=k,
                    ),
                    decoder_cls(),
                ).lifetime
                for k in range(100)
            ]
            return float(np.mean(lifetimes))

        self.assertGreater(mean_lifetime(SequentialBPDecoder), mean_lifetime(BPDecoder))

    def test_cached_decode_matches_uncached_priors(self) -> None:
        history = [QUBIT_7, QUIET, QUBIT_7, np.array([1, 1, 0], dtype=np.int8), QUIET]
        client = _FixedHistoryClient(PARAMS, [])
        decoder = SequentialBPDecoder()
        decoder.reset(client)
        for t in range(1, len(history) + 1):
            client.history = history[:t]
            decoder.decode(history[t - 1], client)
            np.testing.assert_allclose(decoder.high, _high_after(history[: t - 1]), atol=1e-12)

    def test_extreme_noise_levels_produce_no_nans(self) -> None:
        extreme = Params(p_low=0.0, p_high=0.49, q_switch=0.01, init_high_prob=0.2, horizon=40)
        decoder = SequentialBPDecoder()
        result = run_episode(extreme, decoder)
        self.assertEqual(len(result.logs), 40)
        self.assertTrue(np.all(np.isfinite(decoder.high)))


if __name__ == "__main__":
    unittest.main()
