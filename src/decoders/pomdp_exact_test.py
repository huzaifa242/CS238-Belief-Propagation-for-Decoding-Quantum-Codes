"""Unit tests for the exact 128-state Steane POMDP belief-space decoder."""

import itertools
import unittest

import numpy as np

from src.clients.quantum_client import QuantumClient
from src.decoders.bp import BPDecoder
from src.decoders.pomdp_exact import ExactSteanePOMDPDecoder
from src.models.params import Params
from src.models.steancode import SteaneCode
from src.simulator.quantum_memory import QuantumMemory
from src.simulator.runner import run_episode

CODE = SteaneCode()
ALL_SYNDROMES = [np.array(s, dtype=np.int8) for s in itertools.product([0, 1], repeat=3)]
PARAMS = Params(p_low=0.01, p_high=0.2, q_switch=0.01, init_high_prob=0.3, seed=0)
QUIET = np.zeros(3, dtype=np.int8)
QUBIT_7 = np.ones(3, dtype=np.int8)


class _FixedHistoryClient(QuantumClient):
    def __init__(self, params: Params, history: list[np.ndarray]) -> None:
        super().__init__(QuantumMemory(params))
        self.history = list(history)

    def syndrome_history(self) -> list[np.ndarray]:
        return [s.copy() for s in self.history]


class TestExactSteanePOMDPDecoder(unittest.TestCase):
    def test_initial_belief_is_valid_distribution_with_exact_marginals(self) -> None:
        client = QuantumClient(QuantumMemory(PARAMS))
        decoder = ExactSteanePOMDPDecoder()
        decoder.reset(client)
        self.assertAlmostEqual(float(decoder.belief.sum()), 1.0, places=12)
        np.testing.assert_allclose(decoder.marginal_high, np.full(7, PARAMS.init_high_prob))

    def test_repeated_syndrome_identifies_noisy_qubit(self) -> None:
        client = _FixedHistoryClient(PARAMS, [QUBIT_7] * 10 + [QUIET])
        decoder = ExactSteanePOMDPDecoder()
        decoder.reset(client)
        decoder.advance_belief(client)
        marginals = decoder.marginal_high
        self.assertEqual(int(np.argmax(marginals)), 6)
        self.assertGreater(marginals[6], 0.8)

    def test_coin_flip_switching_resets_belief_to_uniform(self) -> None:
        params = Params(p_low=0.01, p_high=0.2, q_switch=0.5, init_high_prob=0.3, seed=0)
        client = _FixedHistoryClient(params, [QUBIT_7] * 5 + [QUIET])
        decoder = ExactSteanePOMDPDecoder()
        decoder.reset(client)
        decoder.advance_belief(client)
        np.testing.assert_allclose(decoder.marginal_high, np.full(7, 0.5), atol=1e-12)

    def test_correction_always_matches_syndrome(self) -> None:
        result = run_episode(PARAMS, ExactSteanePOMDPDecoder())
        for log in result.logs:
            np.testing.assert_array_equal(CODE.syndrome(log.e_end), QUIET)

    def test_beats_one_shot_bp_on_persistent_noise(self) -> None:
        cfg = dict(
            p_low=0.002,
            p_high=0.25,
            q_switch=0.002,
            init_high_prob=0.2,
            horizon=200,
        )
        pomdp_life = np.mean(
            [
                run_episode(Params(**cfg, seed=k), ExactSteanePOMDPDecoder()).lifetime
                for k in range(50)
            ]
        )
        bp_life = np.mean(
            [run_episode(Params(**cfg, seed=k), BPDecoder()).lifetime for k in range(50)]
        )
        self.assertGreater(pomdp_life, bp_life)


if __name__ == "__main__":
    unittest.main()
