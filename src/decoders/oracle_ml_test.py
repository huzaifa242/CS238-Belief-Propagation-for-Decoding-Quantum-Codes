"""Unit tests for the oracle maximum likelihood decoder."""

import itertools
import unittest

import numpy as np

from src.clients.base_decoder import BaseDecoder
from src.clients.quantum_client import OracleClient, QuantumClient
from src.decoders.oracle_ml import OracleMLDecoder
from src.models.params import Params
from src.models.steancode import SteaneCode
from src.simulator.quantum_memory import QuantumMemory
from src.simulator.runner import run_episode

ALL_SYNDROMES = [np.array(s, dtype=np.int8) for s in itertools.product([0, 1], repeat=3)]


class _LookupDecoder(BaseDecoder):
    """Test-only reference: always the lightest error matching the syndrome, ignoring regimes."""

    def decode(self, syndrome: np.ndarray, client: QuantumClient) -> np.ndarray:
        return client.code.min_weight_recovery(syndrome)


class _FixedProbsClient(OracleClient):
    """OracleClient whose per-qubit flip probabilities are chosen by the test."""

    def __init__(self, memory: QuantumMemory, probs: list[float]) -> None:
        super().__init__(memory)
        self._probs = np.asarray(probs, dtype=float)

    def true_flip_probs(self) -> np.ndarray:
        return self._probs.copy()


def _client(probs: list[float]) -> _FixedProbsClient:
    return _FixedProbsClient(QuantumMemory(Params(seed=0)), probs)


class TestOracleMLDecoder(unittest.TestCase):
    def test_requires_an_oracle_client(self) -> None:
        plain_client = QuantumClient(QuantumMemory(Params(seed=0)))
        with self.assertRaises(TypeError):
            OracleMLDecoder().decode(np.zeros(3, dtype=np.int8), plain_client)

    def test_recovery_always_matches_the_syndrome(self) -> None:
        code = SteaneCode()
        rng = np.random.default_rng(0)
        for _ in range(50):
            client = _client(list(rng.uniform(0.001, 0.4, size=7)))
            for syn in ALL_SYNDROMES:
                action = OracleMLDecoder().decode(syn, client)
                np.testing.assert_array_equal(code.syndrome(action), syn)

    def test_uniform_noise_gives_the_min_weight_recovery(self) -> None:
        code = SteaneCode()
        for p in (0.01, 0.1, 0.4):
            client = _client([p] * 7)
            for syn in ALL_SYNDROMES:
                action = OracleMLDecoder().decode(syn, client)
                np.testing.assert_array_equal(action, code.min_weight_recovery(syn))

    def test_noisy_qubits_flip_the_best_guess(self) -> None:
        # Syndrome of a single flip on qubit 7 (index 6) is also produced by flips on 3 and 4.
        code = SteaneCode()
        one_flip = np.zeros(7, dtype=np.int8)
        one_flip[6] = 1
        syn = code.syndrome(one_flip)

        quiet = _client([0.01] * 7)
        np.testing.assert_array_equal(OracleMLDecoder().decode(syn, quiet), one_flip)

        # Qubits 3 and 4 (indices 2 and 3) are in the high regime.
        noisy_pair = _client([0.01, 0.01, 0.2, 0.2, 0.01, 0.01, 0.01])
        action = OracleMLDecoder().decode(syn, noisy_pair)
        self.assertEqual(int(action.sum()), 2)
        self.assertEqual(code.logical_parity(action), 0)
        np.testing.assert_array_equal(code.syndrome(action), syn)

    def test_beats_min_weight_on_identical_noise(self) -> None:
        def mean_lifetime(decoder_cls: type, use_oracle: bool) -> float:
            lifetimes = [
                run_episode(
                    Params(
                        p_low=0.01,
                        p_high=0.2,
                        q_switch=0.05,
                        init_high_prob=0.3,
                        horizon=100,
                        seed=k,
                    ),
                    decoder_cls(),
                    use_oracle=use_oracle,
                ).lifetime
                for k in range(100)
            ]
            return float(np.mean(lifetimes))

        self.assertGreater(
            mean_lifetime(OracleMLDecoder, True), mean_lifetime(_LookupDecoder, False)
        )


if __name__ == "__main__":
    unittest.main()
