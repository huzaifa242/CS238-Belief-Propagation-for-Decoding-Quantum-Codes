"""Unit tests for the `Quantum Memory` simulator."""

import unittest

import numpy as np

from src.clients.quantum_client import OracleClient, QuantumClient
from src.models.params import Params
from src.models.steancode import SteaneCode
from src.simulator.quantum_memory import QuantumMemory


class TestQuantumSimulator(unittest.TestCase):
    def test_steane_cosets_have_8_even_and_8_odd_vectors(self) -> None:
        code = SteaneCode()
        for s_int in range(8):
            syn = np.array([(s_int >> b) & 1 for b in range(3)], dtype=np.int8)
            e0, e1 = code.cosets(syn)
            self.assertEqual(e0.shape, (8, 7))
            self.assertEqual(e1.shape, (8, 7))
            for v in e0:
                np.testing.assert_array_equal(code.syndrome(v), syn)
                self.assertEqual(code.logical_parity(v), 0)
            for v in e1:
                np.testing.assert_array_equal(code.syndrome(v), syn)
                self.assertEqual(code.logical_parity(v), 1)

    def test_client_hides_internal_state_and_returns_copies(self) -> None:
        mem = QuantumMemory(Params(seed=5))
        client = QuantumClient(mem)

        self.assertFalse(hasattr(client, "__dict__"))
        for hidden in ("_e", "_theta", "_failed", "true_flip_probs"):
            self.assertFalse(hasattr(client, hidden))

        _, syn = client.measure()
        syn[:] = 1 - syn
        _, syn2 = client.measure()
        self.assertFalse(np.array_equal(syn, syn2))

        oracle = OracleClient(mem)
        self.assertEqual(oracle.true_flip_probs().shape, (7,))

    def test_pomdp_transitions_stabilizer_vs_logical_flip(self) -> None:
        params = Params(
            p_low=0.0,
            p_high=0.2,
            q_switch=0.0,
            init_high_prob=0.0,
            r_survive=2.0,
            c_logical=50.0,
            horizon=3,
            seed=1,
        )
        mem = QuantumMemory(params)
        client = QuantumClient(mem)

        # Cycle 1: 4-bit stabilizer -> harmless, +2.0 reward
        client.correct([1, 0, 1, 0, 1, 0, 1])
        mem.tick()
        self.assertFalse(mem.result().logs[-1].logical_failed)
        self.assertAlmostEqual(mem.result().logs[-1].reward, 2.0)

        # Cycle 2: 3-bit logical operator -> fatal flip, -50.0 reward, residual reset
        client.correct([1, 1, 1, 0, 0, 0, 0])
        mem.tick()
        self.assertTrue(mem.result().logs[-1].logical_failed)
        self.assertAlmostEqual(mem.result().logs[-1].reward, -50.0)

        # Cycle 3: post-failure step gets 0.0 reward and has even parity after reset
        mem.tick()
        lg3 = mem.result().logs[-1]
        self.assertTrue(lg3.logical_failed)
        self.assertAlmostEqual(lg3.reward, 0.0)
        self.assertEqual(int(lg3.e_start.sum()) % 2, 0)


if __name__ == "__main__":
    unittest.main()
