"""Unit tests for OSD-0 belief-guided post-processing."""

import itertools
import unittest

import numpy as np

from src.decoders.osd import osd0_recovery
from src.models.steancode import SteaneCode

CODE = SteaneCode()
ALL_SYNDROMES = [np.array(s, dtype=np.int8) for s in itertools.product([0, 1], repeat=3)]


class TestOSD0Recovery(unittest.TestCase):
    def test_zero_syndrome_returns_no_op(self) -> None:
        posteriors = np.array([0.4, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1])
        action = osd0_recovery(np.zeros(3, dtype=np.int8), posteriors)
        np.testing.assert_array_equal(action, np.zeros(7, dtype=np.int8))

    def test_always_matches_syndrome_for_random_posteriors(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(50):
            posteriors = rng.uniform(0.0, 1.0, size=7)
            for syn in ALL_SYNDROMES:
                action = osd0_recovery(syn, posteriors, CODE.H)
                np.testing.assert_array_equal(CODE.syndrome(action), syn)

    def test_respects_posterior_ranking_over_min_weight(self) -> None:
        # Syndrome (1, 1, 0) matches single flip Q3 (index 2) OR pair Q1 & Q2 (indices 0, 1).
        # When Q1 and Q2 have highest posteriors (even both < 0.5), OSD-0 must pick {Q1, Q2}!
        syn = np.array([1, 1, 0], dtype=np.int8)
        posteriors = np.array([0.45, 0.44, 0.05, 0.02, 0.02, 0.01, 0.01])
        action = osd0_recovery(syn, posteriors, CODE.H)
        np.testing.assert_array_equal(action, np.array([1, 1, 0, 0, 0, 0, 0], dtype=np.int8))

    def test_falls_back_to_single_qubit_when_single_qubit_ranks_highest(self) -> None:
        syn = np.array([1, 1, 0], dtype=np.int8)
        posteriors = np.array([0.05, 0.04, 0.48, 0.02, 0.02, 0.01, 0.01])
        action = osd0_recovery(syn, posteriors, CODE.H)
        np.testing.assert_array_equal(action, np.array([0, 0, 1, 0, 0, 0, 0], dtype=np.int8))


if __name__ == "__main__":
    unittest.main()
