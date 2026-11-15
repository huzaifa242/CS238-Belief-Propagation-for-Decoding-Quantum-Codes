"""Idealized maximum likelihood decoder with oracle access to the true noise regimes."""

import numpy as np

from src.clients.base_decoder import BaseDecoder
from src.clients.quantum_client import OracleClient, QuantumClient


def _error_probabilities(errors: np.ndarray, flip_probs: np.ndarray) -> np.ndarray:
    """Probability of each row of `errors` when qubit i flips independently w.p. flip_probs[i]."""
    flipped = errors.astype(bool)
    return np.prod(np.where(flipped, flip_probs, 1.0 - flip_probs), axis=1)


class OracleMLDecoder(BaseDecoder):
    """Corrects with the most likely error in the likelier logical family.

    The 16 errors matching a syndrome split into two families of 8 (even and odd weight).
    Picking the wrong family leaves a logical operator, so the decoder compares the total
    probability of each family under the true flip probabilities. Requires the `OracleClient`
    (`run_episode(..., use_oracle=True)`).

    Only this cycle's new flips enter the sums. That is exact when every earlier correction
    matched its syndrome, since the leftover is then a stabilizer, which changes neither the
    syndrome nor the logical parity.
    """

    def decode(self, syndrome: np.ndarray, client: QuantumClient) -> np.ndarray:
        if not isinstance(client, OracleClient):
            raise TypeError(
                "OracleMLDecoder needs an OracleClient; use run_episode(..., use_oracle=True)."
            )
        families = client.code.cosets(syndrome)
        flip_probs = client.true_flip_probs()
        probs = [_error_probabilities(family, flip_probs) for family in families]
        best = int(probs[1].sum() > probs[0].sum())
        return families[best][int(np.argmax(probs[best]))].copy()
