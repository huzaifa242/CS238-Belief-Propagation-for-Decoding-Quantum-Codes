"""Decoder Interface"""

from abc import ABC, abstractmethod

import numpy as np

from src.clients.quantum_client import QuantumClient


class BaseDecoder(ABC):
    """Plug-in interface for all decoding solutions (BP, Sequential BP, ML, Lookup)."""

    def reset(self, client: QuantumClient) -> None:  # noqa: B027
        """Optional hook called once at the start of an episode (t = 1)."""

    @abstractmethod
    def decode(self, syndrome: np.ndarray, client: QuantumClient) -> np.ndarray:
        """Given 3-bit `syndrome` `o_t`, returns 7-bit recovery `a_t` in `{0, 1}^7`."""
