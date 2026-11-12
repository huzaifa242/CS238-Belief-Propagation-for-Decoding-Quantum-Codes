"""Interface to Query Quantum System"""

from collections.abc import Sequence

import numpy as np

from src.models.params import Params
from src.models.steancode import SteaneCode
from src.simulator.quantum_memory import QuantumMemory


class QuantumClient:
    """Hardware-realistic handle passed to decoders.

    Exposes code structure, model hyperparameters, syndrome measurements, and
    physical Pauli-X recovery while hiding `e_t`, `theta_t`, and `ell_t`.
    """

    __slots__ = ("__mem",)

    def __init__(self, memory: "QuantumMemory") -> None:
        self.__mem = memory

    @property
    def code(self) -> SteaneCode:
        return self.__mem.code

    @property
    def params(self) -> Params:
        return self.__mem.params

    @property
    def cycle(self) -> int:
        return self.__mem.current_cycle

    @property
    def is_active(self) -> bool:
        return self.__mem.is_active

    def measure(self) -> tuple[int, np.ndarray]:
        """Atomically returns `(current_cycle, live_3bit_syndrome)`."""
        return self.__mem._read_syndrome()

    def wait_next_cycle(
        self, after_cycle: int = 0, timeout_s: float | None = None
    ) -> tuple[int, np.ndarray] | None:
        """Blocks until hardware reaches `cycle > after_cycle` (or returns None if done)."""
        return self.__mem._wait_next_cycle(after_cycle, timeout_s)

    def syndrome_history(self) -> list[np.ndarray]:
        """Returns copies of hardware syndromes `[o_1, ..., o_t]` recorded so far."""
        return self.__mem._copy_syndrome_history()

    def correct(self, action: Sequence[int] | np.ndarray) -> int:
        """Atomically XORs 7-bit recovery `action` onto live qubits; returns cycle landed."""
        return self.__mem._apply_correction(action)


class OracleClient(QuantumClient):
    """Extended client exclusively for the Idealized Oracle ML Baseline."""

    __slots__ = ("__oracle_mem",)

    def __init__(self, memory: "QuantumMemory") -> None:
        super().__init__(memory)
        self.__oracle_mem = memory

    def true_flip_probs(self) -> np.ndarray:
        """Returns exact per-qubit flip probabilities `p(theta_t)` for current cycle."""
        return self.__oracle_mem._copy_true_flip_probs()
