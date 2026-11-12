"""Unified isolated quantum memory state machine with real-time clock."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import threading
import time

import numpy as np

from src.clients.base_decoder import BaseDecoder
from src.clients.quantum_client import OracleClient, QuantumClient
from src.models.episode_result import CycleLog, EpisodeResult
from src.models.params import Params
from src.models.steancode import SteaneCode


class QuantumMemory:
    """Isolated 7-qubit Steane hardware state machine.

    Physics lives in ONE place (`tick()`):
      - Call `tick()` directly for fast deterministic batch simulations, OR
      - Use `with memory.realtime(tick_ms=15.0):` to run `tick()` autonomously
        on a background wall-clock timer thread while decoders act concurrently.
    """

    def __init__(
        self, params: Params | None = None, code: SteaneCode | None = None
    ) -> None:
        self.params: Params = params or Params()
        self.code: SteaneCode = code if code is not None else SteaneCode()

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._rng = np.random.default_rng(self.params.seed)

        self._active: bool = False
        self._failed: bool = False
        self._cycle: int = 0
        self._completed: int = 0
        self._start_perf: float = 0.0

        n = self.code.num_qubits
        self._theta = np.zeros(n, dtype=np.int8)
        self._delta_e = np.zeros(n, dtype=np.int8)
        self._e = np.zeros(n, dtype=np.int8)
        self._e_start = np.zeros(n, dtype=np.int8)
        self._syndrome = np.zeros(self.code.num_checks, dtype=np.int8)
        self._net_action = np.zeros(n, dtype=np.int8)
        self._acted: bool = False

        self._syndrome_hist: list[np.ndarray] = []
        self._logs: list[CycleLog] = []
        self.reset(seed=self.params.seed)

    # -------------------------------------------------------------------------
    # State Machine Primitives
    # -------------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> None:
        """Resets qubits to clean state `e = 0, ell = 0` and starts cycle `t = 1`."""
        with self._lock:
            if seed is not None:
                self._rng = np.random.default_rng(seed)
            n = self.code.num_qubits
            self._active = True
            self._failed = False
            self._completed = 0
            self._e = np.zeros(n, dtype=np.int8)
            self._syndrome_hist = []
            self._logs = []

            self._theta = (
                self._rng.random(n) < self.params.init_high_prob
            ).astype(np.int8)
            self._start_perf = time.perf_counter()
            self._cycle = 1
            self._open_cycle_locked()
            self._cond.notify_all()

    def _flip_probs_locked(self) -> np.ndarray:
        return np.where(self._theta == 1, self.params.p_high, self.params.p_low)

    def _open_cycle_locked(self) -> None:
        n = self.code.num_qubits
        self._delta_e = (
            self._rng.random(n) < self._flip_probs_locked()
        ).astype(np.int8)
        self._e = (self._e ^ self._delta_e).astype(np.int8)
        self._e_start = self._e.copy()
        self._syndrome = self.code.syndrome(self._e)
        self._net_action = np.zeros(n, dtype=np.int8)
        self._acted = False
        self._syndrome_hist.append(self._syndrome.copy())

    def tick(self, *, bounded: bool = True) -> bool:
        """Advances environment by one cycle (scores cycle t, evolves into t+1).

        Returns True if the system remains active for a new cycle, False if done.
        """
        with self._lock:
            if not self._active:
                return False

            e_end = self._e.copy()
            cleared = bool(np.all(self.code.syndrome(e_end) == 0))
            corrupted = self._failed or self.code.is_corrupted(e_end)
            new_fail = cleared and (self.code.logical_parity(e_end) == 1)
            failed_next = self._failed or new_fail

            if new_fail:
                self._e = (self._e ^ self.code.L).astype(np.int8)

            reward = (self.params.r_survive if not failed_next else 0.0) - (
                self.params.c_logical
                if (not self._failed and failed_next)
                else 0.0
            )

            self._logs.append(
                CycleLog(
                    cycle=self._cycle,
                    elapsed_ms=(time.perf_counter() - self._start_perf)
                    * 1000.0,
                    theta=self._theta.copy(),
                    delta_e=self._delta_e.copy(),
                    e_start=self._e_start.copy(),
                    syndrome=self._syndrome_hist[-1].copy(),
                    action=self._net_action.copy(),
                    acted=self._acted,
                    e_end=e_end,
                    logical_failed=failed_next,
                    corrupted=corrupted,
                    reward=reward,
                )
            )
            self._failed = failed_next
            self._completed += 1

            if bounded and self._completed >= self.params.horizon:
                self._active = False
                self._cond.notify_all()
                return False

            switches = (
                self._rng.random(self.code.num_qubits) < self.params.q_switch
            ).astype(np.int8)
            self._theta = (self._theta ^ switches).astype(np.int8)
            self._cycle += 1
            self._open_cycle_locked()
            self._cond.notify_all()
            return True

    # -------------------------------------------------------------------------
    # Pluggable Real-Time Background Clock
    # -------------------------------------------------------------------------

    @contextmanager
    def realtime(
        self, tick_ms: float = 15.0, *, bounded: bool = True
    ) -> Iterator["QuantumMemory"]:
        """Runs `tick()` autonomously every `tick_ms` ms on a daemon thread."""
        if tick_ms <= 0.0:
            raise ValueError("tick_ms must be > 0.")
        stop_evt = threading.Event()
        dt_s = tick_ms / 1000.0
        t0 = time.perf_counter()

        def _clock_loop() -> None:
            step = 1
            while not stop_evt.is_set():
                wait_s = max(0.0, (t0 + step * dt_s) - time.perf_counter())
                if stop_evt.wait(timeout=wait_s):
                    break
                if not self.tick(bounded=bounded):
                    break
                step += 1

        thread = threading.Thread(
            target=_clock_loop, name="QuantumMemoryClock", daemon=True
        )
        thread.start()
        try:
            yield self
        finally:
            stop_evt.set()
            with self._lock:
                self._active = False
                self._cond.notify_all()
            thread.join(timeout=2.0)

    def wait_until_done(self, timeout_s: float | None = None) -> bool:
        """Blocks until `horizon` cycles finish in real-time mode."""
        deadline = (
            None if timeout_s is None else time.perf_counter() + timeout_s
        )
        with self._lock:
            while self._active:
                rem = (
                    None
                    if deadline is None
                    else max(0.0, deadline - time.perf_counter())
                )
                if rem is not None and rem <= 0.0:
                    return False
                self._cond.wait(timeout=rem)
            return True

    # -------------------------------------------------------------------------
    # Client Accessors & Internal Hooks
    # -------------------------------------------------------------------------

    def client(self) -> QuantumClient:
        return QuantumClient(self)

    def oracle_client(self) -> OracleClient:
        return OracleClient(self)

    @property
    def current_cycle(self) -> int:
        with self._lock:
            return self._cycle

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def _read_syndrome(self) -> tuple[int, np.ndarray]:
        with self._lock:
            return self._cycle, self._syndrome.copy()

    def _wait_next_cycle(
        self, after_cycle: int, timeout_s: float | None = None
    ) -> tuple[int, np.ndarray] | None:
        deadline = (
            None if timeout_s is None else time.perf_counter() + timeout_s
        )
        with self._lock:
            while self._active and self._cycle <= after_cycle:
                rem = (
                    None
                    if deadline is None
                    else max(0.0, deadline - time.perf_counter())
                )
                if rem is not None and rem <= 0.0:
                    return None
                self._cond.wait(timeout=rem)
            if not self._active and self._cycle <= after_cycle:
                return None
            return self._cycle, self._syndrome.copy()

    def _copy_syndrome_history(self) -> list[np.ndarray]:
        with self._lock:
            return [s.copy() for s in self._syndrome_hist]

    def _copy_true_flip_probs(self) -> np.ndarray:
        with self._lock:
            return self._flip_probs_locked().copy()

    def _apply_correction(self, action: Sequence[int] | np.ndarray) -> int:
        n = self.code.num_qubits
        act = np.asarray(action, dtype=np.int8)
        if act.shape != (n,) or np.any((act != 0) & (act != 1)):
            raise ValueError(
                f"Expected binary action of shape ({n},), got {act}."
            )
        with self._lock:
            if not self._active:
                return -1
            self._e = (self._e ^ act).astype(np.int8)
            self._syndrome = self.code.syndrome(self._e)
            self._net_action = (self._net_action ^ act).astype(np.int8)
            self._acted = True
            return self._cycle

    def result(self, *, late_actions: int = 0) -> EpisodeResult:
        """Builds an immutable `EpisodeResult` from completed cycle logs."""
        with self._lock:
            logs = tuple(self._logs)
        horizon = len(logs)
        lifetime = next(
            (lg.cycle - 1 for lg in logs if lg.logical_failed), horizon
        )
        readout_lifetime = next(
            (lg.cycle - 1 for lg in logs if lg.corrupted), horizon
        )
        return EpisodeResult(
            lifetime=lifetime,
            readout_lifetime=readout_lifetime,
            total_reward=float(sum(lg.reward for lg in logs)),
            missed_cycles=sum(1 for lg in logs if not lg.acted),
            late_actions=late_actions,
            logs=logs,
        )


def run_episode(
    params: Params,
    decoder: BaseDecoder | None = None,
    *,
    tick_ms: float | None = None,
    use_oracle: bool = False,
) -> EpisodeResult:
    """Runs a full horizon-T episode in either fast mode (`tick_ms=None`)

    or real-time background-clock mode (`tick_ms > 0`).
    """
    mem = QuantumMemory(params)
    client = mem.oracle_client() if use_oracle else mem.client()
    late_actions = 0

    if tick_ms is None:
        if decoder is not None:
            decoder.reset(client)
        while mem.is_active:
            if decoder is not None:
                _, syn = client.measure()
                client.correct(decoder.decode(syn, client))
            mem.tick(bounded=True)
    else:
        with mem.realtime(tick_ms=tick_ms, bounded=True):
            if decoder is None:
                mem.wait_until_done()
            else:
                decoder.reset(client)
                last = 0
                while client.is_active:
                    nxt = client.wait_next_cycle(
                        after_cycle=last, timeout_s=(tick_ms / 1000.0) * 5.0
                    )
                    if nxt is None:
                        break
                    measured_cycle, syn = nxt
                    last = measured_cycle
                    landed = client.correct(decoder.decode(syn, client))
                    if landed > measured_cycle:
                        late_actions += 1
                mem.wait_until_done()

    return mem.result(late_actions=late_actions)
