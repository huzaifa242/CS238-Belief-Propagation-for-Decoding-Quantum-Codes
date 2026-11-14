"""Episode orchestrator wiring QuantumMemory with Clients and Decoders."""

from src.clients.base_decoder import BaseDecoder
from src.clients.quantum_client import OracleClient, QuantumClient
from src.models.episode_result import EpisodeResult
from src.models.params import Params
from src.simulator.quantum_memory import QuantumMemory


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
    client = OracleClient(mem) if use_oracle else QuantumClient(mem)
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
