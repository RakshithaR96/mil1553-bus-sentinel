"""Deterministic synthetic 1553 traffic.

A bus controller runs a fixed schedule of periodic transfers inside 50 Hz
minor frames. Every transfer carries a rolling counter in data word 0 and
slowly varying sensor-like values in the remaining words. Remote terminals
answer with a per-device nominal response time plus small jitter.

All names and values are invented for simulation purposes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .protocol import BusMessage, CommandWord, StatusWord

MINOR_FRAME_HZ = 50
INTERMESSAGE_GAP_US = 8.0
RESPONSE_JITTER_US = 0.15


@dataclass(frozen=True)
class ScheduledTransfer:
    name: str
    rt: int
    sa: int
    transmit: bool  # True: RT -> BC, False: BC -> RT
    wc: int
    rate_hz: int


DEFAULT_SCHEDULE: tuple[ScheduledTransfer, ...] = (
    ScheduledTransfer("attitude", rt=1, sa=1, transmit=True, wc=6, rate_hz=50),
    ScheduledTransfer("air_data", rt=2, sa=1, transmit=True, wc=4, rate_hz=25),
    ScheduledTransfer("engine_status", rt=3, sa=2, transmit=True, wc=8, rate_hz=10),
    ScheduledTransfer("display_update", rt=4, sa=3, transmit=False, wc=10, rate_hz=10),
    ScheduledTransfer("fuel_status", rt=3, sa=4, transmit=True, wc=3, rate_hz=5),
    ScheduledTransfer("health_report", rt=5, sa=30, transmit=True, wc=2, rate_hz=1),
)


def nominal_response_us(rt: int) -> float:
    """Device-specific nominal response time, inside the 4-12 us window."""
    return 5.0 + 0.35 * rt


class TrafficGenerator:
    def __init__(
        self,
        schedule: tuple[ScheduledTransfer, ...] = DEFAULT_SCHEDULE,
        seed: int = 0,
        minor_frame_hz: int = MINOR_FRAME_HZ,
    ) -> None:
        for transfer in schedule:
            if minor_frame_hz % transfer.rate_hz:
                raise ValueError(f"{transfer.name}: rate must divide {minor_frame_hz} Hz")
        self.schedule = schedule
        self.minor_frame_hz = minor_frame_hz
        self.rng = np.random.default_rng(seed)
        self._counters = {t.name: int(self.rng.integers(0, 0xFFFF)) for t in schedule}
        self._phases = {t.name: self.rng.uniform(0, 2 * np.pi, size=t.wc) for t in schedule}

    def generate(self, duration_s: float) -> list[BusMessage]:
        frame_us = 1e6 / self.minor_frame_hz
        messages: list[BusMessage] = []
        for frame in range(int(duration_s * self.minor_frame_hz)):
            t_us = frame * frame_us + 50.0
            for transfer in self.schedule:
                if frame % (self.minor_frame_hz // transfer.rate_hz):
                    continue
                message = self._build(transfer, t_us)
                messages.append(message)
                t_us += message.duration_us + INTERMESSAGE_GAP_US
        return messages

    def _build(self, transfer: ScheduledTransfer, t_us: float) -> BusMessage:
        response = nominal_response_us(transfer.rt) + self.rng.normal(0.0, RESPONSE_JITTER_US)
        return BusMessage(
            t_us=t_us,
            cmd=CommandWord(transfer.rt, transfer.transmit, transfer.sa, transfer.wc),
            data=self._data(transfer, t_us),
            status=StatusWord(transfer.rt),
            response_us=float(response),
        )

    def _data(self, transfer: ScheduledTransfer, t_us: float) -> tuple[int, ...]:
        counter = self._counters[transfer.name]
        self._counters[transfer.name] = (counter + 1) & 0xFFFF
        t_s = t_us / 1e6
        words = [counter]
        phases = self._phases[transfer.name]
        for i in range(1, transfer.wc):
            value = 2048 + 900 * np.sin(2 * np.pi * (0.05 + 0.02 * i) * t_s + phases[i])
            value += self.rng.normal(0.0, 15.0)
            words.append(int(np.clip(value, 0, 0xFFFF)))
        return tuple(words)
