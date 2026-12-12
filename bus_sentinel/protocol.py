"""Simplified MIL-STD-1553B word and message model.

Only the parts needed for traffic monitoring are modelled: command words,
status words, data words, response timing and message duration. Electrical
signalling (Manchester encoding, sync waveforms, parity) is not simulated.
"""

from __future__ import annotations

from dataclasses import dataclass

WORD_TIME_US = 20.0  # 3-bit sync + 16 data bits + parity at 1 Mbit/s
MODE_CODE_SUBADDRESSES = (0, 31)
BROADCAST_RT = 31


def _check_field(name: str, value: int, bits: int) -> None:
    if not 0 <= value < (1 << bits):
        raise ValueError(f"{name}={value} does not fit in {bits} bits")


@dataclass(frozen=True)
class CommandWord:
    """Command word sent by the bus controller (BC)."""

    rt: int
    transmit: bool
    sa: int
    wc: int  # data word count 1..32, or the mode code number for SA 0/31

    def __post_init__(self) -> None:
        _check_field("rt", self.rt, 5)
        _check_field("sa", self.sa, 5)
        if self.is_mode_code:
            _check_field("mode_code", self.wc, 5)
        elif not 1 <= self.wc <= 32:
            raise ValueError(f"word count {self.wc} must be in 1..32")

    @property
    def is_mode_code(self) -> bool:
        return self.sa in MODE_CODE_SUBADDRESSES

    @property
    def data_word_count(self) -> int:
        if self.is_mode_code:
            # Mode codes 16-31 carry a single data word.
            return 1 if self.wc >= 16 else 0
        return self.wc

    def encode(self) -> int:
        # A word count of 32 is transmitted as 0.
        return (self.rt << 11) | (int(self.transmit) << 10) | (self.sa << 5) | (self.wc % 32)

    @classmethod
    def decode(cls, word: int) -> CommandWord:
        _check_field("word", word, 16)
        rt = (word >> 11) & 0x1F
        transmit = bool((word >> 10) & 0x1)
        sa = (word >> 5) & 0x1F
        field = word & 0x1F
        wc = field if sa in MODE_CODE_SUBADDRESSES else (field or 32)
        return cls(rt, transmit, sa, wc)


@dataclass(frozen=True)
class StatusWord:
    """Status word returned by a remote terminal (RT)."""

    rt: int
    message_error: bool = False
    service_request: bool = False
    busy: bool = False
    subsystem_flag: bool = False
    terminal_flag: bool = False

    def __post_init__(self) -> None:
        _check_field("rt", self.rt, 5)

    def encode(self) -> int:
        return (
            (self.rt << 11)
            | (int(self.message_error) << 10)
            | (int(self.service_request) << 8)
            | (int(self.busy) << 3)
            | (int(self.subsystem_flag) << 2)
            | int(self.terminal_flag)
        )

    @classmethod
    def decode(cls, word: int) -> StatusWord:
        _check_field("word", word, 16)
        return cls(
            rt=(word >> 11) & 0x1F,
            message_error=bool((word >> 10) & 1),
            service_request=bool((word >> 8) & 1),
            busy=bool((word >> 3) & 1),
            subsystem_flag=bool((word >> 2) & 1),
            terminal_flag=bool(word & 1),
        )


@dataclass(frozen=True)
class BusMessage:
    """One complete bus transaction as seen by a passive bus monitor."""

    t_us: float
    cmd: CommandWord
    data: tuple[int, ...] = ()
    status: StatusWord | None = None
    response_us: float | None = None
    bus: str = "A"
    label: str = "normal"  # ground truth, used only for evaluation

    @property
    def key(self) -> tuple[int, bool, int, int]:
        """Identity of the transfer: (rt, transmit, subaddress, word count)."""
        return (self.cmd.rt, self.cmd.transmit, self.cmd.sa, self.cmd.wc)

    @property
    def duration_us(self) -> float:
        words = 1 + self.cmd.data_word_count + (1 if self.status is not None else 0)
        return words * WORD_TIME_US + (self.response_us or 0.0)
