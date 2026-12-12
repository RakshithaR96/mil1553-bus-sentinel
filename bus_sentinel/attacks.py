"""Synthetic attack injectors.

Each injector takes clean traffic and returns a new, time-sorted message list
with attack traffic labelled for evaluation. Inputs are never modified.

Attack models
-------------
flood              A rogue controller repeats a legitimate transfer at a very
                   high rate, consuming bus bandwidth.
replay             A rogue device answers one transfer with data recorded
                   earlier, so values look plausible but are stale.
spoofed_response   A rogue device impersonates a remote terminal. Its
                   electrical response timing differs from the real device.
bc_impersonation   A rogue controller issues commands that are not part of the
                   schedule: unknown transfers, unused addresses, mode codes.
"""

from __future__ import annotations

import bisect
from dataclasses import replace

import numpy as np

from .protocol import BusMessage, CommandWord, StatusWord


def _in_window(message: BusMessage, start_s: float, duration_s: float) -> bool:
    return start_s * 1e6 <= message.t_us < (start_s + duration_s) * 1e6


def _sorted(messages: list[BusMessage]) -> list[BusMessage]:
    return sorted(messages, key=lambda m: m.t_us)


def inject_flood(
    messages: list[BusMessage],
    start_s: float,
    duration_s: float,
    rate_hz: float = 1500.0,
    seed: int = 0,
) -> list[BusMessage]:
    rng = np.random.default_rng(seed)
    window = [m for m in messages if _in_window(m, start_s, duration_s)]
    if not window:
        return list(messages)
    template = window[0]
    n = int(duration_s * rate_hz)
    times = start_s * 1e6 + np.sort(rng.uniform(0, duration_s * 1e6, size=n))
    injected = [
        replace(template, t_us=float(t), response_us=template.response_us, label="flood")
        for t in times
    ]
    return _sorted(list(messages) + injected)


def inject_replay(
    messages: list[BusMessage],
    start_s: float,
    duration_s: float,
    rt: int,
    sa: int,
    lag_s: float = 5.0,
) -> list[BusMessage]:
    history: dict[tuple, tuple[list[float], list[tuple[int, ...]]]] = {}
    for m in messages:
        times, datas = history.setdefault(m.key, ([], []))
        times.append(m.t_us)
        datas.append(m.data)

    out = []
    for m in messages:
        if m.cmd.rt == rt and m.cmd.sa == sa and m.cmd.transmit and _in_window(m, start_s, duration_s):
            times, datas = history[m.key]
            idx = bisect.bisect_right(times, m.t_us - lag_s * 1e6) - 1
            if idx >= 0:
                m = replace(m, data=datas[idx], label="replay")
        out.append(m)
    return out


def inject_spoofed_responses(
    messages: list[BusMessage],
    start_s: float,
    duration_s: float,
    rt: int,
    extra_delay_us: float = 1.2,
    jitter_us: float = 0.4,
    wrong_address_prob: float = 0.02,
    seed: int = 0,
) -> list[BusMessage]:
    rng = np.random.default_rng(seed)
    out = []
    for m in messages:
        if m.cmd.rt == rt and m.cmd.transmit and _in_window(m, start_s, duration_s):
            status_rt = rt if rng.random() >= wrong_address_prob else (rt + 1) % 31
            data = tuple(
                int(np.clip(w + rng.normal(0, 40), 0, 0xFFFF)) if i else w
                for i, w in enumerate(m.data)
            )
            m = replace(
                m,
                response_us=float(m.response_us + extra_delay_us + rng.normal(0, jitter_us)),
                status=StatusWord(status_rt),
                data=data,
                label="spoofed_response",
            )
        out.append(m)
    return out


def inject_bc_impersonation(
    messages: list[BusMessage],
    start_s: float,
    duration_s: float,
    rate_hz: float = 10.0,
    seed: int = 0,
) -> list[BusMessage]:
    rng = np.random.default_rng(seed)
    rogue_commands = [
        (CommandWord(rt=1, transmit=True, sa=31, wc=4), True),  # mode code: shut down transmitter
        (CommandWord(rt=3, transmit=False, sa=2, wc=8), True),  # write to a transmit-only subaddress
        (CommandWord(rt=12, transmit=True, sa=5, wc=4), False),  # unused address: no response
        (CommandWord(rt=2, transmit=True, sa=9, wc=16), True),  # unknown subaddress
    ]
    n = int(duration_s * rate_hz)
    times = start_s * 1e6 + np.sort(rng.uniform(0, duration_s * 1e6, size=n))
    injected = []
    for t in times:
        cmd, answers = rogue_commands[int(rng.integers(len(rogue_commands)))]
        data = tuple(int(x) for x in rng.integers(0, 0xFFFF, size=cmd.data_word_count))
        injected.append(
            BusMessage(
                t_us=float(t),
                cmd=cmd,
                data=data,
                status=StatusWord(cmd.rt) if answers else None,
                response_us=6.0 if answers else None,
                label="bc_impersonation",
            )
        )
    return _sorted(list(messages) + injected)
