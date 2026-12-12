from collections import Counter

import pytest

from bus_sentinel.traffic import DEFAULT_SCHEDULE, ScheduledTransfer, TrafficGenerator


def test_generation_is_deterministic():
    a = TrafficGenerator(seed=3).generate(2.0)
    b = TrafficGenerator(seed=3).generate(2.0)
    assert a == b


def test_messages_follow_schedule_rates():
    messages = TrafficGenerator(seed=0).generate(10.0)
    counts = Counter(m.cmd.rt * 100 + m.cmd.sa for m in messages)
    for transfer in DEFAULT_SCHEDULE:
        assert counts[transfer.rt * 100 + transfer.sa] == transfer.rate_hz * 10


def test_messages_are_time_ordered_and_do_not_overlap():
    messages = TrafficGenerator(seed=0).generate(2.0)
    for prev, cur in zip(messages, messages[1:]):
        assert cur.t_us >= prev.t_us + prev.duration_us


def test_counter_increments_per_transfer():
    messages = [m for m in TrafficGenerator(seed=0).generate(2.0) if m.cmd.rt == 1]
    for prev, cur in zip(messages, messages[1:]):
        assert cur.data[0] == (prev.data[0] + 1) & 0xFFFF


def test_response_times_inside_standard_window():
    messages = TrafficGenerator(seed=0).generate(5.0)
    assert all(4.0 <= m.response_us <= 12.0 for m in messages)


def test_rate_must_divide_minor_frame():
    with pytest.raises(ValueError):
        TrafficGenerator(schedule=(ScheduledTransfer("odd", 1, 1, True, 1, rate_hz=3),))
