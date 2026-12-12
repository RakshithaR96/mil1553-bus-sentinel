import pytest

from bus_sentinel.protocol import BusMessage, CommandWord, StatusWord


@pytest.mark.parametrize("rt,transmit,sa,wc", [(1, True, 1, 6), (31, False, 30, 32), (0, True, 2, 1)])
def test_command_word_round_trip(rt, transmit, sa, wc):
    cmd = CommandWord(rt, transmit, sa, wc)
    assert CommandWord.decode(cmd.encode()) == cmd


def test_word_count_32_is_encoded_as_zero():
    assert CommandWord(1, True, 1, 32).encode() & 0x1F == 0


def test_mode_code_data_words():
    assert CommandWord(1, True, 31, 4).data_word_count == 0  # transmitter shutdown
    assert CommandWord(1, True, 0, 18).data_word_count == 1  # mode codes 16-31 carry one data word


def test_command_word_rejects_out_of_range_fields():
    with pytest.raises(ValueError):
        CommandWord(32, True, 1, 1)
    with pytest.raises(ValueError):
        CommandWord(1, True, 1, 33)


def test_status_word_round_trip():
    status = StatusWord(7, message_error=True, busy=True, terminal_flag=True)
    assert StatusWord.decode(status.encode()) == status


def test_message_duration():
    msg = BusMessage(0.0, CommandWord(1, True, 1, 6), data=(0,) * 6, status=StatusWord(1), response_us=6.0)
    assert msg.duration_us == pytest.approx(8 * 20.0 + 6.0)
