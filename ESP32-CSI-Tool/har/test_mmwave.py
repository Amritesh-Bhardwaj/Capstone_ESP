"""Checks for har/mmwave.py against hand-built frames of known content."""

import struct

import mmwave
from csi_pipeline import parse_line as parse_csi


def frame(present, distance, energy):
    body = struct.pack("<BH", present, distance) + struct.pack(f"<{len(energy)}H", *energy)
    return (mmwave.REPORT_HEAD + struct.pack("<H", len(body)) + body + mmwave.REPORT_TAIL).hex().upper()


def test_report_decodes():
    energy = list(range(100, 1700, 100))
    r = mmwave.parse_line(f"MMWAVE,123456,{frame(1, 87, energy)}\n")
    assert r == mmwave.Reading(123456, True, 87, tuple(energy))


def test_absent():
    assert mmwave.parse_line(f"MMWAVE,1,{frame(0, 0, [0] * 16)}").present is False


def test_rejects_bad_length_tail_and_acks():
    good = frame(1, 5, [1] * 16)
    assert mmwave.parse_line(f"MMWAVE,1,{good[:-8]}00000000") is None       # wrong tail
    assert mmwave.parse_line(f"MMWAVE,1,{good[:8]}FF00{good[12:]}") is None  # wrong length
    ack = "FDFCFBFA0400120100000403" + "0201"
    assert mmwave.parse_line(f"MMWAVE,1,{ack}") is None
    assert mmwave.is_ack(f"MMWAVE,1,{ack}")
    assert mmwave.parse_line("MMWAVE,x,zz") is None
    assert mmwave.parse_line("CSI_DATA,PASSIVE,...") is None


def test_relayed_line_carries_its_source():
    r = mmwave.parse_line(f"MMWAVE,9,{frame(1, 40, [2] * 16)},1A:D1:F9:37:63:F4")
    assert r.present and r.distance == 40 and r.source == "1A:D1:F9:37:63:F4"
    assert mmwave.parse_line(f"MMWAVE,9,{frame(1, 40, [2] * 16)}").source is None
    assert mmwave.parse_line(f"MMWAVE,9,{frame(1, 40, [2] * 16)},not-a-mac") is None
    assert mmwave.parse_line(f"MMWAVE,9,{frame(1, 40, [2] * 16)},1A:D1,extra") is None


def test_csi_parser_ignores_radar_lines():
    assert parse_csi(f"MMWAVE,1,{frame(1, 5, [1] * 16)}") is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
