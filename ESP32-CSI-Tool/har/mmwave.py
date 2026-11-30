"""Decode the mmWave radar lines the `passive` firmware forwards.

The Waveshare HMMD sensor (S3KM1110, 24 GHz) hangs off the ESP32's UART2, and
the firmware (`_components/mmwave_component.h`) prints each complete radar
frame verbatim as

    MMWAVE,<esp_timer_us>,<frame hex>

interleaved with the CSI_DATA rows on the same serial port. `csi_pipeline`
ignores these lines; this module reads them.

Report frame (Waveshare wiki, "Report Mode"), little-endian:
    F4 F3 F2 F1 | len u16 | present u8 | distance u16 | energy u16 x 16 | F8 F7 F6 F5

`distance` is passed through raw: the wiki does not state its unit. Measure it
against a tape before quoting it in centimetres.

Why this exists: the radar sees a *still* person (micro-motion), which CSI on
this link cannot (DATA.md section 7). It is an independent label for every CSI
capture, not ground truth -- it has its own false triggers (fans, curtains).

    csi_env/bin/python har/mmwave.py --port /dev/cu.usbserial-XXXX --duration 20
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import struct
import sys
import time

REPORT_HEAD = bytes.fromhex("F4F3F2F1")
REPORT_TAIL = bytes.fromhex("F8F7F6F5")
ACK_HEAD = bytes.fromhex("FDFCFBFA")
_MAC_RE = re.compile(r"^[0-9A-Fa-f]{2}(:[0-9A-Fa-f]{2}){5}$")


@dataclasses.dataclass(frozen=True)
class Reading:
    t_us: int            # esp_timer of the board that printed the line
    present: bool
    distance: int        # raw, unit unverified
    energy: tuple        # one value per 0.7 m distance gate
    source: str | None = None   # mesh MAC of the radar node, when relayed over ESP-NOW


def parse_line(line: str) -> Reading | None:
    """A Reading for a report-frame line; None for ACKs, CSI rows, or junk.

    Two forms: ``MMWAVE,<us>,<hex>`` printed by the radar node itself, and
    ``MMWAVE,<us>,<hex>,<source mac>`` printed by a peer that received the
    report inside the radar node's ESP-NOW broadcast.
    """
    if not line.startswith("MMWAVE,"):
        return None
    parts = line.strip().split(",")
    if len(parts) not in (3, 4):
        return None
    source = parts[3] if len(parts) == 4 else None
    if source is not None and not _MAC_RE.match(source):
        return None
    try:
        t_us = int(parts[1])
        frame = bytes.fromhex(parts[2])
    except ValueError:
        return None
    if frame[:4] != REPORT_HEAD or frame[-4:] != REPORT_TAIL or len(frame) < 13:
        return None
    (length,) = struct.unpack_from("<H", frame, 4)
    body = frame[6:-4]
    if length != len(body) or length < 3 or (length - 3) % 2:
        return None
    present, distance = struct.unpack_from("<BH", body, 0)
    energy = struct.unpack_from(f"<{(length - 3) // 2}H", body, 3)
    return Reading(t_us, bool(present), distance, energy, source)


def is_ack(line: str) -> bool:
    parts = line.strip().split(",")
    return len(parts) == 3 and parts[0] == "MMWAVE" and parts[2].upper().startswith(ACK_HEAD.hex().upper())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Live check: radar readings and CSI rows from one port.")
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=460800)
    ap.add_argument("--duration", type=float, default=20.0)
    args = ap.parse_args(argv)

    import serial  # pyserial; imported here so parse_line needs no hardware deps

    counts = {"csi": 0, "mmwave": 0, "ack": 0, "bad_mmwave": 0}
    with serial.Serial(args.port, args.baud, timeout=0.5) as ser:
        end = time.time() + args.duration
        while time.time() < end:
            line = ser.readline().decode("ascii", errors="replace")
            if line.startswith("CSI_DATA,"):
                counts["csi"] += 1
            elif line.startswith("MMWAVE,"):
                r = parse_line(line)
                if r:
                    counts["mmwave"] += 1
                    print(f"{'PRESENT' if r.present else 'absent '}  dist={r.distance:4d}  "
                          f"energy={' '.join(f'{e:5d}' for e in r.energy)}")
                elif is_ack(line):
                    counts["ack"] += 1
                else:
                    counts["bad_mmwave"] += 1
    d = args.duration
    print(f"\n{d:.0f} s: CSI {counts['csi'] / d:.1f}/s, radar {counts['mmwave'] / d:.1f}/s, "
          f"acks {counts['ack']}, undecodable radar lines {counts['bad_mmwave']}")
    if counts["mmwave"] == 0:
        print("No radar reports. Check: TX->GPIO16, RX->GPIO17, 3V3, GND; firmware reflashed.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
