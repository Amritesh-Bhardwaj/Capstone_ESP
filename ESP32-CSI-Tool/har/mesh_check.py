"""Pre-flight for the 3-node ESP-NOW mesh: is every directed link alive?

Reads every board at once and reports, per link (receiver <- transmitter),
the CSI row rate, mean RSSI, and rows the parser rejected. With N nodes each
broadcasting at TX_HZ there are N*(N-1) links, each expected near TX_HZ.

    csi_env/bin/python har/mesh_check.py --ports /dev/cu.usbserial-A /dev/cu.usbserial-B /dev/cu.usbserial-C

A link far below the others is a placement problem (body of the room in the
way is fine; metal or a wall is not). A link at zero is a dead node or a
channel mismatch.
"""

from __future__ import annotations

import argparse
import collections
import sys
import threading
import time

import serial

import mmwave
from csi_pipeline import parse_line

MESH_BAUD = 460800


def link_of(line: str) -> tuple | None:
    """(receiver, transmitter) from a mesh CSI_DATA row."""
    parts = line.split(",", 3)
    return (parts[1], parts[2]) if len(parts) == 4 else None


def read_port(port: str, baud: int, seconds: float, out: dict, lock: threading.Lock) -> None:
    rssi = collections.defaultdict(list)
    rejected = collections.Counter()
    radar = 0
    try:
        ser = serial.Serial(port, baud, timeout=0.5)
    except serial.SerialException as exc:
        with lock:
            out[port] = {"error": str(exc)}
        return
    with ser:
        end = time.time() + seconds
        while time.time() < end:
            line = ser.readline().decode("ascii", errors="replace")
            if line.startswith("CSI_DATA,"):
                link = link_of(line)
                frame = parse_line(line)
                if frame is None or link is None:
                    rejected[link] += 1
                else:
                    rssi[link].append(frame.rssi)
            elif line.startswith("MMWAVE,") and mmwave.parse_line(line):
                radar += 1
    with lock:
        out[port] = {"rssi": rssi, "rejected": rejected, "radar": radar}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ports", nargs="+", required=True)
    ap.add_argument("--baud", type=int, default=MESH_BAUD)
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--tx-hz", type=float, default=40.0, help="firmware CONFIG_MESH_TX_HZ")
    args = ap.parse_args(argv)

    out, lock = {}, threading.Lock()
    threads = [threading.Thread(target=read_port, args=(p, args.baud, args.duration, out, lock))
               for p in args.ports]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    d = args.duration
    healthy = True
    for port in args.ports:
        res = out[port]
        if "error" in res:
            print(f"{port}: {res['error']}")
            healthy = False
            continue
        links = sorted(res["rssi"])
        rx = links[0][0] if links else "?"
        print(f"\n{port}  (node {rx})  radar {res['radar'] / d:.1f}/s")
        if not links:
            print("  no mesh CSI rows -- wrong firmware, wrong baud, or no other node on the channel")
            healthy = False
        for link in links:
            n = len(res["rssi"][link])
            rate = n / d
            mean = sum(res["rssi"][link]) / n
            flag = "" if rate >= 0.8 * args.tx_hz else "   <-- low"
            healthy &= not flag
            print(f"  {link[0]} <- {link[1]}  {rate:5.1f}/s  RSSI {mean:6.1f} dBm  "
                  f"rejected {res['rejected'][link]}{flag}")
    expected = len(args.ports) * (len(args.ports) - 1)
    seen = sum(len(out[p].get("rssi", {})) for p in args.ports)
    print(f"\nlinks seen {seen}/{expected}")
    return 0 if healthy and seen == expected else 1


if __name__ == "__main__":
    sys.exit(main())
