"""Record raw serial lines from every mesh board, with a scene label.

    csi_env/bin/python har/mesh_record.py --label empty --duration 120 \
        --ports /dev/cu.usbserial-57460201261 /dev/cu.usbmodem101

Writes ``har/recordings/mesh/<timestamp>_<label>.lines``: a ``#`` header with
the label, ports and start time, then one line per serial line,

    <arrival unix time>\t<port>\t<raw line>

Raw, so any later method can replay it through ``mesh_engine`` (feed_line takes
the same three things). The label is what a person states about the room --
never inferred (docs/METHODS.md section 4). ``--lead-in`` gives the people in
the room time to leave before anything is kept.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import pathlib
import sys
import threading
import time

import serial

import mmwave

OUT = pathlib.Path(__file__).resolve().parent / "recordings" / "mesh"
BAUD = {"usbmodem": 115200}      # native-USB boards ignore baud; UART bridges need 460800


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ports", nargs="+", required=True)
    ap.add_argument("--label", required=True, help="what is in the room, stated by a person")
    ap.add_argument("--duration", type=float, required=True, help="seconds kept")
    ap.add_argument("--lead-in", type=float, default=0.0, help="seconds discarded first")
    args = ap.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    path = OUT / f"{stamp}_{args.label}.lines"
    lock = threading.Lock()
    stop = threading.Event()
    keep_from = time.time() + args.lead_in
    counts = collections.Counter()
    links = collections.Counter()
    radar = collections.Counter()
    errors = []

    with path.open("w") as out:
        out.write(f"# label={args.label}\n# ports={' '.join(args.ports)}\n"
                  f"# lead_in_s={args.lead_in} duration_s={args.duration}\n"
                  f"# kept_from_unix={keep_from:.3f}\n")

        def read(port: str) -> None:
            # Opening a UART-bridge port toggles DTR/RTS, which resets the
            # ESP32; the bridge then glitches once ("readiness to read but
            # returned no data"). Reopen rather than lose the board.
            baud = next((b for k, b in BAUD.items() if k in port), 460800)
            failures = 0
            while not stop.is_set():
                try:
                    with serial.Serial(port, baud, timeout=0.3) as ser:
                        read_lines(ser, port)
                except serial.SerialException as exc:
                    failures += 1
                    counts[(port, "reconnects")] += 1
                    if failures > 20:
                        errors.append(f"{port}: {exc}")
                        return
                    time.sleep(0.5)

        def read_lines(ser, port: str) -> None:
                while not stop.is_set():
                    raw = ser.readline()
                    now = time.time()
                    if not raw or now < keep_from:
                        continue
                    line = raw.decode("ascii", errors="replace").strip()
                    with lock:
                        out.write(f"{now:.4f}\t{port}\t{line}\n")
                        kind = line.split(",", 1)[0]
                        counts[(port, kind)] += 1
                        if kind == "CSI_DATA":
                            p = line.split(",", 3)
                            if len(p) == 4:
                                links[(p[1], p[2])] += 1
                        elif kind == "MMWAVE":
                            r = mmwave.parse_line(line)
                            if r:
                                radar["present" if r.present else "absent"] += 1

        threads = [threading.Thread(target=read, args=(p,), daemon=True) for p in args.ports]
        for t in threads:
            t.start()
        if args.lead_in:
            print(f"lead-in {args.lead_in:.0f} s (not kept) ...", flush=True)
            time.sleep(args.lead_in)
        print(f"recording '{args.label}' for {args.duration:.0f} s -> {path}", flush=True)
        time.sleep(args.duration)
        stop.set()
        for t in threads:
            t.join(timeout=2)

    for e in errors:
        print("ERROR", e)
    d = args.duration
    print("\nlinks (rx <- tx):")
    for (rx, tx), n in sorted(links.items()):
        print(f"  {rx} <- {tx}: {n / d:.1f}/s")
    print(f"radar readings: {dict(radar)}")
    for (port, kind), n in sorted(counts.items()):
        print(f"  {port} {kind[:12]}: {n}")
    return 1 if errors or not links else 0


if __name__ == "__main__":
    sys.exit(main())
