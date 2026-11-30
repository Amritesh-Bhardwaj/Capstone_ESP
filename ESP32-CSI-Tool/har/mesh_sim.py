"""Synthetic mesh serial lines, for running the dashboard with no hardware.

Emits exactly what the mesh firmware prints -- ``CSI_DATA`` rows with the
receiver MAC in field 2, ``MMWAVE`` report frames, ``MESH_NODE`` banners -- so
demo mode runs the same parser, detector and UI code as live mode. Only the
source is fake, and the dashboard labels it SIMULATED.

The physics is deliberately crude and is NOT evidence of anything:

* empty room: each link carries 3 slow independent multipath modes plus int8
  quantisation, giving effective_rank near the measured empty-room 3.3;
* a moving person adds many fast, independent perturbations on links near
  their path, raising the rank (as measured: 4.0 for one person walking);
* a still person adds almost nothing to CSI -- the measured reality -- but the
  radar still reports them.

Never quote a number produced from this module (CONTEXT.md section 12).
"""

from __future__ import annotations

import math

import numpy as np

import mmwave

NODE_RADIUS_M = 2.0
NULL_BINS = [0] + list(range(27, 38))       # 'fft' layout guard + DC
LOOP_S = 150.0


def start_angle(n: int) -> float:
    """Two nodes sit left and right (one link across the view); three or more
    start at the back. ``static/mesh.html`` uses the same rule."""
    return 180.0 if n == 2 else -90.0


def node_positions(n: int) -> np.ndarray:
    """Node i at angle start + i*360/n degrees, NODE_RADIUS_M from the centre."""
    ang = np.radians(start_angle(n) + np.arange(n) * 360.0 / n)
    return np.stack([np.cos(ang), np.sin(ang)], axis=1) * NODE_RADIUS_M


def _seg_dist(p, a, b) -> float:
    ab, ap = b - a, p - a
    t = np.clip(np.dot(ap, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0)
    return float(np.linalg.norm(ap - t * ab))


class MeshSim:
    """``lines_until(t)`` yields every line the boards would print up to ``t``."""

    def __init__(self, n_nodes: int = 3, tx_hz: float = 40.0, radar_node: int = 0,
                 seed: int = 7, script=None):
        self.rng = np.random.default_rng(seed)
        self.n = n_nodes
        self.tx_hz = tx_hz
        self.radar_node = radar_node
        self.macs = [f"1A:5E:00:00:00:{i + 1:02X}" for i in range(n_nodes)]
        self.pos = node_positions(n_nodes)
        self.script = script or self.default_script
        self.t_csi = 0.0
        self.t_radar = 0.0
        self.banners_sent = False
        self.links = {}
        for rx in range(n_nodes):
            for tx in range(n_nodes):
                if rx != tx:
                    self.links[(rx, tx)] = {
                        "base": self.rng.uniform(14, 26, 64),
                        "phase": self.rng.uniform(-np.pi, np.pi, 64),
                        "modes": self.rng.normal(0, 1, (3, 64)),
                        "mode_f": self.rng.uniform(0.02, 0.12, 3),
                        "motion": self.rng.normal(0, 1, (10, 64)),
                        "motion_f": self.rng.uniform(1.5, 9.0, 10),
                        "rssi": int(self.rng.integers(-58, -46)),
                    }

    # -- scenario ----------------------------------------------------------

    @staticmethod
    def default_script(t: float):
        """(position or None, moving) at time t; loops every LOOP_S."""
        t = t % LOOP_S
        if t < 55:                                    # empty: baseline warm-up
            return None, False
        if t < 85:                                    # walk a loop through the room
            a = (t - 55) * 0.8
            return np.array([1.1 * math.cos(a), 1.1 * math.sin(a)]), True
        if t < 125:                                   # sit still
            return np.array([0.4, 0.5]), False
        if t < 135:                                   # walk out past node 2
            f = (t - 125) / 10
            return np.array([0.4, 0.5]) * (1 - f) + np.array([-2.6, 1.8]) * f, True
        return None, False

    def disturbance(self, rx: int, tx: int, t: float) -> float:
        p, moving = self.script(t)
        if p is None:
            return 0.0
        near = math.exp(-(_seg_dist(p, self.pos[rx], self.pos[tx]) / 0.9) ** 2)
        return near * (1.0 if moving else 0.03)

    # -- line formatting ---------------------------------------------------

    def _csi_line(self, rx: int, tx: int, t: float) -> str:
        L = self.links[(rx, tx)]
        slow = (np.sin(2 * np.pi * L["mode_f"] * t)[:, None] * L["modes"]).sum(0) * 0.08
        d = self.disturbance(rx, tx, t)
        fast = 0.0
        if d > 0:
            ph = 2 * np.pi * L["motion_f"] * t + self.rng.uniform(0, 0.6, 10)
            fast = (np.sin(ph)[:, None] * L["motion"]).sum(0) * 0.05 * d
        amp = np.clip(L["base"] * (1 + slow + fast), 0, 120)
        amp[NULL_BINS] = 0
        re = np.clip(np.round(amp * np.cos(L["phase"])), -128, 127).astype(int)
        im = np.clip(np.round(amp * np.sin(L["phase"])), -128, 127).astype(int)
        tokens = " ".join(f"{i} {r}" for i, r in zip(im, re))   # (imag, real) pairs
        rssi = L["rssi"] + int(self.rng.integers(-1, 2))
        header = [self.macs[rx], self.macs[tx], rssi, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                  -96, 0, 6, 0, int(t * 1e6), 0, 24, 0, 0, f"{t:.6f}", 128]
        return "CSI_DATA," + ",".join(map(str, header)) + ",[" + tokens + " ]"

    def _radar_line(self, t: float) -> str:
        p, moving = self.script(t)
        present = p is not None
        dist_cm = 0
        energy = list(self.rng.integers(8, 30, 16))
        if present:
            d = float(np.linalg.norm(p - self.pos[self.radar_node]))
            dist_cm = int(d * 100)
            gate = min(int(d / 0.7), 15)
            peak = 40000 if moving else 6000
            for g in range(16):
                energy[g] += int(peak * math.exp(-abs(g - gate)) * self.rng.uniform(0.5, 1.0))
        energy = [min(int(e), 65535) for e in energy]
        body = bytes([int(present)]) + dist_cm.to_bytes(2, "little") + b"".join(
            e.to_bytes(2, "little") for e in energy)
        frame = mmwave.REPORT_HEAD + len(body).to_bytes(2, "little") + body + mmwave.REPORT_TAIL
        return f"MMWAVE,{int(t * 1e6)},{frame.hex().upper()}"

    def lines_until(self, t_end: float):
        """Yields (node_index, line, t) in time order up to t_end."""
        if not self.banners_sent:
            self.banners_sent = True
            for i, mac in enumerate(self.macs):
                yield i, f"MESH_NODE,{mac},channel=6,tx_hz={self.tx_hz:g}", 0.0
        dt = 1.0 / self.tx_hz
        while self.t_csi + dt <= t_end:
            self.t_csi += dt
            while self.t_radar + 0.1 <= self.t_csi:
                self.t_radar += 0.1
                yield self.radar_node, self._radar_line(self.t_radar), self.t_radar
            for tx in range(self.n):
                for rx in range(self.n):
                    if rx != tx:
                        yield rx, self._csi_line(rx, tx, self.t_csi), self.t_csi
