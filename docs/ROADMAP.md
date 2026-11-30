# Roadmap: from "it detects motion" to "wow"

Written 2026-12-01, after the two-node mesh was calibrated and scored. Each item
says what it adds, what it costs, and how it would be measured -- the project's
standing rule is that nothing is claimed without a null control and a held-out
test (see `METHODS.md`).

## Where we are

| Works, measured | Does not work / not measured |
|---|---|
| Our own ESP-NOW mesh on channel 13, no router involved, ~40 frames/s | Counting people (one link + single-target radar) |
| Wi-Fi tells walking from sitting: AUC 0.999 (ch 13), 1.00 (ch 6) | Seated people when the radar is not aimed at them |
| Empty-room calibration with 0% false activity, cross-checked | C3 -> ESP32 link direction (~0.1 frames/s) |
| Radar sees still people (92% when aimed at the chairs) | Any score from more than one session |
| Live tactical-map UI with sensors, fusion table, findings | Position of a person (only "which link" and "how far from the radar") |

## Phase 1 -- three identical ESP32s (planned)

**Buy:** 3x the same classic ESP32 as the radar node (ESP32-D0WD, e.g. WROOM-32).
Prefer the **WROOM-32U** variant (u.FL connector) with three 2.4 GHz dipole
antennas: a better, adjustable link, and the same firmware.

Why identical boards: the C3 -> ESP32 direction is silent because the two chips
behave differently; three of one chip gives all **6 directed links**.

Steps (half a day):
1. `./mesh/flash.sh esp32 <port>` on each board; pick "3 nodes" on the page.
2. Tape the boards down in a triangle at chest height; record 2x empty room;
   `har/mesh_calibrate.py` (it cross-checks itself).
3. Record sitting / walking per zone; score with the replay code used today.

Measure: per-link activity and which link fires when someone walks each edge
of the triangle (a zone-accuracy table, chance = 1/3).

## Phase 2 -- put people on the map

### 2a. With the radar we have (no new hardware)

The S3KM1110 gives **range only** (one target, no angle). Fused with the mesh:
the person is on the radar's range ring **and** inside the disturbed link's
zone; intersecting the two gives a position estimate (two candidates, one of
them usually outside the room). Draw it as a dot with an uncertainty blob.
Honest label: "estimated position".

### 2b. With an LD2450 (recommended purchase)

The **HLK-LD2450** (24 GHz) tracks **up to 3 people with x/y coordinates**,
~6 m range, ~60 degree field, 10 Hz, over UART -- it fits the existing radar
port and relay path. What it unlocks:

* real moving dots and trails on the tactical map (the single biggest visual win);
* **counting up to 3**, honestly, because the sensor resolves separate targets;
* automatic **position labels** for training the Wi-Fi side (Phase 3).

Caveat to state in the UI: it tracks *moving* targets best; a still person can
drop out, exactly like the current radar.

## Phase 3 -- use the GPUs: radar-taught Wi-Fi

The idea that makes this a project rather than a demo: **the radar labels the
Wi-Fi data automatically**, so hours of training data cost no manual labelling.
This is cross-modal supervision, the same principle as camera-supervised
WiFi pose work (CMU "DensePose from WiFi"; WiFi-JEPA, ECCV 2026).

1. Record long sessions with 3 ESP32s + LD2450: every CSI window gets the
   radar's (x, y, count, moving) at the same moment.
2. Train a small model (1D-CNN or Transformer over 6 links x 48 subcarriers x
   64 frames) to predict a coarse occupancy grid, count (0-3) and moving/still.
3. Evaluate **leave-one-session-out** (never a random split -- METHODS.md 2),
   against a majority-class baseline, with the confusion matrix shown.
4. Demo: unplug the radar; the map keeps tracking from Wi-Fi alone. Show the
   live disagreement between the two when the radar is back.

Optional: a webcam + pose estimator as a second teacher for activity labels
(walk / sit / stand / fall). Never needed at demo time.

Data budget: 3-4 sessions x 30 min. The current recorder and replay engine
already produce exactly the inputs a trainer needs.

## Phase 4 -- features that read as "wow" in a room

| Feature | Hardware | Effort | Why it lands |
|---|---|---|---|
| **Breathing and heart rate** panel with a live waveform | Seeed **MR60BHA2** 60 GHz kit (about $30, on a XIAO ESP32-C6, UART 115200, ESPHome support) | 1 day | Visible, physiological, contact-free. Recommended by the maker for still/sleeping subjects -- matches our "still person" gap |
| **Fall detection** alert | Seeed MR60FDA2 60 GHz, or the Phase-3 model | 1-2 days | A clear story (elderly care); demo onto a mat |
| **Gesture control** (swipe left/right near a link changes slides) | none | 2-3 days + GPU | Interactive: the examiner can try it |
| **Through-wall motion** | none | hours | One node each side of a wall; motion only, stated so |
| **Live self-scoring ("challenge mode")** | none | 1 day | The examiner presses "I am sitting / walking / gone"; the page scores itself live with a confusion matrix. Rigour you can watch |
| **Replay mode** with a timeline scrubber | none | 1 day | Demo-proof: if hardware misbehaves on the day, replay a recorded session through the same engine |
| Phone view + alert ("motion while away") | none | 1 day | IoT angle; the dashboard is already a web page |

Stretch, if there is budget: **ESPARGOS One** -- a phase-synchronised 4x2
array of ESP32 chips giving phase-coherent CSI, angle-of-arrival (MUSIC),
MIMO-radar range/velocity and a camera overlay of Wi-Fi signals. True
direction-finding from Wi-Fi; a different league of demo.

## Suggested order for the marks

1. Phase 1 (3x ESP32) + 2a (range-ring position) -- builds directly on today.
2. LD2450 + challenge mode + replay mode -- dots on the map, live scoring,
   and a demo that cannot fail.
3. Phase 3 on the GPUs -- the research contribution: radar-taught Wi-Fi,
   evaluated leave-one-session-out.
4. MR60BHA2 vitals -- the closing "and it sees you breathe" moment.

Keep the habit that got us here: every new number on the Findings card ships
with its chance line, its held-out test and its caveats.
