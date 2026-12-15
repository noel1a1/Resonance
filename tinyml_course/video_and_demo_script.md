# TinyThink Sprint: video script (3 min) and live demo plan

Project: **Resonance: on-device anomaly detection for building health** (SDG 11, SDG 9).

Say at the start of the video and of the demo: *"The model was trained and tested on simulated buildings. The deployment is
real: an ESP32 with a real accelerometer, running TensorFlow Lite Micro."*

## Video (3:00)

| Time | Show on screen | Say |
|---|---|---|
| 0:00-0:20 | A building, then the two ESP32 boards on the desk | Buildings get shaken and damaged, and nobody notices until it is serious. Sending raw vibration to the cloud all day costs about 8.6 MB per hour per pair of sensors and stops when the internet does. |
| 0:20-0:45 | Block diagram (slide 2) | So the decision happens on the sensor: 100 Hz accelerometer, 1.28 s windows, 20 features, a tiny int8 autoencoder, and only a 56-byte summary is sent over ESP-NOW to the master. |
| 0:45-1:15 | Notebook: model summary, conversion table | The model is an autoencoder trained only on healthy vibration: 574 parameters. I converted it to float32, dynamic-range and two full int8 versions. The deployed one uses one weight scale per layer: 3.6 KB, within 0.006 of float32's recall, and the only int8 form this TensorFlow Lite Micro runs correctly. |
| 1:15-1:45 | Confusion matrix, threshold sweep | Evaluated on 60 new simulated buildings: impacts and frequency shifts are caught; a 3x building-wide shake is the autoencoder's blind spot, so the system ORs it with a simple amplitude rule. The noise gate keeps false flags low. |
| 1:45-2:30 | Serial monitor: `tflm: ok ... used=... B`, `T,` lines; tap the desk; the master's blue LED goes solid | On the ESP32, TensorFlow Lite Micro runs the same .tflite file: one FullyConnected op, 1 KB of an 8 KB arena, about 270 microseconds per window. I tap the sensor: the ratio jumps, the master says LOCAL, the LED goes solid. Stop tapping: back to normal. |
| 2:30-3:00 | Slide 5 | Limits: simulated training data and one sensor so far. Next: a 3-storey model and real labelled data. Edge AI keeps the building's safety decision local, private and cheap. |

## Live demo (about 2 minutes of the 5)

1. Both boards powered: S1 runs `slave1_tflm`, M runs `master_proto_1s`. Serial monitor open on S1 (or on M).
2. Point at the boot line `tflm: ok model=3576 B arena=8192 B used=1012 B ops=FULLY_CONNECTED`.
3. Wait for commissioning (about 28 s, master prints AMBIENT). Blue LED: short pulses.
4. Tap the desk next to the sensor for 5 s: `T,` lines show the AE ratio jump; master prints LOCAL slave 1; blue LED solid
   (red LED on D26 too, if wired).
5. Stop: back to AMBIENT, LED pulses again. Point at the `T,` lines: invoke about 270 µs, arena 1,012 B. The `mismatches` column grows by about 2 per window: TFLite Micro rounds twice where TFLite 2.21 rounds once (explained in section d of the notebook), and detection is unchanged.

Backup if a board fails: the recorded video plus the captured logs in `tinyml_course/evidence/`.

## Viva: likely questions

- **Why one weight scale per layer, not per channel?** TensorFlow 2.21 quantises dense layers per channel by default. On the
  board the TFLite Micro self-test gave 1,262 of 1,280 wrong outputs, because this TFLite Micro release's FULLY_CONNECTED
  kernel applies one multiplier per layer. I re-converted with one scale per layer: validation recall 0.603 against 0.600,
  and the file is 1 KB smaller.
- **Why do 134 outputs still differ from TFLite?** TFLite 2.21 requantises with single rounding, the CMSIS-NN kernel in this
  TFLite Micro with double rounding. `cmsis_rounding_check.py` reproduces the board's 134 exactly, and test recall with the
  board's arithmetic is 0.590 against 0.592: the decision is unchanged.

- *Why an autoencoder and not a classifier?* No labelled faults exist for a real building; it learns healthy only.
- *Why int8?* Integer-only arithmetic on the ESP32, 942 B of weights, recall unchanged within noise.
- *Why is the threshold a ratio?* Each node learns its own normal level in the first 20 windows, so one model fits every floor and sensor.
- *Costliest error?* A missed building-wide shake or stiffness change; the amplitude rule covers the autoencoder's blind spot.
- *Responsible AI:* simulated training data is stated openly; the system alerts and never acts on the building; only
  summaries leave the site (privacy); false alarms are budgeted so people keep trusting it.
- *Next step:* a 3-storey model with two sensors and labelled real data.
