# Resonance: on-device anomaly detection for building health

TinyML (MAI524B-5), TinyThink Sprint. **NOEL LALICHAN, 2548537.**
SDG 11 Sustainable Cities and Communities.

An ESP32 with an accelerometer runs a 574-parameter int8 autoencoder through TensorFlow Lite Micro. It flags unusual building vibration on the chip and sends only a 56-byte summary every 1.4 s, instead of about 8.6 MB of raw vibration per hour. A second ESP32 receives the reports over ESP-NOW and lights an LED when an event is detected.

**Data statement:** the model was trained and tested on **simulated** 10-storey buildings from the project's own simulator. The deployment is **real**: an ESP32 DevKit (ESP-WROOM-32) with an MPU6500 accelerometer, running on live sensor data.

**Acknowledgement:** this builds on the Resonance team repository (with R. Manoj). An AI coding assistant was used during development. TensorFlow 2.21, TensorFlow Lite Micro (Chirale_TensorFLowLite 2.0), the electroniccats MPU6050 library and PlatformIO are used under their open-source licences.

## Submission files

| Required | File |
| --- | --- |
| Notebook with outputs | [`tinyml_course/DEMO and PPT/resonance_tinyml.ipynb`](tinyml_course/DEMO%20and%20PPT/resonance_tinyml.ipynb) |
| Deployed model | [`models/tinyml/ae_int8.tflite`](models/tinyml/ae_int8.tflite) (3,576 bytes, full int8, one weight scale per layer) |
| Slides | [`tinyml_course/DEMO and PPT/Resonance TinyML for building health.pptx`](tinyml_course/DEMO%20and%20PPT/) |
| Video | [`tinyml_course/DEMO and PPT/Demo.mp4`](tinyml_course/DEMO%20and%20PPT/) |
| Code | `firmware/esp32/` (ESP32 firmware), `models/training/` and `data/generator/` (training and data), `tinyml_course/` (course scripts) |

## How the system works

```
Simulated buildings  ->  1.28 s windows  ->  20 features  ->  autoencoder 20-12-2-12-20  ->  int8 .tflite  ->  ESP32 + TFLite Micro  ->  ratio >= 6: ESP-NOW alert, master LED
(400 / 100 / 60 split      (100 Hz)          (DFT band powers,    (574 parameters,             (3.58 KB)         (1,012 B arena,
 by building)                                  std, kurtosis)      healthy data only)                            273 us per inference)
```

- **Problem:** impacts, traffic and earthquakes can leave hidden damage in ordinary buildings that cannot afford expert monitoring.
- **Edge constraint:** bandwidth. The decision is made on the sensor node; only a summary leaves it.
- **Data:** split by building (simulator seed), never by window, so no test building is seen in training. Classes: healthy, broadband noise, impact, sparse impact, frequency shift, 3x building-wide shaking.
- **Model:** a dense autoencoder trained only on healthy vibration. The score is the reconstruction error divided by the node's normal error (the "ratio"). An alert is raised at ratio 6 or more.

## Where each part of the question is answered

| Part | Notebook section | Main files |
| --- | --- | --- |
| (a) Problem and workflow | (a) | `models/training/ae_final.py` (training), `data/generator/building_sim.py` (data) |
| (b) TFLite optimisation | (b) | `tinyml_course/models/` (float32, dynamic-range, int8 per-channel, int8 per-layer) |
| (c) Evaluation | (c) | `tinyml_course/confusion_matrix.png`, `tinyml_course/threshold_sweep.png` |
| (d) ESP32 deployment | (d) | `firmware/esp32/include/ae_tflm.h` (TFLite Micro set-up), `tinyml_course/evidence/*.log` (board logs), `tinyml_course/cmsis_rounding_check.py` |
| (e) Demo, video, viva | (e) | `tinyml_course/video_and_demo_script.md`, `tinyml_course/evaluation_day_prep.md` |

## Results

### TFLite versions (test block, 60 unseen buildings)

| Version | Size (KB) | Mean recall | Latency |
| --- | --- | --- | --- |
| float32 | 4.70 | 0.596 | 2.5 µs (PC) |
| dynamic-range int8 | 4.70 | 0.596 | 2.5 µs (PC) |
| full int8, per-channel | 4.57 | 0.590 | 2.8 µs (PC) |
| **full int8, per-layer (deployed)** | **3.58** | 0.590 on the ESP32 | **273 µs on the ESP32** |

### Evaluation (deployed model, ESP32 arithmetic)

| True class | Judged normal | Judged anomaly | Rate |
| --- | --- | --- | --- |
| healthy | 59,885 | 115 | 99.8 % correctly normal |
| broadband noise | 50,643 | 9,357 | 84.4 % correctly normal |
| impact | 239 | 2,981 | 92.6 % caught |
| sparse impact | 44 | 140 | 76.1 % caught |
| frequency shift | 1,596 | 2,004 | 55.7 % caught |
| 3x shaking | 3,300 | 300 | 8.3 % caught |

- The costliest error is a missed frequency shift, an early sign of damage.
- Plain accuracy (88.8 %) hides the missed anomalies, so recall is reported per class.
- 3x shaking is the autoencoder's blind spot; an amplitude rule on the master covers it.

### Measured on the ESP32

| Measurement | Result |
| --- | --- |
| Inference (TFLite Micro) | 67 µs self-test, 273 µs live (max 563 µs) |
| Tensor arena | 1,012 B used of 8,192 B |
| Op resolver | `MicroMutableOpResolver<1>` with FULLY_CONNECTED only |
| Input quantisation | q = round(z / 0.1468) − 57 |
| Live run | 70 windows; every tapping window flagged (ratio 34 to 11,201); still windows at most 2.21 |

**Fixed during deployment:** the default per-channel int8 model gave 1,262 of 1,280 wrong outputs on this TFLite Micro version, whose FULLY_CONNECTED kernel supports one scale per layer. The model was re-converted with one scale per layer. The remaining 134 small differences come from the kernel's double rounding; `tinyml_course/cmsis_rounding_check.py` reproduces them exactly, and recall is unchanged.

## Running the firmware

One PlatformIO project builds every board. The environment in `firmware/esp32/platformio.ini` chooses the role.

| Board | Environment | What it does |
| --- | --- | --- |
| Sensor node S1 | `slave1_tflm` | reads the accelerometer at 100 Hz, runs the model through TensorFlow Lite Micro every 1.28 s window, sends a report over ESP-NOW |
| Master M | `master_proto_1s` | receives the reports, decides AMBIENT / LOCAL, lights the LED |
| Self-test | `selftest_tflm` | checks TFLite Micro on 64 reference vectors and measures latency |

Build and upload (hold BOOT, tap EN, keep holding BOOT during the upload):

```
cd firmware/esp32
pio run -e slave1_tflm -t upload
pio run -e master_proto_1s -t upload
```

Wiring: MPU module VCC to 3V3, GND to GND, SCL to GPIO 22, SDA to GPIO 21. Leave the boards still for about 30 s after power-up while they learn "normal".

## Re-running the notebook

```
pip install -r requirements-tinyml.txt jupyter scikit-learn
python tinyml_course/make_test_block.py
python tinyml_course/build_notebook.py
```

The data are simulated on first use and cached in `.cache/`, which takes a few minutes. The feature code is the firmware's own C code, so a 64-bit gcc must be on the PATH.

## Limitations and next step

- Trained on simulated data; tested on a desk with one sensor node so far.
- Alerts are advisory: a person decides. Only summaries leave the sensor; no raw data is stored. Not a certified safety device.
- **Next step:** two nodes on a small 3-storey model structure, record real labelled data and re-set the threshold.

The full building-monitoring system this project grew from (two sensor nodes, master fusion, MQTT dashboard) is described in [RESONANCE_SYSTEM.md](RESONANCE_SYSTEM.md) and [PROJECT_GUIDE.md](PROJECT_GUIDE.md).
