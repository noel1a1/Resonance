# Prompt for a new Claude chat: animated 3-minute project video

Copy everything below the line into a new chat. Before you send it, record your two clips (see "Filming your two clips" at the end of this file).

---

Build me a 3-minute animated explainer video for my university TinyML project, as ONE self-contained HTML file (an artifact I can open in a browser). I will play it full screen and screen-record it to make the final video. Two scenes must play my own phone recordings, which I will load into the page with file pickers.

## Technical requirements

- One HTML file with inline CSS and JavaScript; no build step, no external libraries except Google Fonts (Space Grotesk for headings, Inter for text).
- A fixed 1920×1080 stage, scaled to fit the window with letterboxing, so a full-screen recording is exactly 16:9.
- A start screen with two file pickers: "Clip A: tapping near the sensor node" and "Clip B: master response". Load each chosen file with `URL.createObjectURL` into a `<video>` element (muted, playsinline). Also a "Start" button, and a checkbox "show captions".
- After Start: hide every control and the cursor, then play the 8 scenes below on a fixed timeline totalling 180 s. Press Space to pause or resume, and the arrow keys to jump between scenes (for rehearsal). Show no controls during playback.
- In scenes that use a clip: play the clip from its start, fitted inside a rounded frame (`object-fit: contain`), and hold its last frame if it is shorter than its slot. If no clip was loaded, show a grey placeholder box saying "Clip A" or "Clip B", so the timing still works.
- Captions (optional, from the checkbox): the narration line for the current scene, in a bar at the bottom of the frame.
- Animations: CSS transitions or `requestAnimationFrame` only. Use smooth fades, slides and count-ups. No flashing, and nothing that moves faster than the reader can follow.
- Look:
  - colours: dark navy `#14213D`, light `#F7F6F2`, amber accent `#F2A65A` (on dark) and `#B4530F` (on light), body text `#4A5568`;
  - one strong accent per scene;
  - big, readable text: at least 32 px on the 1920 stage, headings at 64–96 px.
- Accuracy: use ONLY the numbers given below. Do not invent statistics, and do not round them differently.

## Project facts (the only numbers to use)

- Title: **Resonance: on-device anomaly detection for building health**. Student: NOEL LALICHAN, 2548537. Course: TinyML (MAI524B-5), TinyThink Sprint.
- SDG 11 Sustainable Cities and Communities (also SDG 9).
- Problem: buildings get shaken by impacts, traffic and earthquakes, and damage can stay hidden until it is serious. Continuous expert monitoring is unaffordable for ordinary buildings.
- Edge constraint: bandwidth and energy. Raw vibration from two floors is about 8.6 MB per hour. Each sensor node sends one 56-byte summary every 1.4 s instead.
- Hardware: two ESP32 boards (ESP-WROOM-32). Sensor node S1 has an MPU6500 accelerometer sampled at 100 Hz. Master M receives reports over ESP-NOW (wireless) and drives an LED.
- Data: simulated 10-storey buildings from the project's own simulator. Split by building, never by window: 400 train, 100 validation, 60 test buildings (the test buildings were never seen before). Trained on healthy vibration only.
- Features: 1.28 s windows (128 samples). One DFT gives 16 log band powers, plus standard deviation and kurtosis of the vertical and gyro axes: 20 numbers. Each node normalises with its own first 20 windows.
- Model: dense autoencoder 20-12-2-12-20, ReLU, **574 parameters**. Anomaly score = reconstruction error ÷ the node's normal error ("ratio"). Alert when **ratio ≥ 6**.
- TFLite versions (test block, 60 buildings):

  | Version | Size (KB) | Mean recall |
  | --- | --- | --- |
  | float32 | 4.70 | 0.596 |
  | dynamic-range int8 | 4.70 | 0.596 |
  | full int8, per-channel scales | 4.57 | 0.590 |
  | full int8, one scale per layer (deployed) | 3.58 | 0.590 on the ESP32 |

- Evaluation (deployed model, ESP32 arithmetic):
  - impact windows caught 92.6 %; sparse single impact 76.1 %; frequency shift 55.7 %; 3x building-wide shaking 8.3 %;
  - healthy windows wrongly flagged 0.2 %; anomaly precision 0.979.
  - Costliest error: a missed frequency shift (early sign of damage).
  - 3x building-wide shaking is the autoencoder's blind spot; the system adds a simple amplitude rule for it.
- On the ESP32 with TensorFlow Lite Micro:
  - model 3,576 bytes;
  - tensor arena 1,012 B used of 8 KB;
  - one op (FULLY_CONNECTED);
  - inference 273 µs per window live (67 µs in the self-test).
- Fixed during deployment: TensorFlow's default per-channel weight scales gave wrong outputs on this TFLite Micro version (1,262 of 1,280 wrong), so the model was re-converted with one scale per layer. Recall was unchanged.
- Live run (real sensor, desk tapped twice): the ratio per 1.28 s window, windows 20 to 69 in order:
  `[0.920,0.370,0.491,0.642,0.920,1.263,0.886,0.902,1.022,0.841,0.693,4227.863,3514.115,941.936,3557.070,4916.735,4425.730,33.742,0.491,0.551,0.745,0.359,0.906,0.835,0.604,0.800,1.439,0.690,1.073,1196.009,2416.342,11200.675,3264.024,6540.422,6135.073,1.049,1.384,0.473,0.611,0.780,0.631,0.744,0.584,0.882,2.210,0.530,0.261,0.744,0.886,1.897]`
  - Still windows stayed at most 2.21. Every tapping window was flagged (34 to 11,201).
- Limitations: trained on simulated data; tested on a desk with one sensor node so far.
- Responsible AI: simulated data stated up front; alerts are advisory, a person decides; only summaries leave the sensor, no raw data stored.
- Next step: two nodes on a small 3-storey model structure, record real labelled data, re-set the threshold.
- Acknowledgement: builds on the Resonance team repository (with R. Manoj); an AI coding assistant was used.

## Storyboard (180 s)

| # | Time | On screen | Narration (I will speak this while recording) |
| --- | --- | --- | --- |
| 1 | 0:00–0:15 | Navy background. Title and subtitle fade in, then my name and register number. Small line at the bottom: "Trained on simulated buildings · deployed on a real ESP32 with a live accelerometer". | "This is Resonance: a TinyML system that listens to a building's vibration and spots damage on the sensor itself. The model is trained on simulated buildings, and deployed on a real ESP32 with a live accelerometer." |
| 2 | 0:15–0:35 | A simple outlined building; a pulse runs through it, then a crack appears. "SDG 11" badge. Two bars animate: "raw stream 8.6 MB/h" (long) vs "56-byte summary every 1.4 s" (tiny). | "Impacts, traffic and earthquakes can leave hidden damage. Sending raw vibration to the cloud costs about 8.6 megabytes an hour and fails when the internet does. So the decision happens on the chip, and only a 56-byte summary is sent." |
| 3 | 0:35–1:00 | The 6-stage workflow builds left to right: Data → Pre-process → Model → Optimise → Deploy → Act, each box with its one-line detail. Then the split: 400 / 100 / 60 buildings, labelled "split by building: no leakage". | "Data comes from a building simulator, split by building so no test building is ever seen in training. Each 1.28-second window becomes 20 features. A tiny model scores it, it is shrunk to int8, deployed on the ESP32, and an alert goes to the master." |
| 4 | 1:00–1:25 | Autoencoder diagram 20 → 12 → 2 → 12 → 20, with "574 parameters" counting up. Two example inputs: a healthy one is reconstructed almost perfectly ("ratio ≈ 1"); an impact is not ("ratio ≫ 6", amber). | "The model is an autoencoder with 574 parameters, trained only on healthy vibration. It rebuilds normal windows well; anything unusual rebuilds badly. Its error, divided by the node's normal error, is the ratio. Six or more raises an alert." |
| 5 | 1:25–1:50 | The four TFLite versions as horizontal size bars (4.70, 4.70, 4.57, 3.58 KB), each with its recall beside it. The deployed bar is highlighted amber. Then a short note: "per-channel scales → wrong outputs on TFLite Micro → one scale per layer". | "I converted it four ways. Dynamic range gains nothing for a model this small. Full int8 with one weight scale per layer is the smallest, integer-only, and its recall on the ESP32 is 0.590, against 0.596 for float32. TensorFlow's default per-channel version gave wrong answers on the board, which is why I re-converted it." |
| 6 | 1:50–2:10 | Per-class recall bars: impact 92.6, sparse 76.1, shift 55.7, 3x 8.3 %, and "healthy flagged 0.2 %". The shift bar is outlined amber with the label "costliest error: a missed shift". The 3x bar gets the note "blind spot → amplitude rule". | "On 60 unseen buildings it catches 92.6 percent of impacts and flags only 0.2 percent of normal windows. The costliest error is a missed frequency shift, an early sign of damage. Building-wide shaking is its blind spot, so an amplitude rule covers it." |
| 7 | 2:10–2:42 | **Live demo.** Left two-thirds: **Clip A** (me tapping near S1). Right third: a live chart of the logged ratio values above, drawn window by window on a log scale, with a dashed threshold line at 6; points above it turn amber. Small chips at the top: "TFLite Micro · 273 µs · arena 1,012 B". At 2:30 the left panel cross-fades to **Clip B** (master response), with a label "Master: LOCAL · LED solid". | "Here it is live. S1 runs the model through TensorFlow Lite Micro in 273 microseconds per window, using one kilobyte of memory. While the desk is still the ratio stays near one. I tap beside the sensor: it jumps into the thousands, and the master switches to LOCAL and lights its LED. When I stop, it returns to normal." |
| 8 | 2:42–3:00 | Three short cards: "Limits", "Responsible AI", "Next step". Then a closing frame: the title again, SDG 11, and the acknowledgement line in small text. | "It is trained on simulated data and tested on a desk so far. Alerts are advisory, and no raw data leaves the sensor. Next, I will mount two nodes on a small model structure and record real data. Resonance: building safety decided locally, privately and cheaply." |

## Clip slots

- **Clip A**, scene 7, from 2:10 to 2:30 (20 s slot): me tapping near the S1 sensor node.
- **Clip B**, scene 7, from 2:30 to 2:42 (12 s slot): the master board's LED lighting up and its serial output showing LOCAL.
- The ratio chart in scene 7 is driven by the logged data above, not by the video. Animate its 50 points over the 32 s of the scene.

## Please also give me

- A short checklist for recording it on Windows: full screen (F11), then Win + Alt + R (Xbox Game Bar) or OBS at 1920×1080, 30 fps.
- A note on how to rehearse with the arrow keys, then record in one take while reading the narration.

---

## Filming your two clips (do this first)

- **Clip A, about 20 s:**
  - Phone in landscape, steady (lean it on something).
  - Frame S1 on the breadboard, with your hand in the picture.
  - Keep still for 3 s, tap the desk next to the sensor for about 5 s, stop, then tap again.
  - If you can, also show the laptop with the serial monitor in the background.
- **Clip B, about 12 s:**
  - Frame master M close enough to see the blue LED (and the red LED on D26, if wired).
  - Record it going solid while someone taps, and going back to pulsing when they stop.
  - A second option is a screen recording of M's serial output showing `LOCAL`.
- Keep each clip under 50 MB (phone at 1080p is fine). Save them as `clipA.mp4` and `clipB.mp4`.
- Wait about 30 s after powering up before tapping, so the boards finish learning "normal" (AMBIENT on the master).
