# Evaluation day: Resonance (TinyML MAI524B-5, TinyThink Sprint)

Your slot is about 10 minutes: **video 3 min**, then **live demo and presentation 5 min**, then **viva 2 min**. Each part (a) to (e) is worth 6 marks. The examiners score against the rubric's "Excellent" column, quoted under each part below.

## 1. The cover form on the question paper

| Field | Write |
| --- | --- |
| Student Name | NOEL LALICHAN |
| Register No | 2548537 |
| Allotted Project Title | Resonance: on-device anomaly detection for building health *(must match your TinyThink Sprint list entry; your sheet row says ForestEar, so get the change approved first)* |
| SDG addressed | SDG 11 Sustainable Cities and Communities |
| Dataset / Source | Simulated 10-storey building vibration (project's own simulator) + live MPU6500 sensor data |

## 2. Before your slot

**Submit on the platform before the slot:**
- the notebook with outputs;
- `ae_int8.tflite`;
- the code;
- the video;
- the slides.

Everything except the video and slides is in `tinyml_course/submission/`.

**Bring:**
- S1 on the breadboard (header soldered);
- M;
- both USB cables;
- the laptop with the serial monitor ready;
- the video file and the slides, on the laptop and also on a USB stick;
- a phone with the backup demo clip.

**Night before:**
1. Power both boards and run the full demo once. Check that the master prints AMBIENT, then LOCAL when you tap, and that the blue LED goes solid.
2. Charge the laptop. Close every other serial monitor (only one program can open COM3).
3. Keep a screenshot of a good serial run, `tinyml_course/evidence/slave1_tflm_live.log`, as a backup.

**When you walk in:**
- Plug in both boards **while the video plays**. They need about 30 s of stillness to learn "normal", and the 3-minute video covers that. Don't touch the table during it.
- Open the serial monitor on S1 (data cable) at 115200 baud.

## 3. The 5 minutes: presentation and live demo

Say the first line exactly. The question paper requires it to be stated at the start.

| Time | Slide | Say (in your own words) | Rubric "Excellent" this earns |
| --- | --- | --- | --- |
| 0:00–0:40 | 1 Problem | "This model was trained on simulated buildings; the deployment is real, on an ESP32 with a live accelerometer. Buildings get damaged by impacts and shaking, and nobody notices until it is serious. It serves SDG 11. The constraint is bandwidth: raw vibration is 8.6 MB an hour, so the ESP32 decides and sends only 56 bytes every 1.4 s." | clear SDG problem, strong edge justification |
| 0:40–1:25 | 2 Workflow | "Six stages, from simulator data to an alert. I split by building, 400 / 100 / 60, so no test building is seen in training. Each 1.28 s window becomes 20 features. The model is a 20-12-2-12-20 autoencoder with 574 parameters, trained only on healthy data, because no labelled faults exist for a real building." | complete leak-free workflow, well-reasoned tiny model |
| 1:25–2:10 | 3 TFLite | "I converted it four ways. Dynamic range gains nothing here: TFLite skips tensors under 1,024 elements. I deploy full int8 with one weight scale per layer: 3.58 KB, recall 0.590 on the board against 0.596 for float32. The per-channel version broke on TFLite Micro." | multiple versions benchmarked, well-justified choice |
| 2:10–2:55 | 4 Evaluation | "On 60 unseen buildings: 92.6 % of impacts caught, 0.2 % false flags. The costliest error is a missed frequency shift, an early sign of damage. Accuracy would read 88.8 % while half the anomalies are missed, so I report recall per class. Hard cases: a noise gate for quiet windows, 2-of-3 smoothing for broadband noise, and an amplitude rule for building-wide shaking." | confusion matrix, costliest error, hard cases handled |
| 2:55–4:30 | 5 Deployment + **live demo** | Point at S1's boot line `tflm: ok model=3576 B arena=8192 B used=1012 B ops=FULLY_CONNECTED`. "TensorFlow Lite Micro, one FullyConnected op in the resolver, 1 KB of an 8 KB arena, 273 µs per window." **Tap beside the sensor for 5 s:** the ratio jumps into the thousands, the master shows LOCAL, its blue LED goes solid. **Stop:** back to AMBIENT. | runs in real time on ESP32 with live sensor input; smooth live demo |
| 4:30–5:00 | 5 (right side) | "One failure I fixed: TensorFlow's per-channel scales gave 1,262 wrong outputs on this TFLite Micro, so I re-converted per layer. Limits: simulated training data, one node on a desk. Next: two nodes on a small model structure with real data." | memory and quantisation handled; failures fixed |

**If the demo fails:**
1. If the sensor isn't found (`mpu fail`), press the module and tap EN once. Say: "The header contact is the known weak point; it is the one thing I'd harden next."
2. If that doesn't work within 20 s, show the phone clip and the saved log. Say: "This is the same build recorded yesterday: every tap window flagged, no false alarms in 50 still windows."

Never let the demo eat the 5 minutes.

## 4. The 2-minute viva: short answers

Answer in one or two sentences, then stop.

| Likely question | Answer |
| --- | --- |
| Why an autoencoder, not a classifier? | Real buildings have no labelled damage data. An autoencoder learns only "healthy" and flags anything it can't rebuild. |
| Why 574 parameters / a bottleneck of 2? | On validation, 8-3-8, 12-2-12 and 12-4-12 scored the same within noise, and bigger models generalised worse. So I took the small one. |
| How did you avoid leakage? | Split by building (simulator seed), never by window. The 60 test buildings come from a seed block never used before. |
| Why int8? | Integer-only maths on the ESP32, weights 4x smaller (2,296 B → 574 B), recall drops only 0.006. |
| Why is dynamic-range the same size as float32? | TFLite only quantises weight tensors with 1,024+ elements; my largest has 240. |
| Why one weight scale per layer? | This TFLite Micro's FULLY_CONNECTED kernel applies one multiplier per layer. With per-channel scales the board gave 1,262 of 1,280 wrong outputs. Per-layer was just as accurate. |
| Why do 134 outputs still differ from TFLite? | TFLite 2.21 rounds once, the CMSIS-NN kernel in TFLite Micro rounds twice. I reproduced the board's 134 exactly on the laptop, and recall is unchanged (0.590). |
| What is the tensor arena? | Scratch memory for TFLite Micro's tensors: 8 KB reserved, 1,012 B actually used. |
| How is the input quantised? | On the chip: q = round(z ÷ 0.1468) − 57, clamped to int8. Output: (y + 94) × 0.1002, then mean squared error and the ratio. |
| Latency? | 273 µs per inference live, 67 µs in the self-test. The whole per-window pipeline takes 2.9 ms against a 45 ms budget. |
| Costliest error? | A missed frequency shift: a stiffness change is the early sign of damage. False alarms cost trust, so the threshold is set by a false-alarm budget. |
| What does the model miss? | 3x building-wide shaking (8.3 %): it learned that level changes are normal. An amplitude rule catches those. |
| Is simulated data a problem? | Yes, it's the main limitation. The threshold and noise gate must be re-measured on a real structure; that's my next step. |
| Responsible AI? | Simulated data stated up front; alerts are advisory and a person decides; only a 56-byte summary leaves the sensor, no raw data stored; not a certified safety device. |
| What did you reuse? | The team repository (acknowledged), TensorFlow, TFLite Micro and the MPU6050 library under their licences; an AI coding assistant was used. |
| Next step? | Two nodes on a small 3-storey aluminium-and-plywood model, record labelled real data (still, fan, tapping, a loosened column), and re-set the threshold. |

## 5. Numbers to know by heart

- 574 parameters
- 3.58 KB model
- 1,012 B arena
- 273 µs per inference
- ratio threshold 6
- 92.6 % impacts caught
- 0.2 % false flags
- recall 0.590 (board) vs 0.596 (float32)
- 400 / 100 / 60 buildings
- 56 bytes every 1.4 s vs 8.6 MB/h
