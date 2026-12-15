"""Builds tinyml_course/resonance_tinyml.ipynb (cells below), to be executed with nbconvert in .venv-tinyml."""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# Resonance: on-device anomaly detection for building health (TinyML, ESP32)

**Course:** TinyML (MAI524B-5), TinyThink Sprint. **SDG 11** (Sustainable cities: safe, resilient buildings) and **SDG 9** (resilient infrastructure).

This notebook covers the TinyML part of the project end to end, in the order of the question paper:
(a) problem and workflow, (b) TensorFlow Lite conversion and benchmarking, (c) evaluation beyond accuracy,
(d) deployment evidence from the ESP32, (e) summary.

**Data statement.** Training, validation and test data come from the project's building simulator
(`data/generator/building_sim.py`). The deployment section uses a real ESP32 with a real MPU6500 accelerometer.

**Acknowledgement.** This builds on the Resonance team repository (with R. Manoj). An AI coding assistant was used during development.
""")

code(r"""
import os, sys, json, time, hashlib
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

ROOT = Path.cwd().resolve()
while not (ROOT / "models" / "training").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "models" / "training"))
import ae_train as T                       # data loading, input design, per-node normaliser (shared with training)
from ae_final import quant_np              # TFLite reference input quantiser (round half away from zero)

TINY = ROOT / "models" / "tinyml"
OUTD = ROOT / "tinyml_course" / "models"
OUTD.mkdir(parents=True, exist_ok=True)
print("TensorFlow", tf.__version__, "| numpy", np.__version__)
""")

md(r"""
## (a) Problem framing and TinyML workflow

**Problem.** Buildings are shaken by impacts, traffic and earthquakes and can be damaged without anyone noticing.
**Target user:** the building owner or maintenance engineer, who needs an alert, not a data stream.
**Edge constraint that matters most: bandwidth (and with it energy).** Raw 6-axis vibration from two floors is about
8.6 MB per hour; each node instead sends a 56-byte summary every 1.4 s, and the alerts still work when the internet is down.

**Workflow:** accelerometer (100 Hz) -> 128-sample windows (1.28 s) -> on-chip features (DFT -> 16 log band powers,
std, kurtosis) -> per-node normalisation learned in the first 20 windows -> int8 autoencoder -> reconstruction-error
ratio -> threshold -> ESP-NOW report -> master decides LOCAL / BUILDING / AMBIENT -> LED, buzzer, MQTT dashboard.

**Why an autoencoder?** No labelled faults exist for a real building. An autoencoder trained only on healthy vibration
reconstructs normal windows well and unusual ones badly, so its error is an anomaly score that needs no fault examples.
""")

code(r"""
# Splits are by BUILDING (seed), never by window: windows of one building are near duplicates, so a window-level split would leak.
tr, va = T.load("train"), T.load("val")
te = dict(np.load(ROOT / ".cache" / "ae_data" / "test_block_7300000_60.npz"))
blocks = {"train": (6_300_000, 400), "validation": (6_300_400, 100), "test": (7_300_000, 60)}
for name, (a, n) in blocks.items():
    print(f"{name:10s} seeds {a:,} - {a + n - 1:,}  ({n} buildings x 10 floors)")
assert len(set(range(6_300_000, 6_300_500)) & set(range(7_300_000, 7_300_060))) == 0
print("train arrays:", {k: v.shape for k, v in tr.items()})
print("test anomaly arrays:", {k: v.shape for k, v in te.items() if not k.endswith('_mask') and k not in ('seeds',)})
""")

md(r"""
**Classes and windows.** Training uses **healthy windows only** (`comm` = 20 commissioning windows per node, `hl` = 100
ambient windows at level 0.5-1.5x, `bb` = 100 broadband windows). Validation and test add four anomaly kinds on floors 5
and 10: dense **impacts**, a **sparse** single impact, a **frequency shift** (the building's stiffness changes) and
**3x building-wide** shaking. Validation was used to pick the input design and size; the test block is new and touched once here.

Each window gives 20 inputs computed by the node's own C code: 16 log band powers of `az`, `az_std`, `az_kurt`, `gx_std`, `gx_kurt`.
""")

code(r"""
design = json.loads((TINY / "ae_norm.json").read_text())
floor = np.array(design["floor"], np.float32)
def z_of(D, key):
    # per-node normalisation, exactly as on the device: median / (1.4826 * MAD) of that node's 20 commissioning windows
    med, sc = T.node_stats(T.make_input(D["comm"], "A"), floor)
    return T.normalise(T.make_input(D[key], "A"), med, sc)
ztr = np.concatenate([z_of(tr, k).reshape(-1, 20) for k in ("comm", "hl", "bb")])
print("training windows:", len(ztr))

model = tf.keras.models.load_model(TINY / "ae_float.keras")
model.summary()
print("parameters:", model.count_params())
""")

md(r"""
**Architecture 20-12-2-12-20 (dense, ReLU), 574 parameters.** Reasons:
- *Dense layers only:* the input is already a 20-number feature vector, so convolution would add cost and nothing else; dense int8 layers are one op type (`FULLY_CONNECTED`).
- *Bottleneck of 2:* forces the network to learn only the main healthy patterns. On validation, 8-3-8, 12-2-12 and 12-4-12 were within seed noise (mean recall 0.58-0.63); larger ones (16-6-16, 24-8-24) generalised worse (0.47-0.49); 12-2-12 had the best two-seed mean.
- *Input design A (raw features):* a shape-only design (band powers minus their mean) lost most of the frequency-shift sensitivity.
- *Size:* 574 int8 weights fit in under 1 KB, far below the 100 KB budget, and need 528 multiply-accumulates per window.

Training (`models/training/ae_final.py`): Adam, mean squared error, 30 epochs, healthy data only, seed 0.
""")

md(r"""
## (b) TensorFlow Lite conversion and benchmarking

Three versions of the same trained model:
1. **float32** TFLite (no optimisation)
2. **dynamic-range int8** (weights int8, activations float)
3. **full int8, per-channel weight scales** (TensorFlow 2.21's default for dense layers), 3,000-window representative dataset
4. **full int8, one weight scale per layer** (per-tensor), same representative dataset: this is the deployed `ae_int8.tflite`

Versions 3 and 4 differ only in how the weights are scaled. Version 3 was deployed first; it gave wrong outputs under
TensorFlow Lite Micro on the ESP32 (section d), so version 4 replaced it.
""")

code(r"""
def convert(kind):
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    if kind != "float32":
        c.optimizations = [tf.lite.Optimize.DEFAULT]
    if kind.startswith("int8"):
        rng = np.random.default_rng(1)
        rep = ztr[rng.choice(len(ztr), 3000, replace=False)]
        c.representative_dataset = lambda: ([r[None].astype(np.float32)] for r in rep)
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        c.inference_input_type = tf.int8
        c.inference_output_type = tf.int8
    if kind == "int8":
        # one weight scale per dense layer: the ESP32's TFLite Micro FULLY_CONNECTED kernel supports only this (section d)
        c._experimental_disable_per_channel_quantization_for_dense_layers = True
    return c.convert()

paths = {}
for kind in ("float32", "dynamic", "int8_per_channel", "int8"):
    blob = convert(kind)
    p = OUTD / f"ae_{kind}.tflite"
    p.write_bytes(blob)
    paths[kind] = p
deployed = (TINY / "ae_int8.tflite").read_bytes()
print("re-converted full int8 identical to the deployed model:", paths["int8"].read_bytes() == deployed)
paths["int8"] = TINY / "ae_int8.tflite"          # always benchmark the file that is actually on the ESP32
for k, p in paths.items():
    print(f"{k:8s} {p.stat().st_size / 1000:6.2f} KB  sha256 {hashlib.sha256(p.read_bytes()).hexdigest()[:12]}")
""")

code(r"""
def make_scorer(kind):
    # returns f(z (..., 20) float32) -> reconstruction MSE (...), using the TFLite reference kernels
    it = tf.lite.Interpreter(model_path=str(paths[kind]),
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    def f(z):
        flat = z.reshape(-1, 20).astype(np.float32)
        it.resize_tensor_input(i["index"], [len(flat), 20]); it.allocate_tensors()
        ii, oo = it.get_input_details()[0], it.get_output_details()[0]
        if ii["dtype"] == np.int8:
            s, zp = ii["quantization"]; it.set_tensor(ii["index"], quant_np(flat, s, zp))
        else:
            it.set_tensor(ii["index"], flat)
        it.invoke()
        y = it.get_tensor(oo["index"])
        if oo["dtype"] == np.int8:
            s, zp = oo["quantization"]; y = (y.astype(np.float32) - np.float32(zp)) * np.float32(s)
        return ((flat - y) ** 2).mean(1).reshape(z.shape[:-1])
    return f

def keras_scorer(z):
    flat = z.reshape(-1, 20)
    return ((flat - model.predict(flat, batch_size=8192, verbose=0)) ** 2).mean(1).reshape(z.shape[:-1])

scorers = {"keras float": keras_scorer, **{k: make_scorer(k) for k in paths}}

# The ESP32 runs the deployed int8 model through TensorFlow Lite Micro, whose FULLY_CONNECTED kernel (CMSIS-NN) requantises
# with DOUBLE rounding, while TFLite 2.21's reference kernels use single rounding (see section d). This scorer reproduces
# the board's integer arithmetic exactly (tinyml_course/cmsis_rounding_check.py), so the deployed behaviour is evaluated too.
sys.path.insert(0, str(ROOT / "tinyml_course"))
import cmsis_rounding_check as CR
_LT = CR.layers(paths["int8"])
_it = tf.lite.Interpreter(model_path=str(paths["int8"])); _it.allocate_tensors()
(_IS, _IZ), (_OS, _OZ) = _it.get_input_details()[0]["quantization"], _it.get_output_details()[0]["quantization"]
def esp32_scorer(z):
    flat = z.reshape(-1, 20).astype(np.float32)
    y = CR.run(_LT, quant_np(flat, _IS, _IZ), "double")
    y = (y.astype(np.float32) - np.float32(_OZ)) * np.float32(_OS)
    return ((flat - y) ** 2).mean(1).reshape(z.shape[:-1])
scorers["int8 on ESP32"] = esp32_scorer
""")

code(r"""
KINDS = [("imp", "impact"), ("sp", "sparse impact"), ("shift", "frequency shift")]
def ratios(D, score):
    # ratio = window score / median score of that node's 20 commissioning windows (what the device thresholds)
    ref = np.maximum(np.median(score(z_of(D, "comm")), axis=-1), 1e-9)[..., None]
    # healthy = normal ambient vibration (the class the threshold is set on); broadband = machinery-like 2-45 Hz ambient,
    # also healthy but a known hard case, reported as its own row
    r = {"healthy": (score(z_of(D, "hl")) / ref).ravel(), "healthy_azstd": D["hl"][..., 16].ravel(),
         "healthy broadband": (score(z_of(D, "bb")) / ref).ravel(), "healthy broadband_azstd": D["bb"][..., 16].ravel()}
    for key, name in KINDS:
        vals, stds = [], []
        for f in (5, 10):
            rr = (score(z_of(D, f"{key}{f}")) / ref)[:, f - 1]
            mk = D[f"{key}{f}_mask"]
            vals.append(rr[mk]); stds.append(D[f"{key}{f}"][:, f - 1][..., 16][mk])
        r[name], r[name + "_azstd"] = np.concatenate(vals), np.concatenate(stds)
    r["3x building-wide"] = (score(z_of(D, "x3")) / ref)[:, [4, 9]].ravel()
    r["3x building-wide_azstd"] = D["x3"][:, [4, 9]][..., 16].ravel()
    return r
ANOM = ["impact", "sparse impact", "frequency shift", "3x building-wide"]

rows = []
for name, sc in scorers.items():
    rv = ratios(va, sc)                                  # threshold fixed on VALIDATION healthy windows (0.5 % false positives)
    thr = float(np.percentile(rv["healthy"], 99.5))
    rt = ratios(te, sc)                                  # scored once on the TEST block
    rec = {a: float((rt[a] >= thr).mean()) for a in ANOM}
    fpr = float((rt["healthy"] >= thr).mean())
    rows.append((name, thr, fpr, rec, float(np.mean(list(rec.values())))))
    if name == "int8 on ESP32": test_int8 = rt        # the confusion matrix below uses what the board computes
print(f"{'version':16s} {'thr':>6s} {'test FPR':>9s} " + " ".join(f"{a[:12]:>12s}" for a in ANOM) + "   mean recall")
for name, thr, fpr, rec, m in rows:
    print(f"{name:16s} {thr:6.2f} {fpr:9.4f} " + " ".join(f"{rec[a]:12.3f}" for a in ANOM) + f"   {m:.3f}")
""")

code(r"""
# host latency per single-window invoke (batch of 1, like the device), median of 2000 runs on this PC
def host_latency(kind, n=2000):
    it = tf.lite.Interpreter(model_path=str(paths[kind]),
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    it.allocate_tensors(); i = it.get_input_details()[0]
    x = np.zeros(i["shape"], i["dtype"]); ts = []
    for _ in range(n):
        it.set_tensor(i["index"], x); t0 = time.perf_counter(); it.invoke(); ts.append(time.perf_counter() - t0)
    return 1e6 * float(np.median(ts))
lat = {k: host_latency(k) for k in paths}
print("| version | size (KB) | test mean recall | test false-positive rate | host invoke (us) |")
print("|---|---|---|---|---|")
for name, thr, fpr, rec, m in rows:
    if name not in paths: continue
    print(f"| {name} | {paths[name].stat().st_size/1000:.2f} | {m:.3f} | {fpr:.4f} | {lat[name]:.1f} |")
""")

md(r"""
**Why dynamic-range int8 is the same size as float32.** TFLite's dynamic-range quantisation only quantises weight
tensors with at least 1,024 elements; this model's largest weight matrix has 240 (20 x 12), so it stays float and gains
nothing. Full-integer quantisation with a representative dataset is the only option that actually shrinks and
integerises a model this small. Note that 3.58 KB is mostly the flatbuffer's own structure: the weights themselves are 574 bytes.
The per-channel file is about 1 KB larger because it stores 46 extra weight scales and their bias scales.

**Per-channel vs one scale per layer.** Per-channel scales are TensorFlow's default and usually a little more accurate, but here
the two int8 versions are within a few thousandths of recall of each other. Only the per-layer version runs correctly under the
ESP32's TensorFlow Lite Micro, so that is the one deployed. The row "int8 on ESP32" scores the deployed model with the board's own
integer rounding (section d).

**Choice: full int8.** It is the only version that runs with integer arithmetic only, so it suits the ESP32 and needs no
float kernels; its recall is within a few thousandths of float32 at a matched false-positive rate. On the device the
weights and quantisation tables take **942 bytes** and one window costs 528 int8 multiply-accumulates. The trade-off is a
small quantisation error (reconstruction MSE +4.2 % against float on validation), which the ratio-based threshold absorbs.
ESP32 latency is measured on the board in section (d).
""")

md(r"""
## (c) Evaluation beyond accuracy

The deployed operating point is **AE ratio >= 6 AND `az_std` >= 92.12 counts** (the noise gate: windows too quiet to be a real
event are never flagged). Below: the confusion matrix of the deployed int8 model on the **test block**, per true class.
""")

code(r"""
T_AE, GATE = 6.0, 92.12
classes = ["healthy", "healthy broadband"] + ANOM
def flagged(r, c): return (r[c] >= T_AE) & (r[c + "_azstd"] >= GATE)
cm = np.array([[int((~flagged(test_int8, c)).sum()), int(flagged(test_int8, c).sum())] for c in classes])
fig, ax = plt.subplots(figsize=(6, 4.6))
ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for i in range(len(classes)):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center", fontsize=9)
ax.set_xticks([0, 1], ["normal", "anomaly"]); ax.set_xlabel("predicted"); ax.set_yticks(range(len(classes)), classes)
ax.set_title("int8 autoencoder, test block (ratio >= 6, noise gate)"); plt.tight_layout()
plt.savefig(ROOT / "tinyml_course" / "confusion_matrix.png", dpi=150); plt.show()

tp = cm[2:, 1].sum(); fp = cm[0, 1]; fn = cm[2:, 0].sum(); tn = cm[0, 0]
print(f"anomaly precision {tp / (tp + fp):.3f}  recall {tp / (tp + fn):.3f}  healthy false-positive rate {fp / (fp + tn):.4f}")
print(f"single-window flags per hour of one healthy node: {fp / (fp + tn) * 3600 / 1.4:.2f} (one window every 1.4 s; "
      "the master then needs 2 of 3 windows, so far fewer become alerts)")
for c, row in zip(classes, cm):
    good = row[0] if c.startswith("healthy") else row[1]
    print(f"{c:18s} {'specificity' if c.startswith('healthy') else 'recall':11s} {good / row.sum():.3f}  (n={row.sum():,})")
""")

md(r"""
**Costliest error for the user: a missed event (false negative)**, above all a missed building-wide shake or a frequency
shift (stiffness loss), because that is the sign of possible damage. A false alarm costs trust: too many and the owner
ignores the system. So the threshold is set by a **false-alarm budget** and the misses are reported openly:
- the autoencoder is weak on **3x building-wide shaking** (training included 0.5-1.5x level changes, so a louder building
  still looks normal). The deployed system therefore ORs it with a simple amplitude rule (std ratio >= 3), which catches
  these events; in the project's simulation study that combination raised mean event recall from 0.622 to 0.734.
- **sparse single impacts** are short: one impact inside a 1.28 s window is often too small to cross the threshold.
""")

code(r"""
# hard cases: threshold sweep (what each ratio threshold costs) and the effect of the noise gate
ths = np.linspace(2, 12, 41)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for c in ANOM:
    ax[0].plot(ths, [((test_int8[c] >= t) & (test_int8[c + "_azstd"] >= GATE)).mean() for t in ths], label=c)
ax[0].axvline(T_AE, ls="--", c="grey"); ax[0].set_xlabel("AE ratio threshold"); ax[0].set_ylabel("recall (test)"); ax[0].legend(fontsize=8)
H = "healthy broadband"   # the hard healthy case: where the noise gate matters
fpr_gate = [((test_int8[H] >= t) & (test_int8[H + "_azstd"] >= GATE)).mean() * 3600 / 1.4 for t in ths]
fpr_nogate = [(test_int8[H] >= t).mean() * 3600 / 1.4 for t in ths]
ax[1].plot(ths, fpr_nogate, label="without noise gate"); ax[1].plot(ths, fpr_gate, label="with noise gate (deployed)")
ax[1].axvline(T_AE, ls="--", c="grey"); ax[1].set_yscale("log"); ax[1].set_xlabel("AE ratio threshold")
ax[1].set_ylabel("broadband: window flags per node-hour"); ax[1].legend(fontsize=8); plt.tight_layout()
plt.savefig(ROOT / "tinyml_course" / "threshold_sweep.png", dpi=150); plt.show()
i6 = int(np.argmin(abs(ths - T_AE)))
print(f"broadband healthy, ratio 6: {fpr_nogate[i6]:.1f} window flags per node-hour without the gate, {fpr_gate[i6]:.1f} with it")
print("class imbalance: healthy windows", len(test_int8["healthy"]) + len(test_int8[H]), "vs anomaly windows", sum(len(test_int8[c]) for c in ANOM),
      "-> accuracy would be misleading, so recall per class and false flags per hour are reported instead")
""")

md(r"""
**Hard cases, read from the test block:**
- **Class imbalance.** About 11 healthy windows for every anomaly window, so accuracy would look excellent while missing
  events. The metrics are therefore recall per anomaly kind and false flags per hour.
- **Silence / very quiet windows.** The noise gate (`az_std` >= 92.12 counts) stops the autoencoder from flagging
  windows that are too quiet to be a real event. In the project's development study it cut false event onsets from
  17.9 to 0.43 per hour.
- **Broadband ambient (machinery-like vibration) is the hardest healthy case.** About 16 % of its windows cross ratio 6,
  and the noise gate hardly helps because those windows are not quiet. Two things limit the damage on the device: the
  master needs 2 of 3 consecutive windows before it reports, and the threshold can be raised (the sweep shows the cost
  in recall). Recording real ambient data from the actual site and re-setting the threshold is the fix.
- **3x building-wide shaking** is the autoencoder's blind spot (recall 0.08): it was trained on level changes of
  0.5-1.5x, so a louder but otherwise normal building still reconstructs well. The deployed system covers it with a
  simple amplitude rule (std ratio >= 3), ORed with the autoencoder.
""")

md(r"""
## (d) Embedded deployment on the ESP32 (TensorFlow Lite Micro)

Hardware: ESP32 DevKit (ESP-WROOM-32) + MPU6500 accelerometer (sold as an MPU6050 module), I2C on GPIO 21 / 22, 100 Hz.
Firmware builds `selftest_tflm` and `slave1_tflm` (`firmware/esp32/platformio.ini`) run the deployed `ae_int8.tflite`
through **TensorFlow Lite Micro** (`include/ae_tflm.h`):
- model embedded as a C array (`tools/gen_tflm_model.py`, same SHA-256 as the file benchmarked above)
- op resolver: `MicroMutableOpResolver<1>` with `AddFullyConnected()` only (the model's single op type, checked below)
- tensor arena: 8 KB static, `arena_used_bytes()` reported by the board
- input: the window's 20 normalised features quantised on the device with the model's scale / zero point;
  output dequantised, then MSE -> ratio -> threshold -> ESP-NOW report -> master LED

The hand-written int8 kernel in `include/ae.h` runs on the same input every window and the board counts any output that differs.

**Two failures found on the board, and their fixes**
1. *Per-channel weights.* The first deployed model had per-channel weight scales (TensorFlow 2.21's default). The board's
   self-test gave 1,262 of 1,280 wrong int8 outputs. Cause: this TFLite Micro release (Chirale_TensorFLowLite 2.0,
   CMSIS-NN path, `cmsis_nn/fully_connected.cpp`) applies one output multiplier per layer, so every channel was rescaled with
   channel 0's scale. Fix: re-convert with one weight scale per layer (`ae_final.py`, now the default) and regenerate the C
   kernel, the test vectors and the embedded model.
2. *Rounding convention.* With the new model 134 of 1,280 outputs still differ from TFLite 2.21. Cause: TFLite 2.21's
   reference kernels requantise with single rounding, CMSIS-NN in this TFLite Micro with double rounding. The cell below
   reproduces the board's count exactly in integer arithmetic. This is not a bug in either library; the table in (b)
   ("int8 on ESP32") shows what it does to detection.
""")

code(r"""
X, Y = CR.vectors()
for rule, who in (("single", "TFLite 2.21 reference rounding"), ("double", "TFLite Micro on the ESP32 (CMSIS-NN)")):
    d = CR.run(_LT, X, rule).astype(int) - Y
    print(f"{who:38s}: {(d != 0).sum():4d} of {Y.size} int8 outputs differ from the reference vectors, "
          f"max {abs(d).max()} LSB, {(d != 0).any(1).sum()} of {len(Y)} vectors")
""")

code(r"""
it = tf.lite.Interpreter(model_path=str(paths["int8"])); it.allocate_tensors()
print("ops in the deployed model:", sorted({o["op_name"] for o in it._get_ops_details()} - {"DELEGATE"}))
for d in (it.get_input_details()[0], it.get_output_details()[0]):
    print(d["name"], d["shape"], d["dtype"].__name__, "scale %.8f zero point %d" % d["quantization"])
""")

code(r"""
# evidence captured from the board's serial port (tinyml_course/evidence/*.log)
EV = ROOT / "tinyml_course" / "evidence"
for f in sorted(EV.glob("*.log")):
    lines = f.read_text(errors="replace").splitlines()
    keep = [l for l in lines if l.startswith(("tflm", "ae parity", "ae us", "pipeline", "seq done", "config ok", "T,"))]
    print(f"== {f.name}: {len(lines)} lines")
    for l in keep[:12] + (["..."] + keep[-4:] if len(keep) > 16 else keep[12:]):
        print("  ", l)
tl = [l.split(",") for f in EV.glob("*live*.log") for l in f.read_text(errors="replace").splitlines() if l.startswith("T,")]
if tl:
    last = tl[-1]
    print(f"\nlive TFLM windows {last[1]}, invoke avg {last[3]} us, max {last[4]} us, arena used {last[5]} B, "
          f"mismatches vs hand-written kernel {last[6]}")
""")

md(r"""
## (e) Summary

| | Result |
|---|---|
| Model | int8 autoencoder 20-12-2-12-20, 574 parameters |
| Size | 3.58 KB `.tflite` (one weight scale per layer); 942 B weights + tables in the hand-written kernel |
| Test (60 new simulated buildings) | see the table in (b) and the confusion matrix in (c) |
| ESP32 | real-time on live sensor data, 100 Hz, one decision per 1.4 s; latency and arena in (d) |
| Action | ESP-NOW report -> master -> LED solid during a vibration event, MQTT dashboard |

**Limitations.** Trained and tested on simulated buildings; on hardware it has so far run on one sensor node on a desk.
The noise gate (92.12 counts) comes from simulation and has to be re-measured on the mounted sensor.
**Next step:** mount two nodes on a small 3-storey model and record labelled real data to re-check the threshold.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", OUT)
