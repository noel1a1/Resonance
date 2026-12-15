"""Explain the TFLite Micro parity result on the ESP32 (tinyml_course/evidence/selftest_tflm.log).

TensorFlow 2.21's TFLite reference kernels requantise with SINGLE rounding: (acc * M + 2^(n-1)) >> n, n = 31 - shift
(this is what the reference vectors and the hand-written C kernel in include/ae.h use). The ESP32 TFLM library
(Chirale_TensorFLowLite 2.0) runs FULLY_CONNECTED through CMSIS-NN arm_nn_requantize without CMSIS_NN_USE_SINGLE_ROUNDING:
DOUBLE rounding, a rounding doubling high multiply to 31 bits (arm_nn_doubling_high_mult_no_sat) and then a rounding
divide by 2^-shift (arm_nn_divide_by_power_of_two). This script runs the deployed int8 model with both rules in integer
arithmetic, checks the single-rounding emulation against the 64 self-test vectors (must be 0 mismatches), counts the
double-rounding mismatches (compare with the board's "tflm parity" line) and reports their size. Run (tinyml venv):  python tinyml_course/cmsis_rounding_check.py
"""
import math, os, re, sys
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TFL = ROOT / "models/tinyml/ae_int8.tflite"
VEC = ROOT / "firmware/esp32/include/ae_selftest_vectors.h"


def qmul(real):
    q, s = math.frexp(real)
    qf = int(math.floor(q * (1 << 31) + 0.5))
    if qf == (1 << 31):
        qf //= 2; s += 1
    return qf, s


def div_pot(x, e):
    mask = (1 << e) - 1
    rem = x & mask
    thr = (mask >> 1) + (x < 0)
    return (x >> e) + (rem > thr)


def requant(acc, M, shift, rule):
    x = acc * (1 << max(shift, 0))
    ab = x.astype(np.int64) * np.int64(M)
    if rule == "single":                                  # TFLite 2.21 reference / include/ae.h ae_mul_quant
        n = 31 - shift
        return (acc.astype(np.int64) * np.int64(M) + (1 << (n - 1))) >> n
    hm = (ab + (1 << 30)) >> 31                           # CMSIS-NN arm_nn_doubling_high_mult_no_sat
    return div_pot(hm, max(-shift, 0))                    # arm_nn_divide_by_power_of_two


def layers(path=TFL):
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(path)); it.allocate_tensors()
    det = {d["index"]: d for d in it.get_tensor_details()}
    out = []
    for op in it._get_ops_details():
        if op["op_name"] != "FULLY_CONNECTED":
            continue   # the host adds an XNNPACK DELEGATE node; the flatbuffer itself holds only FULLY_CONNECTED
        i, w, b = op["inputs"]; o = op["outputs"][0]
        si, zi = det[i]["quantization"]; so, zo = det[o]["quantization"]
        sw = det[w]["quantization_parameters"]["scales"]
        assert len(sw) == 1, "per-tensor model expected"
        M, sh = qmul(float(np.float64(si) * np.float64(sw[0]) / np.float64(so)))
        relu = "Relu" in det[o]["name"] or "Relu" in det[b]["name"]
        out.append((it.get_tensor(w).astype(np.int64), it.get_tensor(b).astype(np.int64), zi, zo, M, sh, relu))
    return out


def run(L, X, rule):
    x = X.astype(np.int64)
    for W, B, zi, zo, M, sh, relu in L:
        acc = (x - zi) @ W.T + B
        y = requant(acc, M, sh, rule) + zo
        y = np.clip(y, zo if relu else -128, 127)
        x = y
    return x.astype(np.int8)


def vectors():
    s = VEC.read_text()
    g = lambda n: np.array([int(v) for v in re.findall(r"-?\d+", re.search(n + r"\[AE_ST_N\]\[20\] = \{(.*?)\};", s, re.S).group(1))], np.int8).reshape(-1, 20)
    return g("ae_st_in"), g("ae_st_out")


if __name__ == "__main__":
    L = layers()
    X, Y = vectors()
    t, c = run(L, X, "single"), run(L, X, "double")
    d = c.astype(int) - Y
    print(f"single rounding (TFLite 2.21 reference) vs vectors: {(t != Y).sum()} mismatches of {Y.size}")
    print(f"double rounding (TFLM / CMSIS-NN on the ESP32) vs vectors: {(d != 0).sum()} mismatches of {Y.size}, "
          f"max |diff| {abs(d).max()} LSB, vectors affected {(d != 0).any(1).sum()} of {len(Y)}")
