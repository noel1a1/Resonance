"""Held-out TEST block for the TinyML course notebook (main venv, 64-bit gcc on PATH):

    python tinyml_course/make_test_block.py

The autoencoder was trained on seeds 6,300,000-6,300,399 and its design was chosen on 6,300,400-6,300,499 (validation),
so neither may be used as a test set. This script simulates 60 NEW buildings (seeds 7,300,000-7,300,059, never used by
any earlier evaluation of the project) with exactly the same recipe as models/training/ae_data.py: healthy ambient
windows on all 10 floors plus impact / sparse impact / frequency shift on floors 5 and 10 and 3x building-wide shaking.
Output: .cache/ae_data/test_block_7300000_60.npz (base20 features computed by the node's own C code).
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models" / "training"))
import ae_data  # noqa: E402

SEED0, NB, CHUNK = 7_300_000, 60, 20
OUT = ROOT / ".cache" / "ae_data" / f"test_block_{SEED0}_{NB}.npz"


def check_disjoint():
    """The test seeds must not touch any block the project used before (same check as ae_data.assert_disjoint)."""
    import train_building as tb
    fe, r2b = ae_data.fe, ae_data.r2b
    used = [(a, a + n) for a, n in tb.BLOCKS.values()] + [(a, a + n) for a, n in fe.BLOCKS.values()]
    used += [(a, a + n) for a, n in r2b.BLOCKS2.values()] + [(a, a + n) for a, n in ae_data.BLOCKS_AE.values()]
    used += [(0, fe.prior_max_seed() + 1), (6_400_000, 6_401_000), (6_500_000, 6_700_000), (6_900_000, 6_952_000),
             (5_990_000, 5_990_100), (7_900_000, 7_901_000)]
    for c, d in used:
        assert SEED0 + NB <= c or SEED0 >= d, f"test seeds intersect {(c, d)}"


def job(seeds):
    return ae_data.sim_chunk(seeds, anomalies=True)


def main():
    check_disjoint()
    chunks = [list(range(s, min(s + CHUNK, SEED0 + NB))) for s in range(SEED0, SEED0 + NB, CHUNK)]
    with ProcessPoolExecutor(3) as ex:
        parts = list(ex.map(job, chunks))
    out = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    print("wrote", OUT, {k: v.shape for k, v in out.items() if not k.endswith("_mask")})


if __name__ == "__main__":
    main()
