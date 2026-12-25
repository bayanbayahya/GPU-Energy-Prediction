"""A small synthetic minute table with the same columns as the real one, so the tests run without licensed data."""
from __future__ import annotations

import numpy as np
import pandas as pd

FAMS = ["bert", "distilbert", "inception", "resnet", "unet", "vgg"]


def make_jobs(n_per_family=12, seed=0, long_every=4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    jid = 1000
    for fi, fam in enumerate(FAMS):
        for i in range(n_per_family):
            jid += 1
            minutes = int(rng.integers(40, 160)) if i % long_every else int(rng.integers(760, 900))
            n_gpu = int(rng.integers(1, 3))
            start = 27_000_000 + int(rng.integers(0, 1000))
            idle = 3
            for g in range(n_gpu):
                base = 150 + 40 * fi + rng.normal(0, 10)
                for m in range(minutes + idle):
                    busy = m >= idle
                    if rng.random() < 0.02 and m > idle + 1:      # a few missing minutes
                        continue
                    n_read = 600 if rng.random() > 0.03 else int(rng.integers(100, 400))   # some incomplete minutes
                    rows.append({"gpu_index": g, "minute": start + m,
                                 "power_w": (base + rng.normal(0, 5)) if busy else 40.0,
                                 "util_gpu": (85 + rng.normal(0, 5)) if busy else 0.0, "util_mem": 30.0 if busy else 0.0,
                                 "mem_used": 16000.0 + g, "temp": 40 + min(m, 30) * 0.5, "n_readings": n_read,
                                 "file": "r1-n1", "job": str(jid), "family": fam, "model": f"{fam}-v{i % 3}"})
    return pd.DataFrame(rows)


def jobs_dict(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["gid"] = df["file"].astype(str) + "_g" + df["gpu_index"].astype(str)
    return {j: g for j, g in df.groupby("job", sort=False)}
