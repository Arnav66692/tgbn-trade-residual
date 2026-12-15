"""Reproduce the rolling study, validation, or locked five-seed evaluation."""

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from features import design
from learner import SEEDS, SNAPSHOTS, START, Residual, training_rows
from stream import TEST, TRAIN, VAL, Memory, checked_score, dataset, reveal

HERE = Path(__file__).resolve().parent


def verify_lock():
    manifest = HERE / "FROZEN.sha256"
    for line in manifest.read_text().splitlines():
        digest, file = line.split("  ", 1)
        if hashlib.sha256((HERE / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen file changed: {file}")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def origin_run(ds, origin, include_test=False):
    if origin not in (1997, 2001, 2005, 2009) or (include_test and origin != 2009):
        raise ValueError("Unsupported evaluation origin")
    ds.reset_label_time()
    start = perf_counter()
    rows = {}
    memory = Memory()
    for year in range(TRAIN[0], origin):
        ids, y = reveal(ds, year)
        if year >= START:
            rows[year] = training_rows(memory.history(year), ids, y)
        memory.observe(year, ids, y)
    preprocessing = perf_counter() - start

    models = []
    runs = []
    for seed in SEEDS:
        start = perf_counter()
        models.append(Residual(rows, origin, seed))
        runs.append({"seed": seed, "fit_seconds": perf_counter() - start})
    del rows
    parameters = models[0].parameters
    blocks = {
        "validation" if origin == VAL[0] else "rolling": tuple(range(origin, origin + 4))
    }
    if include_test:
        blocks["test"] = TEST
    summary = {}
    max_gap = 0.0
    for split, years in blocks.items():
        per_time = []
        baseline = []
        inference = np.zeros(len(SEEDS))
        shared = 0.0
        for year in years:
            start = perf_counter()
            x, b = design(memory.history(year))
            shared += perf_counter() - start
            scores = []
            for i, model in enumerate(models):
                start = perf_counter()
                scores.append(model.predict(x, b))
                inference[i] += perf_counter() - start
            # All 255 x 255 forecasts are fixed before requesting the batch.
            ids, y = reveal(ds, year)
            batch = []
            for p in scores:
                raw, gap = checked_score(y, p[ids])
                max_gap = max(max_gap, gap)
                batch.append(raw)
            per_time.append(batch)
            if split != "test":
                raw, gap = checked_score(y, memory.last_seen[ids])
                max_gap = max(max_gap, gap)
                baseline.append(raw)
            memory.observe(year, ids, y)
        matrix = np.array(per_time).T
        means = matrix.mean(1)
        if len(np.unique(means)) < 2:
            raise RuntimeError("No score variation across training runs")
        for i, run in enumerate(runs):
            run[split] = {
                "scores": matrix[i].tolist(),
                "mean": float(means[i]),
                "predict_seconds": float(inference[i]),
            }
        summary[split] = {
            "years": years,
            "mean": float(means.mean()),
            "sd": float(means.std(ddof=1)),
            "shared_feature_seconds": shared,
        }
        if baseline:
            summary[split]["persistence"] = float(np.mean(baseline))
            if origin == 2009 and abs(np.mean(baseline) - 0.860345764640176) > 1e-10:
                raise ValueError("Persistence check failed")
    return {
        "origin": origin,
        "summary": summary,
        "runs": runs,
        "trainable_parameters_per_run": parameters,
        "stored_snapshot_parameters_per_run": len(SNAPSHOTS) * parameters,
        "max_abs_metric_difference": max_gap,
        "training_feature_seconds": preprocessing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/tgbn-trade.zip"))
    parser.add_argument(
        "--mode", choices=("validation", "backtest", "locked"), default="validation"
    )
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    locked = args.mode == "locked"
    result = {
        "mode": args.mode,
        "python": platform.python_version(),
        "platform": platform.system() + " " + platform.machine(),
        "packages": {k: version(k) for k in ("py-tgb", "torch", "numpy", "scikit-learn")},
    }
    if locked:
        result["manifest_sha256"] = verify_lock()
    with threadpool_limits(limits=1):
        ds = dataset(args.archive, locked)
        result["load_seconds"] = perf_counter() - start
        origins = (1997, 2001, 2005, 2009) if args.mode == "backtest" else (2009,)
        result["evaluations"] = [origin_run(ds, t, locked) for t in origins]
    result["elapsed_seconds"] = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["max_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
