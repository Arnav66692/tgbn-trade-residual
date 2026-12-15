"""Load official Trade v1, replay the reference query clock, check NDCG@10."""

import hashlib
import tempfile
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from tgb.nodeproppred.dataset import NodePropPredDataset
from tgb.nodeproppred.evaluate import Evaluator
from tgb.utils.info import DATA_NUM_CLASSES, DATA_URL_DICT, DATA_VERSION_DICT

NAME = "tgbn-trade"
N = DATA_NUM_CLASSES[NAME]
DIGEST = "697e9ca432c03aa6d4a998a75a1e49310bc78682dbe8cec2d8452b5a6604c9fe"
TRAIN = tuple(range(1987, 2009))
VAL = tuple(range(2009, 2013))
TEST = tuple(range(2013, 2016))
EVALUATOR = Evaluator(NAME)


def schedule(times):
    """Mirror the TGB v2.3.0 Trade persistence example with 200-edge batches."""
    if len(times) != 468245 or (np.diff(times) < 0).any():
        raise ValueError("Wrong edge count or order")
    val, test = np.quantile(times, [1 - 0.15 - 0.15, 1 - 0.15])
    if (val, test) != (2009, 2013):
        raise ValueError("Unexpected edge split")
    masks = [times <= val, (times > val) & (times <= test), times > test]
    next_label = TRAIN[0]
    blocks = []
    for mask in masks:
        years = []
        edges = times[mask]
        for i in range(0, len(edges), 200):
            query = edges[i : i + 200][-1]
            if query > next_label:
                if query != next_label + 1:
                    raise ValueError("Unexpected event gap")
                years.append(next_label)
                next_label += 1
        blocks.append(tuple(years))
    if blocks != [TRAIN, VAL, TEST]:
        raise ValueError("Reference clock mismatch")
    return masks


def dataset(path, include_test):
    """Use a clean temporary directory, so no previous pickle can affect a run."""
    if version("py-tgb") != "2.3.0" or DATA_VERSION_DICT[NAME] != 1 or N != 255:
        raise ValueError("Expected py-tgb 2.3.0 with tgbn-trade v1")
    if not path.exists():
        raise FileNotFoundError(f"Download {DATA_URL_DICT[NAME]} to {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected archive SHA-256")
    with ZipFile(path) as z, tempfile.TemporaryDirectory() as tmp:
        # Only timestamps are needed from the full edge file for the split.
        with z.open(NAME + "_edgelist.csv") as source:
            next(source)
            times = np.fromiter((int(line[:4]) for line in source), dtype=int)
        masks = schedule(times)
        for suffix in ("edgelist", "node_labels"):
            file = NAME + "_" + suffix + ".csv"
            with z.open(file) as src, (Path(tmp) / file).open("wb") as dst:
                dst.write(next(src))
                for line in src:
                    if not include_test and int(line[:4]) >= TEST[0]:
                        break
                    dst.write(line)
        ds = NodePropPredDataset(
            NAME,
            meta_dict={"dir_name": str(Path(tmp).resolve())},
            download=False,
            preprocess=True,
        )
        if include_test:
            for left, right in zip(masks, (ds.train_mask, ds.val_mask, ds.test_mask)):
                np.testing.assert_array_equal(left, right)
        if ds.eval_metric != "ndcg" or ds.num_classes != N:
            raise ValueError("Wrong TGB task")
        return ds


def reveal(ds, year):
    """Call only after predictions for every node at this time are fixed."""
    if ds.return_label_ts() != year:
        raise ValueError("Out of order label query")
    ts, ids, y = ds.find_next_labels_batch(year + 1)
    if not (ts == year).all() or len(np.unique(ids)) != len(ids):
        raise ValueError("Invalid yearly label batch")
    # The PyG reference casts labels to float32. Development prefixes can
    # lack late-appearing IDs, always keep the benchmark's 255 columns.
    y = np.pad(y.astype(np.float32), ((0, 0), (0, N - y.shape[1])))
    return ids, y


class Memory:
    def __init__(self):
        self.rows = []
        self.last_seen = np.zeros((N, N), np.float32)

    def history(self, year):
        if TRAIN[0] + len(self.rows) != year:
            raise ValueError("Features require the exact past prefix")
        return np.stack(self.rows[::-1])

    def observe(self, year, ids, y):
        if TRAIN[0] + len(self.rows) != year:
            raise ValueError("Repeated or skipped annual update")
        matrix = np.zeros((N, N), np.float64)
        matrix[ids] = y
        self.rows.append(matrix)
        self.last_seen[ids] = y


def independent(y, p):
    """Tie-averaged, linear-gain NDCG at 10. Include ties crossing rank 10."""
    y = y.astype(np.float64)
    discount = 1 / np.log2(np.arange(2, 12))
    ideal = np.sort(y, axis=1)[:, :-11:-1] @ discount
    order = np.argsort(-p, axis=1, kind="stable")[:, :11]
    sorted_p = np.take_along_axis(p, order, axis=1)
    gains = np.take_along_axis(y, order[:, :10], axis=1)
    tied = np.diff(sorted_p, axis=1) == 0
    for i in np.where(tied.any(1))[0]:
        for v in np.unique(sorted_p[i, :10][tied[i]]):
            gains[i, sorted_p[i, :10] == v] = y[i, p[i] == v].mean()
    return float(
        np.divide(gains @ discount, ideal, out=np.zeros_like(ideal), where=ideal > 0).mean()
    )


def checked_score(y, p):
    if y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Invalid predictions")
    raw = float(EVALUATOR.eval({"y_true": y, "y_pred": p, "eval_metric": ["ndcg"]})["ndcg"])
    gap = abs(raw - independent(y, p))
    if not gap < 1e-10:
        raise ValueError(f"Metric mismatch {gap}")
    return raw, gap
