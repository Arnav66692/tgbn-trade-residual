"""Fit one shared residual network. Keep three fixed snapshots per run."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from features import design
from stream import VAL

SNAPSHOTS = (4, 8, 12)
START = 1991
SEEDS = (103, 211, 307, 401, 509)
WIDTH = 24
CANDIDATES = 48


def training_rows(history, ids, y):
    """Prune by the past-only anchor. Compute ideal DCG using all 255 columns."""
    x, anchor = design(history)
    indices = np.argsort(-anchor[ids], axis=1)[:, :CANDIDATES]
    y = y.astype(np.float64)
    ideal = np.sort(y, axis=1)[:, :-11:-1] @ (1 / np.log2(np.arange(2, 12)))
    targets = np.take_along_axis(y / ideal[:, None], indices, axis=1)
    return x[ids[:, None], indices], anchor[ids[:, None], indices], targets


class Residual:
    def __init__(self, rows, origin, seed):
        if origin > VAL[0] or tuple(rows) != tuple(range(START, origin)):
            raise ValueError("Training requires the continuous training prefix only")
        torch.manual_seed(seed)
        x, anchor, target = [
            torch.as_tensor(np.concatenate(values), dtype=torch.float32)
            for values in zip(*rows.values())
        ]
        self.mean = x.mean((0, 1))
        self.scale = x.std((0, 1)).clamp(min=0.20)
        x = self.standardize(x)
        offset = anchor.log()
        model = nn.Sequential(
            nn.Linear(x.size(-1), WIDTH),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.01, foreach=False)
        self.parameters = sum(p.numel() for p in model.parameters())
        self.snapshots = []
        for epoch in range(1, max(SNAPSHOTS) + 1):
            for ix in torch.randperm(len(x)).split(128):
                pred = offset[ix] + model(x[ix]).squeeze(2)
                loss = -(target[ix] * torch.log_softmax(pred, dim=1)).sum(1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch in SNAPSHOTS:
                self.snapshots.append(deepcopy(model).eval().requires_grad_(False))

    def standardize(self, x):
        return ((x - self.mean) / self.scale).clamp(-5, 5)

    @torch.inference_mode()
    def predict(self, x, anchor):
        inputs = self.standardize(torch.as_tensor(x, dtype=torch.float32))
        offset = np.log(anchor)
        return sum(
            (m(inputs).squeeze(2).numpy().astype(float) + offset) / len(self.snapshots)
            for m in self.snapshots
        )
