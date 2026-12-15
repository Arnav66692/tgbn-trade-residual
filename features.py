"""Feature engineering on completed yearly trade matrices, newest first."""

import numpy as np


def normalize(a):
    return a / np.maximum(a.sum(axis=-1, keepdims=True), 1e-12)


def ema(h, decay):
    return normalize(np.einsum("t,tij->ij", decay ** np.arange(len(h)), h))


def graph(a):
    # Approximate trade volumes from a random walk, use for reverse shares.
    volume = np.ones(len(a))
    for _ in range(10):
        volume = 0.005 + 0.995 * (volume @ a)
    rec = normalize(a.T * volume)

    # Similarity of exporters and importers in square-root coordinates.
    def peers(x):
        sim = np.sqrt(x) @ np.sqrt(x).T
        np.fill_diagonal(sim, 0.0)
        return normalize(sim**5) @ a

    return {
        "pop": normalize(a.sum(0, keepdims=True)),
        "rec": rec,
        "two": a @ a,
        "exp": peers(a),
        "imp": peers(normalize(a.T)),
        "back": rec @ a,
        "volume": normalize(volume[None, :]),
    }


def structure(h):
    short = ema(h, 0.33)
    long = ema(h, 0.80)
    network = graph(ema(h, 0.6))
    total = h.sum(2) > 0
    # TV on adjacent, fully observed pairs of years.
    dist = 0.5 * np.abs(h[1:] - h[:-1]).sum(2)
    use = (total[:-1] & total[1:]) * (0.75 ** np.arange(len(h) - 1))[:, None]
    tv = ((use * dist).sum(0) + 0.15) / (use.sum(0) + 0.5)
    volatility = tv[:, None]
    decay = np.clip(0.04 + 0.96 * volatility, 0.12, 0.75)
    weights = decay[None, :, :] ** np.arange(len(h))[:, None, None]
    adapt = normalize((h * weights).sum(0))
    return short, long, network, volatility, adapt


def design(h):
    """Return 49 covariates per ordered pair and a positive anchor distribution."""
    short, long, network, volatility, adapt = structure(h)
    h0, h1, h2, h3 = h[:4]
    mid = ema(h, 0.60)
    frequency = np.einsum("t,tij->ij", 0.8 ** np.arange(len(h)), h > 0) * 0.2
    deg = (h0 > 0).sum(1)[:, None]
    incoming = (h0 > 0).sum(0)[None, :]
    prev = (h1 > 0).sum(0)[None, :]
    shock = (h0.sum(0) + 0.05) / (h1.sum(0) + 0.05)
    out = normalize(network["imp"] + network["exp"] + network["rec"] + network["pop"])
    prior = normalize(out + 0.01 * network["pop"] + 1e-6)
    # The positive graph prior ranks unseen partners even for inactive sources.
    base = normalize(
        0.82 * adapt + 0.18 * short + 0.015 * long + (0.002 + 0.04 * volatility**2) * prior
    )

    def logp(x):
        return np.log1p(2000 * x) * 0.5

    def contrast(x, y):
        return (x - y) / (x + y + 0.0002)

    def intensity(x):
        return logp(x) - logp(base)

    high = h[:5].max(0)
    low = h[:3].min(0)
    rowshock = np.abs(h0 - h1).sum(1)[:, None] * 0.5
    activity = np.mean(h[:4].sum(2) > 0, axis=0)[:, None]
    traj = [
        logp(base),
        logp(h0),
        logp(h1),
        logp(h2),
        logp(h3),
        intensity(short),
        intensity(mid),
        intensity(long),
        intensity(high),
        intensity(low),
        contrast(h0, h1),
        contrast(h0, long),
        contrast(h1, h2),
        contrast(h1, long),
        frequency,
        (h0 > 0),
        (h1 > 0),
        (h2 > 0),
        contrast((h0 + 0.00001) ** 2, (h1 + 0.00001) * (h2 + 0.00001)),
        logp(ema(h[1:], 0.60)),
        logp(ema(h[2:], 0.80)),
        (np.sqrt(h0) - np.sqrt(h1)) * 3,
        np.sqrt(h0) * 2,
        h0 / (0.01 + h0.max(1, keepdims=True)),
        long / (0.01 + long.max(1, keepdims=True)),
    ]
    source = [
        volatility * 2,
        rowshock * 2,
        activity,
        np.log1p(deg) * 0.5,
        (h0**2).sum(1)[:, None],
        (long**2).sum(1)[:, None],
        np.sqrt((incoming.T + 1) / 200),
        np.log1p(100 * h0.sum(0)[:, None]) * 0.25,
    ]
    bilateral = [
        logp(network[k]) for k in ("rec", "exp", "imp", "two", "back", "volume", "pop")
    ]
    bilateral += [
        logp(h0.T),
        logp(long.T),
        contrast(h0.T, long.T),
        np.log1p(incoming) * 0.5,
        (incoming - prev) / 20,
        np.log(shock)[None, :] * 0.5,
        np.eye(len(short)),
        contrast(adapt, prior),
        logp(prior),
    ]
    x = np.stack(np.broadcast_arrays(*traj, *source, *bilateral), axis=-1)
    return x.astype(np.float32), base
