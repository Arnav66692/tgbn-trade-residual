# Trade Residual Ranker

A CPU method for ranking next-year agricultural trade partners on **tgbn-trade v1**. A history-based estimate of each source country's partner shares incorporates reverse trade and similar countries. A shared neural network adjusts the ranking. See the [technical report](REPORT.md), [search record](SEARCH.md) and [pre-test decision](DECISION.md).

## Measured NDCG@10

| Split | Five-run mean | Sample SD |
| --- | ---: | ---: |
| Test | 0.8702421243173133 | 0.0003520321323570724 |
| Validation | 0.8773839991162375 | 0.0007223846653459819 |

[Locked run output](results.json) · [Rolling checks](backtest.json) · [Frozen file hashes](FROZEN.sha256)

## Reproduction

Run from this directory. The recorded platform was Apple silicon, macOS 27.2.1, Python 3.12.13. The scripts use CPU operations and a single numerical thread. Install the pinned packages in a clean environment.

```sh
uv venv --python 3.12.13 .venv
uv pip install -r requirements.txt
. .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
shasum -a 256 -c FROZEN.sha256
python checks.py
```

Use the original compressed archive. The following command downloads it once from the URL in py-tgb and verifies the exact bytes before saving. If already downloaded, use its path with `--archive` instead. Data and model weights are excluded from this distribution.

```sh
python - <<'PY'
import hashlib
from pathlib import Path
import requests
from tgb.utils.info import DATA_URL_DICT
p = Path("data/tgbn-trade.zip")
p.parent.mkdir(exist_ok=True)
if not p.exists():
    response = requests.get(DATA_URL_DICT["tgbn-trade"], timeout=120)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != "697e9ca432c03aa6d4a998a75a1e49310bc78682dbe8cec2d8452b5a6604c9fe":
        raise ValueError("Unexpected archive")
    p.write_bytes(response.content)
PY
```

To reproduce the reported run, execute the following once. This mode verifies the frozen manifest, trains five independent seeded models and scores both validation and test. The JSON includes per-year scores, arithmetic means, sample standard deviations, parity checks, model size, peak process RSS and elapsed times.

```sh
python run.py --mode locked --archive data/tgbn-trade.zip > reproduced.json
```

For development or independent checks, choose one of the following instead. Both exclude test rows before the TGB loader runs. Backtesting includes validation as its last window.

```sh
python run.py --mode validation --archive data/tgbn-trade.zip > validation.json
python run.py --mode backtest --archive data/tgbn-trade.zip > reproduced-backtest.json
```

Small numerical differences are possible on other platforms. Runtime and memory depend on the machine. The pinned libraries and recorded platform provide the closest comparison. The report describes AI assistance, attribution and the benchmark's timing convention.
