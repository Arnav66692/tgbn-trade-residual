# Trade Residual Ranker

Technical report • Dynamic node property prediction • tgbn-trade v1

The locked five-run mean was **0.870242 test NDCG@10** and **0.877384 validation NDCG@10**. This exceeds the 0.863 test score publicly listed for NAVIS at the time of evaluation. See [the measured results](#evaluation-and-results) and [reproduction instructions](README.md).

## Question

A trade analyst wants a short list of the countries most likely to account for a large fraction of an exporter's agricultural trade next year. Last year's shares make a strong forecast. Two problems remain. Some exporters have few partners and abrupt changes in shares. A short history can also miss a partner that traded in the reverse direction or that already receives exports from similar countries. We use a volatility-dependent estimate of shares and train a small network to adjust its ranking.

The experiment uses only the [Temporal Graph Benchmark Trade release](https://tgb.complexdatalab.com/docs/nodeprop/#tgbn-trade). The unit of prediction is a source country and year, with 255 possible destination scores. The objective is NDCG at ten. A good ranking need not give calibrated trade volumes.

## Timing and information boundary

We followed the [TGB rules](https://tgb.complexdatalab.com/docs/leader_rules/) and the [v2.3.0 persistence example](https://github.com/shenyangHuang/TGB/blob/v2.3.0/examples/nodeproppred/tgbn-trade/persistant_forecast.py). Edge timestamps supply the evaluation clock. The 70th and 85th percentile cutoffs are 2009 and 2013. Separating edges first, then replaying 200-edge batches with a persistent label cursor, yields the following schedule.

| Split | Edge years | Label years scored by the example |
| --- | --- | --- |
| Training | 1986–2009 | 1987–2008 |
| Validation | 2010–2013 | 2009–2012 |
| Test | 2014–2016 | 2013–2015 |

The reference triggers a query only when the last edge timestamp is **strictly greater** than the pending label year. There is no final flush of 2016. The model never uses the triggering edge batch as input. It sees completed annual label matrices through the year preceding the target. This matters because the edge and label rows of the same year agree on the observed training and validation pairs. For each evaluation year, every run scores all possible pairs before the runner requests that year's labels or selects source rows. After all five scores are computed, the same observed matrix enters the next year's history. The memory is deterministic and shared. Learned weights and feature normalization stay fixed throughout validation and test.

The official NumPy dataset loader and evaluator are from [py-tgb 2.3.0](https://github.com/shenyangHuang/TGB/releases/tag/v2.3.0). For development, we cut both CSV files before 2013 and use full edge timestamps only for the clock. We preserve all 255 positions by padding trailing class IDs, since TGB allocates country IDs in order of appearance. For the locked evaluation, the loader reads the original files and the runner checks all three masks against the clock. We cast labels to float32 as in the [PyG wrapper](https://github.com/shenyangHuang/TGB/blob/v2.3.0/tgb/nodeproppred/dataset_pyg.py).

## Point of departure

Let H₀, H₁, … denote past matrices in reverse chronological order. Missing country rows are zero. Write R for division by row sum with denominator floored at 10⁻¹². Define E(d) by applying R to the sum of dᵏ Hₖ. For a source, measure year-to-year drift by half the L1 distance between adjacent rows. Use pairs where both rows exist. Weight the newest pair by one and successive pairs by 0.75ᵏ. Add 0.15 to the weighted sum and 0.5 to the weight total before dividing, giving volatility v. The adaptive average A uses each source's own decay, clip(0.04 + 0.96v, 0.12, 0.75). More volatile sources retain more history.

Set P = E(0.60). Initialize a vector of ones and apply u ← 0.005 + 0.995 uP ten times. The resulting mass is a graph proxy for relative size. Reverse flow B is R applied to the transpose of P with its columns scaled by u. Let q be normalized column sums of P. For a matrix Z of row distributions we form a similarity matrix by multiplying its elementwise square root by its transpose in square-root coordinates. Clear its diagonal, take the elementwise fifth power and row-normalize. Multiplying this matrix by P yields a peer forecast. We use both outgoing peers with Z = P and incoming peers with Z = R(Pᵀ).

Define the graph prior G by normalizing the sum of B, the two peer forecasts and q, then adding 0.01q and a uniform per-entry floor of 10⁻⁶ and normalizing again. The anchor distribution is

    a = R(0.82 A + 0.18 E(0.33) + 0.015 E(0.80) + (0.002 + 0.04 v²) G).

Rows with no history can thus fall back on graph information. The 49 pair features in [features.py](features.py) consist of 25 trajectory features, eight source context features and 16 graph and destination features. They include lagged shares and contrasts, smoothed relative intensity, recurrence, concentration, reverse shares, graph paths and recent changes in destination popularity. We use no learned country identifiers.

## Learning a residual ranking

A shared 49–24–24–1 network maps each pair's covariates to a scalar correction. The hidden activations are SiLU, with 0.10 dropout after the first activation. The ranking score is the natural log of the anchor plus the correction. A shared function lets small sources borrow evidence from other countries with similar trading histories. It cannot use a learned source-specific or destination-specific identity vector.

For training year t the input contains only matrices from 1987 through t−1. The first training target is 1991, so every example has at least four years of history. We keep the 48 destinations with highest anchor shares for each training row. Selection is independent of the target. Let D be the ideal DCG at ten of the **full** target distribution y. Across the selected set C, let p be the softmax of the ranking scores. The row loss is

    L = − Σ[j in C] (y_j / D) log p_j.

NDCG has expected gain at a fixed rank proportional to the expected value of y_j / D. With complete candidate coverage and an unrestricted predictor, this cross-entropy orders destinations by their conditional expected normalized gains. Candidate pruning and a finite network make this an approximation. At inference all destinations receive scores, including ones outside the training shortlist.

Feature means and sample standard deviations are estimated across training rows and candidates. We floor the deviations at 0.20 and clip standardized inputs to [−5, 5]. Each run uses a distinct PyTorch seed for initialization, row shuffling and dropout. AdamW uses learning rate 0.006, weight decay 0.01, default betas and a batch size of 128 source-year rows. We train 12 epochs with equal year weights per example and average ranking scores at epochs 4, 8 and 12 within each run. The five runs are evaluated separately.

The first affine layer has 1,200 parameters, the second 600 and the final layer 25. This gives 1,825 trainable parameters. Inference stores three snapshots, or 5,475 learned scalar values, plus the 98 feature statistics. The annual matrices are streaming memory. See [development experiments](SEARCH.md) for hyperparameters and [pre-test selection](DECISION.md) for the rationale.

## Scoring

We evaluate every queried source against all 255 destinations. The [official evaluator](https://github.com/shenyangHuang/TGB/blob/v2.3.0/tgb/nodeproppred/evaluate.py) uses linear relevance, base-two discounts and tie averaging. An independent implementation checks each evaluated batch to 10⁻¹⁰, including ties spanning the cutoff. First average over sources within a label year, then give each year equal weight. Report the arithmetic mean and the standard deviation with denominator four over the five run means. This standard deviation measures training variability, with the same years and sources held fixed.

## Evaluation and results

On 15 December 2026, we selected the [core configuration](DECISION.md) before the single locked five-run evaluation. The [frozen manifest](FROZEN.sha256) has SHA-256 `e3206be965e8072d5c5363e7862101765441e41908dcb23a52fb7737570e8d1f`. Its digest also appears in the [raw output](results.json). The [rolling run](backtest.json) used the same metric and seeds on the four successive windows.

| Label years | Last seen | Residual ranker | Improvement |
| --- | ---: | ---: | ---: |
| 1997–2000 | 0.795125 | 0.816688 | +0.021563 |
| 2001–2004 | 0.849269 | 0.867829 | +0.018561 |
| 2005–2008 | 0.875253 | 0.884091 | +0.008838 |
| 2009–2012 validation | 0.860346 | 0.877384 | +0.017038 |

The rolling baseline carries forward each source's most recent observed label, returning an all-zero vector if the source has never appeared. Its validation score matched the published 0.860 after rounding. The selected model improved on persistence in every seed-year comparison across the four development windows. Its smallest block gain came in 2005–2008. A plain exponential average with decay 0.25 gained 0.01043 on validation and 0.00361 in 2005–2008. These checks motivated learning the adjustment.

| Seed | Validation NDCG@10 | Test NDCG@10 | Fit time (s) |
| ---: | ---: | ---: | ---: |
| 103 | 0.8782080523364664 | 0.8699339081186869 | 3.064 |
| 211 | 0.8764593095545823 | 0.8701900516076221 | 3.617 |
| 307 | 0.8776577820509501 | 0.8705680141838895 | 3.601 |
| 401 | 0.8777787245610127 | 0.8698777469491540 | 3.518 |
| 509 | 0.8768161270781765 | 0.8706409007272141 | 4.833 |
| **Mean** | **0.8773839991162375** | **0.8702421243173133** | 3.727 |
| Sample SD | 0.0007223846653459819 | 0.0003520321323570724 | |

At the [leaderboard check](https://tgb.complexdatalab.com/docs/leader_nodeprop/#leaderboard-for-tgbn-trade) on 15 December 2026, NAVIS was listed at 0.863 test and 0.860 validation. The measured test mean was 0.007242 above that displayed test score. All five test means exceeded it. This is a local comparison to a rounded reference value. Acceptance and rank are determined by the benchmark maintainers.

### Checks and resources

The locked run used an Apple M5 Max CPU on macOS 27.2.1, one numerical thread, Python 3.12.13, NumPy 2.5.5, PyTorch 2.12.1, scikit-learn 1.10.0 and py-tgb 2.3.0. No GPU or accelerator was used. All dependencies are [pinned](requirements.txt). The five fits and evaluations took 51.37 s wall time including interpreter startup and shutdown, or 33.15 s inside the runner, on a shared machine. The latter includes 7.87 s loading, 1.29 s preparing shared training features and 1.11 s preparing shared evaluation features. Peak process RSS was 871,006,208 bytes. The development rolling replay used 57.23 s wall time and 748,339,200 bytes peak RSS.

Every validation year and seed exactly matched the validation-only data prefix replay. The maximum difference between TGB and the independent metric was 3.34 × 10⁻¹⁶ or less. The two implementations agreed on ties across rank ten in a synthetic check. We also verified that malformed archives, a skipped or repeated history update and training examples beyond the cutoff are rejected. Means and sample deviations were separately checked with the Python statistics library.

### Limits

The test split contains only three annual batches. The five runs have distinct stochastic training trajectories but share the same observed countries and years. Small seed variability does not establish significance across time. The leaderboard comparison uses the public score without paired predictions. Changes in trading partners, reporting conventions or country coverage can make historical shares and graph similarity unreliable. Finally, the validation data influenced model selection. We made no model changes after observing the locked test result.

## Sources and disclosure

* Huang et al., [Temporal Graph Benchmark for Machine Learning on Temporal Graphs](https://proceedings.neurips.cc/paper_files/paper/2023/hash/066b98e63313162f6562b35962671288-Abstract-Datasets_and_Benchmarks.html), NeurIPS 2023. TGB provides the data, example protocol, persistence reference and evaluator. TGB lists the Trade dataset under MIT and cites MacDonald et al., *Rethinking agricultural trade relationships in an era of globalization*, BioScience 65(3), 275–289 (2015). The archive is obtained separately.
* [Dynamic node leaderboard](https://tgb.complexdatalab.com/docs/leader_nodeprop/#leaderboard-for-tgbn-trade) and [NAVIS code](https://github.com/orfeld415/NAVIS) were consulted for the published comparison and timing convention. We did not reproduce NAVIS or import its weights.
* OpenAI Codex assisted with research, designed and implemented the model and experiments, ran local evaluations and drafted this report. All numerical results attributed to our experiments come from actual CPU runs. No external data or pretrained model was used in the forecasts. AI assistance was part of development only.
