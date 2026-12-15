# Decision before test

Selected on 2026-12-15 UTC. Use the core Trade Residual Ranker for all five runs. Use the same five predeclared seeds in order, 103, 211, 307, 401 and 509. Use only Trade v1, archive SHA-256 `697e9ca432c03aa6d4a998a75a1e49310bc78682dbe8cec2d8452b5a6604c9fe`. Use py-tgb 2.3.0 on CPU. No external data, parameter refits or gradient updates after training.

## Basis for selection

The [development search](SEARCH.md) reached a weighted score of 0.014968 for the core + both blend. Core alone had a weighted score of 0.014714. This difference was inside the 0.0005 simplicity band. Core used fewer features and one training trajectory, improved over persistence in every one of the 80 seed-year comparisons, and slightly outscored that blend on both 2005–2008 and validation. A wider network reached higher validation (0.877814) with more seed variation, extra training candidates and a lower gain in 2005–2008. The small difference did not justify that complexity.

The five-seed development mean for core was 0.877384 on validation, a gain of 0.017038. The gain on 2005–2008 was 0.008838, marginally short of the 0.009 stretch target. The mean across all 12 earlier targets improved 0.016321. The three test years might behave differently. A test mean greater than 0.863 would exceed the published leader's displayed value at the time of selection. We will not revise the model based on the test result.

## Fixed procedure

Use the anchor and 49 features as specified in features.py. Train a 49–24–24–1 residual network on 1991–2008 examples with history starting in 1987, AdamW learning rate 0.006, weight decay 0.01, batch 128, dropout 0.10, 48 training candidates, ideal-DCG-weighted cross-entropy, no temporal reweighting. Within a run, average logits at epochs 4, 8 and 12. Compute all 255 destinations. Evaluate validation label years 2009–2012 followed by test label years 2013–2015 with the same weights and an uninterrupted history. Average raw TGB evaluation scores over years within run, then report mean and sample SD across runs.

The accompanying FROZEN.sha256 covers this decision, the search record, dependencies, checks, and all executable files used by the locked evaluation. The results and final report are recorded separately.

Before testing, the official TGB loader and evaluator reproduced the 80 development seed-year scores to within 3.34 × 10⁻¹⁶. Synthetic tests covered metric ties, a corrupt archive, rejected training beyond the cutoff and rejected out-of-order history. See backtest.json for the selected model's pre-test rolling scores.
