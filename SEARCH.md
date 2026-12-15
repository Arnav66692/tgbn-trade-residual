# Development and tuning record

Selection used 16 annual label batches. The four origins were 1997, 2001, 2005, 2009. Each model trained on the preceding prefix, froze for the next four years and incorporated completed observations into history during evaluation. The first 12 targets are inside training. Only the last four are TGB validation. All candidates used the same label clock. No test data informed the decisions.

## Simple forecasts

The controls explored the following discrete settings. Counts include references such as last seen.

1. We compared 69 forecasts. They included last seen, previous calendar year, simple means over 2, 3 and 5 years, and unnormalized sums of lagged shares raised to powers 0.25, 0.5, 1 or 1.5, with geometric decay factors 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75 or 0.85. For power 1 we also multiplied the score plus 1e-8 by the preceding year's destination column sum plus 0.001 raised to −0.1, 0.05, 0.1 or 0.2.
2. We compared 117 forecasts including references. We used a normalized short exponential average with decay 0.33, or the adaptive average in the model. For each we added one graph prior with coefficient 0.003, 0.02 or 0.1, or used it as a multiplicative tilt with exponent 0.03 or 0.1 and floor 0.0005. Priors were popularity, reverse flow, forward two-step, outgoing and incoming peer estimates, reverse-then-forward, random walk mass and the four-way graph mixture in the model. We also added or tilted by a long average of decay 0.8 at 0.03, 0.1 or 0.2, or tilted by the ratio of the two most recent column sums with 0.1 smoothing at positive and negative versions of these exponents. A further sweep set decay to clip(c + d × (volatility − 0.2), 0.1, 0.8) with c in {0.1, 0.2, 0.3} and d in {0.4, 0.8, 1.2}. The volatility and graph anchors are specified in features.py. The design constants in that file were fixed for the learned models.

## Learned alternatives

* Neural screen. We compared cross-entropy on ideal-DCG-scaled shares, squared error on exponentiated logits against the same target, and two pairwise variants. Both pairwise objectives compare the top 10 anchor entries against lower anchor positions with positive discount differences. The soft version weights the two logistic terms by the two target gains. The hard version uses the positive part of the gain difference in each direction and triples the logit difference. Features were the first 33 coordinates or all 49. Training used the top 48 anchor candidates and width 24, with readouts at 2, 4, 8 and 16 epochs. At each readout we multiplied the mean residual from seeds 103 and 211 by 0.5 or 1. This gave 64 choices. We prioritized the full feature set and unshrunk residuals.
* Tree control. LightGBM 4.7.0 trained residuals on the same top 48, using Poisson with the log normalized anchor as initial score, or squared error on the square root scale. Here both anchor and target were divided by their respective ideal DCGs. We tested 7 or 23 leaves and 25 or 100 rounds. Learning rate 0.08, minimum leaf size 100, L2 penalty 1, row and column fractions 0.75, row resampling each round, 63 bins and seed 103 were fixed. Trees adjusted only those 48 entries and all 255 were scored. LightGBM is unnecessary for the selected model.

## Five-seed comparison

We averaged logits from epochs 4, 8 and 12 within each run to reduce training noise. We evaluated nine specifications, changing only the listed items from the core configuration.

| ID | Specification |
| --- | --- |
| core | 49 features, width 24, 48 candidate destinations for training, cross-entropy, equal years |
| pair | soft pairwise loss |
| mse | squared error |
| temporal | 22 additional temporal features including variability, frequency and rank |
| graph | 20 additional graph features including peer and path estimates, degree and destination stability |
| both | both extra feature groups |
| recent | training year weight 0.90 raised to years before the most recent training year |
| narrow | 24 candidates and width 16 |
| wide | 80 candidates and width 32 |

We also evaluated 11 equal logit blends. The two-model blends paired core with each of pair, mse, both, temporal and graph. Other blends were core/pair/mse, core/pair/both, core/pair/graph/temporal, core/pair/recent, core/narrow/wide, and all nine.

The five fixed seeds were 103, 211, 307, 401, 509. Each seed defined an individual run for each specification or blend. Results across those runs were averaged after scoring. No seed was selected or dropped. The comparison weighted mean improvements over persistence in 1997–2004, 2005–2008 and validation at 30%, 35% and 35%, subtracting half the validation sample standard deviation across seeds. We favored simpler models within 0.0005 of the best weighted result. The weights, stability penalty and simplicity guideline were recorded before reviewing the five-seed sweep. These are development choices, separate from TGB scoring.

## Individual-run comparison

Values below come from the development implementation. The weighted score includes the stability penalty. Gains compare against the last-seen baseline.

| Model | Weighted score | Gain 1997–2004 | Gain 2005–08 | Gain 2009–12 | Validation | Sample SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| core+both | 0.0149676 | 0.0208737 | 0.0087665 | 0.0169976 | 0.8773433 | 0.0006239 |
| core+pair+both | 0.0149375 | 0.0206154 | 0.0086374 | 0.0169854 | 0.8773312 | 0.0004302 |
| core+pair+graph+temporal | 0.0148852 | 0.0205690 | 0.0087146 | 0.0167541 | 0.8770999 | 0.0003991 |
| core+temporal | 0.0147981 | 0.0200134 | 0.0089504 | 0.0166586 | 0.8770043 | 0.0003382 |
| core+pair+mse+temporal+graph+both+recent+narrow+wide | 0.0147277 | 0.0207266 | 0.0084169 | 0.0167850 | 0.8771308 | 0.0006220 |
| wide | 0.0147258 | 0.0203511 | 0.0084936 | 0.0174683 | 0.8778141 | 0.0009323 |
| core+pair | 0.0147214 | 0.0199711 | 0.0089871 | 0.0169305 | 0.8772762 | 0.0006821 |
| core | 0.0147140 | 0.0200620 | 0.0088377 | 0.0170382 | 0.8773840 | 0.0007224 |
| core+graph | 0.0147026 | 0.0207479 | 0.0085415 | 0.0168498 | 0.8771956 | 0.0008174 |
| core+narrow+wide | 0.0146209 | 0.0202182 | 0.0084656 | 0.0167724 | 0.8771181 | 0.0005557 |
| recent | 0.0145541 | 0.0200888 | 0.0089655 | 0.0158320 | 0.8761778 | 0.0003034 |
| core+pair+mse | 0.0145477 | 0.0200381 | 0.0084369 | 0.0170241 | 0.8773699 | 0.0007501 |
| core+pair+recent | 0.0145363 | 0.0200183 | 0.0089200 | 0.0164999 | 0.8768457 | 0.0007324 |
| both | 0.0144846 | 0.0211235 | 0.0085752 | 0.0157561 | 0.8761019 | 0.0007368 |
| pair | 0.0144583 | 0.0199075 | 0.0089442 | 0.0162432 | 0.8765890 | 0.0006590 |
| graph | 0.0143857 | 0.0206528 | 0.0080316 | 0.0170253 | 0.8773711 | 0.0011600 |
| core+mse | 0.0143444 | 0.0197957 | 0.0078552 | 0.0171857 | 0.8775315 | 0.0007172 |
| temporal | 0.0141325 | 0.0198139 | 0.0084229 | 0.0164280 | 0.8767737 | 0.0010190 |
| narrow | 0.0141272 | 0.0195558 | 0.0084179 | 0.0160619 | 0.8764076 | 0.0006150 |
| mse | 0.0135135 | 0.0186687 | 0.0065345 | 0.0169836 | 0.8773293 | 0.0006369 |
