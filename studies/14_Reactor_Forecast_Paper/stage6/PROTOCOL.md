# Final-test protocol (hashed at the freeze; describes stage6/final.py and common6.py, 26 December 2026)

The user approved running the final test once, after independent review. The final test had not been run when this was written. Where draft 2 or PROTOCOL_DECISIONS.md differ, section "Differences from the decisions" says how.

## Question
For 20 s reactor power forecasts in an illustrative simulator: what do knowledge of the rod path, coefficient-estimating physics, wrong equations and the forecasting method each change? These are conditional comparisons, not an additive error decomposition.

## Data
- Plants: `varied` (feedback scale U(.75,1.25), heat removal U(.9,1.1)); `structural` (also conductance U(.9,1.1), feedback delay U(5,20) s, rod-worth curvature U(-.2,.2)). Hidden AR(1) rod disturbance (sd .04 pp, 40 s).
- Signals: sine, step, ramp (train, validation, evaluation); load, noise (evaluation only).
- Telemetry: clean; poor (2 s delay, 10% loss, five 5-10 s outages). Noise: power .30 pp, coolant .30 K, rod .05 pp.
- Forecasts at 159, 171, ..., 303 s; at most 160 s of packets; scored on clean power at +20 s.
- Seeds: train 1100000 (450 runs per family), validation 1200000 (40), development 1500000 (100), final 31000000 (n from power.json).

## Methods
- Filters (common6.FILTERS): estimating; estimating+conductance; offset; independent. Grids: bias sd (.1,.3,1,3,10) x walk (.0003,.001,.003,.01,.03,.1), plus zero bias except for offset. Coefficient prior sds fixed. Chosen per population on validation (poor telemetry, noisy labels, half all leads + half +20 s).
- Learned: MLP, LSTM, ridge with 160 s input; nine network trials each at 150 runs per family, one seed, known rod; retrained at 450. Recent-error correction from a 40 s companion model, strength 0/.5/1 chosen on validation. Selected method = best (architecture, strength) per population and rod condition.
- Unknown rod: held, straight line through ten readings, mean of five learned rod MLPs. P1 path = lowest validation loss with the chosen filter.
- Window fit: ridge on rod, lags (5,15,40,100,250 s) and two decays, shrunk to the nominal response; lambda in (.001,.003,.01,.03,.1,.3,1,3,10,30,100), and must not lie on the grid edge.
- Corrections: ridge and MLP on the chosen filter's residual, exact rod, 450 runs per family; MLP config from nine trials.
- Seeds scored: 10 for the selected learned network and the network correction; 3 for other learned networks; 1 for ridge and filters.

## Primary contrasts (poor telemetry, five families, matched development population; Holm, 0.05)
| | Plants | Ratio of pooled RMSE | Criterion |
|---|---|---|---|
| P1 | varied | chosen filter, exact rod / same filter, validation-chosen unknown path | upper bound < 0.50 |
| P2 | varied | chosen filter / selected learned method | upper bound < 0.90 |
| P3 | structural | same | upper bound < 0.95 |
| P4 | varied | filter + network correction / filter | within 1 +/- 0.05 (TOST) |
| P5 | structural | filter + linear correction / filter | upper bound < 1.00 |
| P6 | structural | network correction / linear correction | within 1 +/- 0.05 (TOST) |

## Statistics
Estimand: sqrt of the ratio of equally family-weighted mean squared errors, averaged over single-seed fits. Bootstrap (4000, seed 12): runs resampled within family and shared by both methods; seed indices once per method, shared across families. p from a t distribution (Welch-Satterthwaite degrees of freedom over the run and training-seed components) on the log ratio with bootstrap SE. TOST takes the larger p. Percentile 95% intervals are descriptive.

## Sample size
`power` step: smallest n in (200,400,600,800) per family with power >= 0.9 (normal approximation, one-sided 0.05/6; equivalence tests require both one-sided tests) for every contrast whose development point estimate meets its margin; otherwise 800. Contrasts that miss on development are ignored in the choice.

Development check: n = 400 runs per family. **P3 was not met on development** (filter / selected learned method 1.077 [1.044, 1.109]: the LSTM had the lower error). P3 is kept with its margin unchanged and the filter is not retuned. It did not enter the sample-size choice.

## Freeze and execution
preflight (chosen filter off the grid edge, finite bound shares, all checkpoints, contrasts and development rows complete) -> lock.json (SHA-256 of code, settings, models, data-generation sources) -> final (verifies the lock and library versions, writes final_started.json exclusively) -> report.
Each condition is saved as it finishes. An interrupted run may resume only under the same lock and run count; seeds and models are fixed, so a resumed condition is computed identically. No step may rewrite a hashed file after the freeze.

## Secondary (descriptive; sine, step, load unless primary)
Per family, median and 95th percentile; all learned methods and filters; clean telemetry; imperfect plan (scale U(.85,1.15), shift U(-3,3) s); single errors; unseen absorber term; coefficients outside range; priors x0.5 and x2; window fit; filter-learned average.

## Departures from earlier decisions, accepted as limitations
1. No 150-run secondary row and no training-size curve.
2. Hyperparameters were searched at 150 runs with one seed and the known rod, then reused.
3. Some filters that were not chosen sit on a grid edge.
4. No condition gives a filter the true coefficients, so the cost of coefficient uncertainty is not measured.
5. The "conductance only" and "curvature only" conditions keep a 0.5 s feedback lag.
6. When the chosen filter is the independent one, the prior-scaling secondary applies to the estimating filter.
7. The imperfect-plan random stream is shared by the families.
8. The window-fit grid was widened after its development result had been seen (secondary method only).

## Development seeds never to be reused for the final test
61000-61007, 80910000-81170001, 100000-399999, 910000-920999, 1000000-1599999, 2100000-2200449, 6000000-6000059, 7000000-7000399, 8100000-8100059, 9900000-9900029, and anything in `verification_*/scripts`.
