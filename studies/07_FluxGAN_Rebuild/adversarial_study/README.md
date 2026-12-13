# LSTM-GAN training follow-up

This experiment tests whether adding a discriminator improves probabilistic three-state neutron continuations from five observed states. It keeps the same pin-cell geometry, generator architecture, history transformation and energy-score objective as the rebuilt project.

## What changed

Each arm started from the same two previously saved plain LSTM generators. The four arms then used matching training histories, minibatches, latent draws and seven fine-tuning epochs. The GAN arms warmed up their discriminators for one epoch. The changes test two different explanations for the original result.

| Arm | Discriminator | Adversarial gradient |
| --- | --- | --- |
| Matched LSTM | None | None |
| Legacy fixed | Recurrent critic without direction cosines | Fixed loss coefficient of 0.08 |
| Legacy capped | Same legacy critic | Coefficient at most 0.08, capped at 10% of the proper-score gradient norm |
| Direction capped | Recurrent critic with full observed direction cosines | Same gradient cap |

The original critic slices away the direction cosines. Flipping only those observed directions leaves its logits exactly unchanged. The upgraded critic reacts to that change. In the matched fixed-weight run, the gradient from the discriminator opposed the proper-score gradient in 44.4% of adversarial minibatches. The cap limited the contribution in 28.9% of minibatches for the legacy critic and 36.6% for the direction-aware critic. These checks identify conflicting updates and a conditioning omission. They do not establish the omission as the cause of the old performance gap. [Training diagnostics](results/training_diagnostics.csv)

The capped legacy critic had the lowest validation energy score among GAN variants, so it was selected before any fresh evaluation. The direction-aware variant did not improve the validation score. The [lock file](results/model_lock.json) records the options, validation scores, selected epochs and hashes of the tested checkpoints and evaluation code.

## Fresh held-out results

The [case manifest](cases.csv) defines six new interior and two new edge enrichments, with two unique OpenMC seeds per enrichment. These values and seeds are disjoint from the original runs. The fresh data contain 14,328 interior and 4,773 edge primary-history windows. Every evaluated window was reconstructed against the raw HDF5 track records. The bootstrap resamples the six interior enrichments, each retaining both OpenMC runs.

| Model | Interior joint energy score ↓ | Interior variogram score ↓ | Position RMSE (cm) ↓ | Marginal 90% coverage |
| --- | ---: | ---: | ---: | ---: |
| Previous LSTM | 0.178491 | 0.047307 | 0.3071 | 79.19% |
| Previous LSTM-GAN | 0.179845 | 0.048329 | 0.3091 | 77.73% |
| Matched fine-tuned LSTM | 0.176974 | 0.046882 | 0.3051 | 79.18% |
| Selected capped GAN | 0.176977 | 0.046977 | 0.3053 | 78.26% |
| Matched LSTM, calibrated | 0.186320 | 0.049008 | 0.3037 | 89.66% |
| Selected capped GAN, calibrated | 0.186528 | 0.049046 | 0.3039 | 89.73% |

The original gap reappears on fresh runs. The revised GAN closes that gap when compared with the original checkpoints. Most of the improvement also appears in the equally fine-tuned plain LSTM. In the fair raw comparison, the GAN wins on three of six interior enrichments. The paired mean difference in energy score is approximately +0.0000034 (GAN minus plain LSTM), with a descriptive 95% enrichment-bootstrap range from −0.000079 to +0.000087. The GAN's raw variogram score is worse at all six enrichments. The variogram score complements the energy score by using pairwise differences among standardized future-state channels. [Scoring reference](https://repository.library.noaa.gov/view/noaa/22327)

Raw GAN intervals are narrower than the matched control (0.624 versus 0.642 mean width in normalized units). Validation-only calibration boosts marginal coverage for both, but makes the joint score worse for both. These are uncertainty estimates for the short continuation task, conditional on three further stored states, in one fixed geometry. [Results by run and enrichment](results/fresh_metrics.csv) · [Paired comparisons](results/fresh_summary.json) · [Comparison plot](results/comparison.png)

**Conclusion.** Warm starting and capping the adversarial update stabilized the comparison. The adversarial term provided no measurable improvement in joint forecasts on this fresh benchmark. The plain LSTM also had better dependence scores.

[Example GAN continuations](results/example_continuations.csv) reproduce the 3.55 wt% prefix example with the selected checkpoint and raw intervals.

## Run the experiment

The repository bundles the locked checkpoints and prepared holdout windows. A new fit and track-level verification require fresh raw OpenMC outputs. See the [reproduction guide](../../../docs/reproduction.md).

Use the same OpenMC 0.15.1 executable and cross-section library recorded in the rebuilt project. Run the commands in the project root, with OPENMC_CROSS_SECTIONS set and the OpenMC/PyTorch Python environment active. The [protocol](protocol.json) specifies the training and evaluation split. A completed fit is protected by the checkpoint lock. Use a new experiment folder for any tuning that follows the fresh results.

```sh
python adversarial_study/generate_fresh.py --cross-sections "$OPENMC_CROSS_SECTIONS" --jobs 5
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python adversarial_study/fit.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python adversarial_study/score_fresh.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python adversarial_study/score_fresh.py --verify
python adversarial_study/predict.py --prefix example_observed_prefix.csv --enrichment 3.55 --output gan_followup_draws.csv
```
