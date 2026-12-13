# FluxGAN rebuild

This is the active code and results workspace for the FluxGAN project. It contains a conditional GAN for a scalar fresh-fuel pin-cell flux tally and a conditional LSTM-GAN for short neutron-track continuations.

The [adversarial training follow-up](adversarial_study/README.md) compares a repaired LSTM-GAN with a matched plain LSTM on a separate 16-run OpenMC holdout. It includes frozen checkpoints, diagnostics, predictions and an inference command.

## What the archived results measured

- The original 99.68% flux score came from a spreadsheet summary that used one case error. The historical checkpoint was also the best of 100 saved snapshots on the same comparison set. Exact checkpoint-selection provenance is unavailable. The follow-up measured 0.658% mean absolute percentage error for the historical checkpoint on six fresh low-enrichment cases, versus 0.147% for interpolation. [Historical audit](../01_Pin_Cell_Validation/historical_checkpoint_audit/fresh_evaluation.json)
- The archived 97.25% trajectory workflow used one 292-record reference path. Its so-called training routine loads the path and calculates its statistics. Generation adds perturbations directly to each reference coordinate, and evaluation uses the same reference. Combining coordinate statistics with scaled KS p-values does not measure held-out prediction accuracy. [Legacy single-path code](https://github.com/kavyawadhwa134/FluxGAN/blob/d77ab403f0c2f97ece9f99159ce196d1404543b5/neutron_single_trajectory.py#L60-L112)
- The archived LSTM-GAN preprocessing creates 21 windows from one 292-record path, using 50 records and stride 12. Adjacent windows share 38 records. The generator receives the full real coordinate window. That can be used as a reconstruction experiment. It cannot establish the accuracy of predicting future states. [Legacy preprocessing](https://github.com/kavyawadhwa134/FluxGAN/blob/d77ab403f0c2f97ece9f99159ce196d1404543b5/data/neutron_preprocessing.py#L17-L39) · [Legacy training](https://github.com/kavyawadhwa134/FluxGAN/blob/d77ab403f0c2f97ece9f99159ce196d1404543b5/neutron_train.py#L95-L114)

## Fresh OpenMC references

The [case manifest](cases.csv) assigns each enrichment to a single partition before model fitting. We ran two independent seeds at each of 14 enrichments. OpenMC 0.15.1 uses the same fixed light-water pin builder and cross-section index as the previous scalar study. The transport uses 65 batches with 25 inactive and 800 particles per batch. Each run records 180 randomly selected primary source histories in each of eight specified active batches. The [data/transport](data/transport) snapshot contains manifests, extracted tallies and prepared trajectory windows. The OpenMC runner can regenerate the raw HDF5 statepoints, tracks, model XML and logs.

The extraction reads OpenMC's primary/secondary offsets. It retains the primary neutron trajectory and chooses one window per eligible history from nonterminal records. Five observed states supply position, log-energy, and direction cosines. The target is the next three stored positions and log-energies. Stored states can mark boundaries as well as other transport events. The task is conditional on a trajectory with three remaining nonterminal records. [OpenMC track data format](https://docs.openmc.org/en/stable/io_formats/track.html)

## Models and evaluation

- The scalar cGAN is trained again on the earlier study's 37 training enrichments with validation-only checkpoint selection. The 14 new scalar reference conditions have separate simulation seeds and no exact overlap with scalar training or validation enrichments. The flux is energy-integrated and volume-normalized per source particle. Results for the 12 interior and two edge cases are separate.
- The stochastic LSTM encoder consumes the five-state prefix plus enrichment. Its decoder receives a latent vector and predicts three possible future states without the real continuation. The recurrent adversarial model adds a discriminator to the same generator, data, initialization and energy-score objective used by the non-adversarial LSTM. Both arms select checkpoints on validation transport runs. Comparison methods are persistence, nearest training trajectories and a stochastic last-state MLP.
- Trajectory point errors use position in cm and energy on the log10(eV) scale. The multivariate energy score assesses the joint position and log-energy forecast in normalized units. Lower is better. Coverage is the observed fraction inside marginal nominal 90% intervals. The decoder constrains position to the box and represents energy on a log scale. Those are output constraints and cannot certify collisions or material-interface behavior.

## Current held-out results

The trajectory benchmark has 8,602 continuation windows from six held-out interior transport runs at three distinct enrichments. The lower-edge stress set has 2,866 windows from two fresh runs at one enrichment. This grouping matters because trajectories from the same transport run share the same simulated system and source calculation.

| Trajectory model | Joint energy score | Position RMSE (cm) | Log10-energy MAE | Marginal 90% interval coverage |
| --- | ---: | ---: | ---: | ---: |
| LSTM without adversarial loss | 0.1784 | 0.3073 | 0.1675 | 79.2% |
| Conditional LSTM-GAN | 0.1798 | 0.3092 | 0.1796 | 77.6% |
| Stochastic last-state MLP | 0.1849 | 0.3188 | 0.1618 | 83.0% |
| Nearest training analogs | 0.2075 | 0.3345 | 0.3474 | 94.3% |
| Persistence | 0.3585 | 0.4677 | 0.1026 | 17.5% |

The recurrent models improved joint scores and position error over the last-state MLP in this benchmark. Keeping the last observed energy gave the lowest log-energy point error. The GAN improved joint forecasts over persistence and nearest training analogs. The LSTM control scored better on the joint forecast in all six interior transport runs. The GAN’s nominal 90% intervals covered 77.6% of scalar targets. Per-horizon GAN position errors rose from 0.234 cm at the first state to 0.375 cm at the third state. [Trajectory metrics](results/trajectory/metrics.csv) · [Per-horizon metrics](results/trajectory/by_horizon.csv) · [Last-state results](results/trajectory_last_state/metrics.csv)

| Scalar flux model | MAPE on 12 new interior enrichments | MAPE on two edge enrichments |
| --- | ---: | ---: |
| Gaussian process | 0.155% | 0.304% |
| Conditional GAN | 0.169% | 0.539% |
| Supervised neural network | 0.169% | 0.568% |
| Linear interpolation | 0.173% | 0.732% |

The median interior Monte Carlo reference standard error is 0.209%. The mean point errors are on the scale of the reference uncertainty. [Scalar flux metrics](results/flux/metrics.csv) · [Case-by-case predictions](results/flux/predictions.csv)

## Reproduce and inspect

For pretrained examples, start with the [repository quickstart](../../README.md). For new simulations and fits, use a clean experiment directory as described in the [reproduction guide](../../docs/reproduction.md).

Use the installed OpenMC executable and a Python environment with OpenMC, h5py, NumPy, SciPy, scikit-learn and PyTorch. From this folder, set OPENMC_CROSS_SECTIONS to the cross-section index path recorded in the transport configuration, then run:

```sh
python generate_tracks.py --cross-sections "$OPENMC_CROSS_SECTIONS" --jobs 5
python prepare_tracks.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python train_trajectory.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python compare_last_state.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python evaluate_flux.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python verify_rebuild.py
python plot_results.py
python predict_trajectory.py --prefix example_observed_prefix.csv --enrichment 3.55 --output example_continuations_replay.csv
python predict_flux.py --enrichment 3.55 3.85 4.10 --output example_flux_predictions_replay.csv
```

- [Example GAN continuations](example_continuations.csv) contain 32 generated paths from the bundled observed prefix at 3.55 wt%.
- [Example scalar flux outputs](example_flux_predictions.csv) include the model draw spread. The spread has no calibrated uncertainty interpretation.
- [Verification](results/verification.json) records the re-extraction of all 40,111 eligible windows, exact checkpoint replay on 11,468 held-out histories, and the within-run shuffled-target control. The GAN joint score rises from 0.180 to 0.818 when forecast and target histories are mismatched.
- [Held-out comparison plot](results/heldout_comparison.png) shows position error by horizon and the scalar flux baseline comparison.
