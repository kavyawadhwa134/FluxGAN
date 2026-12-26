# Post-hoc neutron-track follow-up

These checks use the original train, validation and development sets. The two frozen neutron-track tests and the forecasting test are not rerun. New checkpoints are kept outside the frozen study and are never substituted for its reported results.

## Extended training

The structured kernel starts from the original seeds with the original training and validation splits and a longer one-cycle schedule. Fuel and cladding are trained for 64 epochs and water for 32. Epoch selection uses the original validation objectives. The diagnostic from the manuscript plan requires the best epoch to precede the last 5% of the run and improvement in the best validation loss over its first 75% to be below 0.1%. The ray-point sequence model is retrained for 200 epochs with the original two seeds and a longer cosine schedule. Validation and development forecasts are reported separately from the one-shot results.

## Thermal fuel flux

On previously examined development cells with enrichment below 2.5 or above 4 wt%, use archived OpenMC source births and references. Replace the frozen network's thermal fuel total cross section, termination probability, both, or its joint surviving energy–angle draw. The first three replacements use the preserved ENDF/B-VII.0 library; the scattering alternative uses the interpolation table fitted to the original training data. Each arm has two 30,000-history repeats. The diagnostic threshold is removal of at least half of a baseline deficit consistently across the extreme cells. A change in the joint scattering arm does not distinguish energy transfer from angle.

## Commands

Run with Python 3.13.1, NumPy 2.2.0, SciPy 1.14.1 and PyTorch 2.12.1. The thermal intervention also uses the OpenMC Python API and the original cross-section index. Its hash is verified before the code reads that library. `TRACK12` and `TRACK13` are the local study directories, and `TRACK_OUTPUT` is a fresh output directory outside those frozen studies. Unpack the retained raw evidence at the repository root before running these commands.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B extend_training.py --study "$TRACK12" --out "$TRACK_OUTPUT/training"
python -B summarize_training.py --study "$TRACK12" --extended "$TRACK_OUTPUT/training" > "$TRACK_OUTPUT/convergence.json"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B development_stability.py --comparison "$TRACK13" --extended "$TRACK_OUTPUT/training" --out "$TRACK_OUTPUT/stability"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B extend_sequence.py --study "$TRACK12" --out "$TRACK_OUTPUT/sequence" --epochs 200
python -B sequence_stability.py --study "$TRACK12" --extended "$TRACK_OUTPUT/sequence" > "$TRACK_OUTPUT/sequence-stability.json"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B thermal_interventions.py --comparison "$TRACK13" --cross-sections "$OPENMC_CROSS_SECTIONS" --out "$TRACK_OUTPUT/thermal" --histories 30000 --scatter
```

Run the study 13 saved-results replay for the reaction-rate analysis and paired comparisons on the existing 70 cells. The reanalysis reports absolute absorption discrepancies per source neutron and does not require the underlying tracks or a new simulation. Fission estimates in the surrogate models are derived by folding the saved fuel spectrum. OpenMC's fission reference was tallied directly.

The [neutron-track evidence release](https://github.com/kavyawadhwa134/FluxGAN/releases/tag/neutron-track-evidence-v1) supplies the underlying saved tracks and development arrays. The two-study Zenodo draft archive remains separate.

The fixed-spectrum [cross-section decomposition](thermal_absorption_decomposition.json) separates the total-rate and termination-probability contributions to the learned absorption error. Run `thermal_absorption_decomposition.py --study "$TRACK12" --cross-sections "$OPENMC_CROSS_SECTIONS"` for this calculation. The transport interventions are in [thermal/](thermal/).

## Verified extended-fit outputs

[Collision validation curves](validation_curves.pdf) and [the stopping diagnostic](convergence.json) document the 18 rate and outcome fits. All 12 fuel and cladding fits met the diagnostic, compared with two of six water fits. [The sequence report](sequence_stability.json) records both 200-epoch ray-point fits and their development scores. [Thermal diagnostics](thermal_diagnostics.pdf) shows the fixed-spectrum decomposition and the spread across two 30,000-history development repeats per intervention. The [environment record](environment-record.json) gives the original OpenMC executable commit, library index digest, and the software versions used for the follow-up.

The [paired development-cell rollouts](stability/summary.json) used 90,000 histories per cell and model. Mean flux error was 0.802% for the original checkpoints and 0.864% for the extended checkpoints. The mean change was +0.062 percentage points, while individual cells changed by up to 0.940 points. These development results do not establish stability on the frozen tests.
