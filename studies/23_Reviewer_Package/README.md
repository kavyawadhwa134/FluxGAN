# Reviewer package: post-hoc spectra, cell pass counts and the two hybrid follow-ups

`python replay.py` (NumPy only) recomputes from the saved files the fuel-spectrum table, the 20-cell pass counts and the
hybrid comparisons at 600 K (1B) and 900 K (1C). It runs no transport. The spectrum and pass-count analyses are post hoc.

- `spectra_vera/`, `spectra_shifted/`: saved tallies, fission folding coefficients, protocols and lock files of the VERA and second locked tests.
- `hybrid_1B/`: protocol and code, lock, per-cell per-repeat scores, reference manifest and summaries.
- `hybrid_1C/`: the same for the 900 K transfer test.

Scope: the two repeats per cell are scores already computed against OpenMC references. Reference statepoints, track files
and model checkpoints are not included, so the rollouts themselves cannot be regenerated from this package alone.
