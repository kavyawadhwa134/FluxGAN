# VERA fuel collision outcome follow-up

[Results and interpretation](RESULTS.md)

This study tests the archived VERA 1B collision model at the same temperature and moderator composition, with varied enrichment, pin pitch and fuel radius. It uses the original training tracks and three neural checkpoints, with archived development references for diagnosis and separately generated OpenMC references for evaluation. It runs offline from the command line.

## Design

The development screen is a full factorial over fuel termination, outgoing energy conditional on survival, and scattering cosine conditional on survival and outgoing energy. Each of the six archived development cells is run with all eight combinations and two independently seeded 30,000-history repeats. All arms retain the original rates and the original cladding and water outcomes. In the termination arm, termination means an end event in the tracked primary history. It does not distinguish absorption reaction channels.

An empirical substitution uses the archived enrichment-interpolated table’s two-stratum mixture and 51-event incident-energy window in each stratum. The termination arm uses the resulting marginal probability. The energy arm samples a surviving donor from that mixture and feeds its outgoing-energy bin to the learned angle head. When both energy and angle are substituted, the angle comes from that same donor. The angle-only arm samples surviving donors that match the learned outgoing-energy bin. If a requested conditional has no support in the window, it uses the corresponding neural draw and records the fallback. The fuel hazard is never replaced in this screen.

The model with the smallest development mean absolute flux percentage error is selected and frozen before the new references or predictions are generated. The primary score averages the nine flux-bin absolute percentage errors within each cell and then averages over the new cells and repeats. Secondary scores are signed fuel-thermal flux, fuel absorption and spectrum-folded fuel fission rate errors. The fission coefficients come from the archived development calculation. The paired bootstrap resamples entire cells and is descriptive for this sample of cells. Rollout seeds are paired by cell and repeat, although models can consume random numbers differently. The second repeat checks sensitivity to rollout noise.

The fresh design is a 12-cell Latin hypercube within the original VERA 1B parameter bounds, with a new design seed, transport seeds and reference seeds. Fresh inputs have no exact overlap with the prior training, validation, development, held-out or named cases. Each OpenMC fixed-source reference has 300,000 histories. The baseline, selected hybrid and interpolated table each use two 60,000-history rollouts per cell on the same source bank. The cell-level scores compare fixed-source transport, without fission multiplication, and do not measure eigenvalue or reactor-scale accuracy.

## Replay

The results are separate from the original VERA study. Use the archive’s relative study layout and supply the path to its `17_VERA_Pin` directory. Development only needs the archived training and development data and Python with NumPy, SciPy and CPU PyTorch. The recorded development environment is Python 3.13.1, NumPy 2.2.0, SciPy 1.14.1 and PyTorch 2.12.1. The fresh reference environment is OpenMC 0.15.3 with Python 3.13.18, NumPy 2.2.6, lxml 6.2.1 and h5py 3.16.0. This study verifies the ENDF/B-VIII.0 subset index and records the HDF5 and OpenMC executable hashes in its fresh lock.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$TORCH_PYTHON" evaluate.py development --study "$VERA_STUDY" --out "$OUT"
./run_fresh.sh "$VERA_STUDY" "$OUT" "$CROSS_SECTIONS_XML" "$OPENMC_BIN" \
  "$TORCH_PYTHON" "$OPENMC_PYTHON"
```

For an independent reproduction on a different platform, use a new output directory with the same verified cross-section data. The fresh lock in the new run records the local OpenMC executable. Summary and factorial reports can be regenerated from the saved per-cell results without running transport.

```sh
"$TORCH_PYTHON" factorial.py --study "$VERA_STUDY" --out "$OUT"
"$TORCH_PYTHON" evaluate.py summarize --study "$VERA_STUDY" --out "$OUT"
```

An angle-only sensitivity run expands the conditional sample to the closest available outgoing-energy bin when no equal-bin donor exists. It keeps the outgoing energy fixed, records the number of such matches and their bin distances, and is excluded from candidate selection.

```sh
"$TORCH_PYTHON" evaluate.py angle_sensitivity --study "$VERA_STUDY" --out "$OUT"
"$TORCH_PYTHON" factorial.py --study "$VERA_STUDY" --out "$OUT" --angle-sensitivity
```
