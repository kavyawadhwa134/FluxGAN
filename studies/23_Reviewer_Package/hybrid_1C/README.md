# VERA 1C transfer test

The frozen VERA 1B hybrid and enrichment-interpolated table are applied without retraining to 12 newly sampled pin cells at the VERA 1C state. Fuel temperature is 900 K and moderator temperature and composition are unchanged from 1B. The estimates are conditional on reflective pin geometry and a fixed source with fission neutron production disabled. The named VERA 1C geometry and all original holdout cells are outside this test set.

Each cell has its own OpenMC track and fixed-source seeds. The two methods share the new OpenMC birth states. The reference uses 300,000 histories per cell and direct OpenMC track-length absorption and fission scores. It records the direct total, three-nuclide fission contribution, flux and standard errors, together with the model inputs, source bank and statepoints. The two frozen surrogates each use two 60,000-history repeats per cell. Their fuel absorption estimate is the number of terminal fuel events per source neutron. Their fission estimate folds the surrogate fuel spectrum using the already frozen 600 K coefficients. The 900 K OpenMC tallies are used for comparison only.

The three predeclared primary metrics are cell-mean absolute errors in fuel thermal flux, total fuel absorption and total fuel fission. Each cell contributes the absolute value of its two-repeat mean signed error. Comparisons use the hybrid minus the interpolated table with descriptive paired 95% bootstrap intervals over whole cells. An interval entirely below zero favors the hybrid on that metric, and one entirely above zero favors the table. Intervals that cross zero leave the comparison unresolved. Secondary checks use the three-material, three-energy-group flux MAPE and direct fission for the three nuclides in the fold. The locked protocol and the saved results are separate from the 600 K study.

## Offline reproduction

Run from this directory with the adjacent archived VERA study and 1B follow-up in their original relative locations. Point to the verified ENDF/B-VIII.0 subset and the same OpenMC 0.15.3 executable recorded in the 1B lock. The reference uses Python 3.13.18 and the rollout uses Python 3.13.1 with CPU PyTorch 2.12.1.

```sh
./run_transfer.sh "$OUT" "$CROSS_SECTIONS_XML" "$OPENMC_BIN" "$OPENMC_PYTHON" "$TORCH_PYTHON"
```

To regenerate the comparison from saved rollouts, run the summary step alone. This uses only the existing source, lock and result files.

```sh
"$TORCH_PYTHON" -B transfer.py summarize --out "$OUT"
```

See [the protocol lock](results/transfer_lock.json) for the sampled cells, seeds, model identity and endpoints.
