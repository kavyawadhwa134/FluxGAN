# FluxGAN saved-results release

This release candidate supports two independent replays using the saved research outputs.

| Study | Reproduced from the archive | Primary inputs |
| --- | --- | --- |
| [Structured neutron tracks](studies/12_Structured_Tracks/README.md) | Fair energy scores, cell-bin flux errors and all five locked claim decisions for 12 cells | Case manifests, evaluation JSON, code and checkpoints, original lock and amendment |
| [Reactor power forecasting](studies/14_Reactor_Forecast_Paper/README.md) | Six paired contrasts and Holm decisions, 234 pooled values, 17 LaTeX files and three figures | 804,800 saved score rows, run log and marker, code, checkpoints and original lock |

## Run from the archive

From the extracted archive root, run these commands. Python 3.13 works for both studies.

```sh
python3.13 studies/12_Structured_Tracks/replay_results.py --json > track-replay.json
python3.13 -m venv .venv
.venv/bin/python -m pip install -r studies/14_Reactor_Forecast_Paper/requirements-replay.txt
.venv/bin/python -B studies/14_Reactor_Forecast_Paper/replay_forecast.py --out forecast-replay
```

The commands reconstruct results from saved aggregates and scores. They do not simulate trajectories, load checkpoints, train models or rerun either holdout.

## Companion data inventory

The neutron-track study retains per-cell `tracks.npz`, `statepoint.60.h5`, and OpenMC models and logs, plus the saved `oracle_holdout*.npz` restart draws and `tally_holdout*.npz` reference tallies. These larger files are candidates for a separate checked deposit. The final forecasting run directory contains the scored CSV and the reporting and selection records. The availability of underlying forecast and observation series has yet to be confirmed.

## Additional locked neutron-track comparison

The [interpolated-table comparison](studies/13_Table_Comparison/README.md) has a separate saved-results replay, per-cell tally data and original OpenMC inputs. It is a GitHub addition outside the two-study Zenodo draft archive at commit `5528c77`.

The [retained neutron-track datasets](https://github.com/kavyawadhwa134/FluxGAN/releases/tag/neutron-track-evidence-v1) contain the original saved tracks, inputs, statepoints and restart draws. The [development-only follow-up](studies/16_Track_Followup/README.md) holds the isolated training and bias scripts. The retained ENDF/B-VII.0 index is identified by its checksum and its library is obtained separately.

## Future archive

1. Confirm the author list, ORCIDs, affiliations, rights and licence for each artifact. Record the agreed citation metadata in `CITATION.cff` and the research data record. The preparation package leaves these fields for the authors. [Zenodo software metadata](https://help.zenodo.org/docs/vcs/describe-software/)
2. Choose the exact tested Git commit, tag it, and archive the corresponding GitHub release through Zenodo, or upload the scoped replay archive as a software deposit. Link the manuscript and record the version DOI in the GitHub documentation. [Archiving a GitHub release](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/)
3. Prepare a companion dataset inventory from the retained files. For neutron tracks, record the per-origin draws, track arrays, reference statepoints and tally files available for redistribution, with units, OpenMC version and cross-section index provenance. For forecasting, inventory any saved per-origin predictions and observations, with sample timing, family and seed identifiers. The current archive contains scored forecasts and reduction code. Record any missing underlying inputs in the dataset description. [Zenodo deposits](https://help.zenodo.org/docs/deposit/create-new-upload/)
4. Re-extract the release archive, verify its checksum and run both replay commands before publishing. Cross-link the software DOI, companion dataset DOI and manuscript when available.
