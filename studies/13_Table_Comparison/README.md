# Locked comparison with the enrichment-interpolated table

This second neutron-track test compared the same frozen three-seed structured network and enrichment-interpolated table on 40 fresh in-range cells and 30 fresh shifted cells. The [protocol](PROTOCOL.md) records the criteria fixed before the new runs. The in-range comparisons for flux, absorption and derived fission were all unresolved. The data established neither network superiority nor equivalence for those primary comparisons.

## Replay the saved test

From the repository root, with Python 3.13:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r studies/13_Table_Comparison/requirements-replay.txt
.venv/bin/python -B studies/13_Table_Comparison/replay_results.py > table-comparison-replay.json
```

The script checks the bundled input hashes, reconstructs the saved cell errors and comparisons from the per-model and OpenMC reference tallies, and verifies the recorded outcomes. It also reports descriptive absolute absorption differences and spectrum-derived fission errors per source neutron, and signed thermal fuel flux errors versus enrichment. It runs locally without OpenMC, PyTorch, a browser or a web slider.

## Provenance and original inputs

- `data/` contains all 350 saved tally arrays for the 70 test cells, including the OpenMC reference. `development_sigma.npz` contains the spectrum-folding cross sections obtained on the development set.
- `openmc-inputs/` holds the 70 original OpenMC XML transport inputs. The cross-section path names the original installation. The archive documents the ENDF/B-VII.0 index fingerprint in the lock. For independent transport on a separate study, supply your own matching library and use local paths.
- The original protocol, lock and code are retained together with the checkpoints in the sibling track study. The original lock also references the earlier training tracks and the external cross-section index. The replay checks its own input manifest, not the availability of those external files.
- The original test used the recorded OpenMC 0.15.1-dev transport (Git commit `de8132a5a431660f5ff515cc7894ea0f283d3bec`), the ENDF/B-VII.0 library, and 200,000 histories per cell and method. The local analysis was verified with Python 3.13.1, NumPy 2.2.0 and SciPy 1.14.1. Use the saved-results replay for this frozen test.
