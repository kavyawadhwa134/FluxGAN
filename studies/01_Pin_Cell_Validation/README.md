# Pin-cell validation

This directory provides the shared reflective light-water pin model and the blocked enrichment study used to train the scalar surrogate. Start with the [reproduction guide](../../docs/reproduction.md) for OpenMC setup and fresh runs.

- [run_openmc.py](run_openmc.py) defines the continuous-energy pin cell and the track-length fuel flux tally.
- [Study manifest](study/cases.csv) and [protocol](study/protocol.json) define enrichment blocks and histories.
- [Replicate tallies](study/results/replicates.csv), [evaluation results](study/results/evaluation/), and [run metadata](study/results/run_config.json) are compact extracts from the completed study.
- [Historical spreadsheet audit](ictp_audit.json) and [historical checkpoint audit](historical_checkpoint_audit/fresh_evaluation.json) record checks on the earlier FluxGAN claims. The [original GitHub revision](https://github.com/kavyawadhwa134/FluxGAN/tree/b6587ff690a1ba4d2991721868c5e6f91453e960) preserves its notebooks and checkpoint sweep.

Run the transport commands in a clean experiment directory. New runs regenerate the HDF5 statepoints and logs for the verification scripts.
