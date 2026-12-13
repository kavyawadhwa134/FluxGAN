# OpenMC data and generation

The repository includes generator scripts, case manifests, representative OpenMC inputs, prepared datasets, fitted checkpoints and compact results. The [data release](https://github.com/kavyawadhwa134/FluxGAN/releases/tag/validation-data-v1) carries the larger run files and saved forecast arrays.

## Find the inputs and generators

| Dataset | Generation code | Case selection and budgets | Compact data in the clone |
| --- | --- | --- | --- |
| Blocked scalar enrichment study | [run_study.py](../studies/01_Pin_Cell_Validation/study/run_study.py) | [Cases](../studies/01_Pin_Cell_Validation/study/cases.csv), [protocol](../studies/01_Pin_Cell_Validation/study/protocol.json) | [Replicate tallies](../studies/01_Pin_Cell_Validation/study/results/replicates.csv) |
| Fresh scalar references and original neutron tracks | [generate_tracks.py](../studies/07_FluxGAN_Rebuild/generate_tracks.py), [prepare_tracks.py](../studies/07_FluxGAN_Rebuild/prepare_tracks.py) | [Cases](../studies/07_FluxGAN_Rebuild/cases.csv), [configuration](../studies/07_FluxGAN_Rebuild/data/transport/config.json) | [Run manifest](../studies/07_FluxGAN_Rebuild/data/transport/runs.csv), [prepared windows](../studies/07_FluxGAN_Rebuild/data/transport/track_windows.npz) |
| Independent LSTM–GAN holdout | [generate_fresh.py](../studies/07_FluxGAN_Rebuild/adversarial_study/generate_fresh.py) | [Cases](../studies/07_FluxGAN_Rebuild/adversarial_study/cases.csv), [protocol](../studies/07_FluxGAN_Rebuild/adversarial_study/protocol.json) | [Run manifest](../studies/07_FluxGAN_Rebuild/adversarial_study/data/runs.csv), [prepared windows](../studies/07_FluxGAN_Rebuild/adversarial_study/data/track_windows.npz) |
| Three-tally Gaussian-process benchmark | [simulate.py](../studies/08_Direct_Tally_Surrogate/simulate.py) | [Design and budgets](../studies/08_Direct_Tally_Surrogate/protocol.json), [sampled cases](../studies/08_Direct_Tally_Surrogate/data/cases.json) | [306 extracted run records](../studies/08_Direct_Tally_Surrogate/data/runs/) |

All studies share the [pin-cell model builder](../studies/01_Pin_Cell_Validation/run_openmc.py). The [example inputs](../examples/openmc/) show the complete exported model for one case in each dataset. With OpenMC and its continuous-energy cross-section index configured, run one example from the repository root.

    export OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml
    mkdir -p outputs/openmc-example
    cp examples/openmc/neutron-tracks.xml outputs/openmc-example/model.xml
    (cd outputs/openmc-example && openmc -s 1)

OpenMC reads the cross-section index from the environment. Use the [reproduction guide](reproduction.md#generate-fresh-transport-data) to generate a full dataset in a new experiment directory.

## Download the original run files

| Release asset | Contents |
| --- | --- |
| [fluxgan-scalar-openmc.tar.gz](https://github.com/kavyawadhwa134/FluxGAN/releases/download/validation-data-v1/fluxgan-scalar-openmc.tar.gz) | Scalar study input decks, statepoints, summaries and source-convergence sensitivity runs |
| [fluxgan-trajectory-original.tar.gz](https://github.com/kavyawadhwa134/FluxGAN/releases/download/validation-data-v1/fluxgan-trajectory-original.tar.gz) | Original 28 OpenMC runs, raw tracks, statepoints and saved trajectory forecasts |
| [fluxgan-trajectory-holdout.tar.gz](https://github.com/kavyawadhwa134/FluxGAN/releases/download/validation-data-v1/fluxgan-trajectory-holdout.tar.gz) | Fresh 16-run holdout, raw tracks, forecasts and follow-up training checkpoints |
| [fluxgan-direct-tally-openmc.tar.gz](https://github.com/kavyawadhwa134/FluxGAN/releases/download/validation-data-v1/fluxgan-direct-tally-openmc.tar.gz) | All 306 runs with input decks, statepoints, logs, timings and extracted tallies |
| [SHA256SUMS.txt](https://github.com/kavyawadhwa134/FluxGAN/releases/download/validation-data-v1/SHA256SUMS.txt) | SHA-256 checksums of the four archives |

Download the assets you need. Each archive expands into the corresponding study paths from the repository root. Use a clean checkout for snapshot verification. Configure the nuclear-data library separately. Local cross-section path strings were removed from model XML and made relative in logs. The HDF5 statepoints, tracks and saved arrays retain their original bytes.

For example, to inspect the original tracks without re-running OpenMC, extract the original trajectory archive into the checkout and run the checkpoint verification script using the saved benchmark's Python and PyTorch versions.

    tar -xzf /path/to/fluxgan-trajectory-original.tar.gz
    python studies/07_FluxGAN_Rebuild/verify_rebuild.py

For the scalar archive, extract it from the repository root and use the matching cross-section index to recheck the saved tallies.

    tar -xzf /path/to/fluxgan-scalar-openmc.tar.gz
    python studies/01_Pin_Cell_Validation/study/verify_statepoints.py --cross-sections "$OPENMC_CROSS_SECTIONS"

The [validation documentation](validation.md) defines the outputs and explains how the held-out cases were scored.
