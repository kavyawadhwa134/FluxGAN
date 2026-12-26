# FluxGAN

FluxGAN studies adversarial learning for neutron flux and short trajectory prediction. It uses continuous-energy OpenMC references for a fixed fresh-fuel light-water pin cell and compares each GAN with a matched model trained without its discriminator.

[Validation documentation](docs/validation.md) · [Data and generation](docs/data.md) · [Reproduction guide](docs/reproduction.md)

## Replay the two frozen studies

Rebuild the [structured neutron-track results](studies/12_Structured_Tracks/README.md) and [reactor power forecasting results](studies/14_Reactor_Forecast_Paper/README.md) from saved files. See the [combined release instructions](REPLAY_RELEASE.md).

## Prerequisites

| What you want to do | What you need |
| --- | --- |
| Run the bundled GAN predictions | Git, Python 3.11–3.13 with pip and venv, and the packages in [requirements.txt](requirements.txt). A CPU is sufficient. |
| Verify archived results | The relevant [data archive](docs/data.md#download-the-original-run-files), tar, and the [recorded software versions](docs/reproduction.md#prerequisites) for exact checkpoint replay. Scalar statepoint verification also uses the OpenMC Python API and the matching cross-section index. |
| Generate fresh simulations | The OpenMC executable and matching Python API, plus a continuous-energy HDF5 nuclear-data library. Set OPENMC_CROSS_SECTIONS to the library's cross_sections.xml file. |

See the [setup checks](docs/reproduction.md#prerequisites) before starting a transport run.

## Clone and run a prediction

    git clone https://github.com/kavyawadhwa134/FluxGAN.git
    cd FluxGAN
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

Run the scalar GAN and the selected LSTM–GAN from the repository root.

    mkdir -p outputs
    python studies/07_FluxGAN_Rebuild/predict_flux.py --enrichment 3.55 3.85 4.10 --output outputs/flux_predictions.csv
    python studies/07_FluxGAN_Rebuild/adversarial_study/predict.py --prefix studies/07_FluxGAN_Rebuild/example_observed_prefix.csv --enrichment 3.55 --output outputs/trajectory_predictions.csv

The flux output is energy-integrated and volume-averaged over the fuel, per source particle. The trajectory script samples the next three recorded positions and energies from five observed states. Use a new output filename for each run.

## Results

| Experiment | Held-out result | Comparison |
| --- | --- | --- |
| Conditional GAN for scalar fuel flux | **0.169% MAPE** and **0.295% maximum error** at 12 in-range enrichments | Matched neural model 0.169% MAPE, Gaussian process 0.155%, median reference SE 0.209% |
| LSTM–GAN for short trajectories | **0.3053 cm position RMSE** across 14,328 interior histories from 12 OpenMC runs | Joint energy score 0.176977 versus 0.176974 for the matched plain LSTM. The plain LSTM also gave lower variogram scores. |
| Direct tally surrogate with OpenMC fallback | At 3% tolerance, both methods passed 24/24 in-range cases. Mean CPU time dropped from 3.37 to 0.97 s/query. | Separate Gaussian-process study. Projected crossover at 405 queries after training and calibration costs. |

The measured GAN errors describe agreement with the OpenMC references under these study conditions. Neither GAN showed a measurable advantage over its matched model. [Scalar metrics](studies/07_FluxGAN_Rebuild/results/flux/metrics.csv) · [Trajectory follow-up](studies/07_FluxGAN_Rebuild/adversarial_study/README.md) · [Direct tally benchmark](studies/08_Direct_Tally_Surrogate/README.md)

## Repository layout

| Path | Contents |
| --- | --- |
| [studies/01_Pin_Cell_Validation](studies/01_Pin_Cell_Validation/) | Shared OpenMC pin model, blocked enrichment study, scalar training references and archived accuracy audit |
| [studies/07_FluxGAN_Rebuild](studies/07_FluxGAN_Rebuild/) | GAN inference and training, example inputs, prepared data, validated checkpoints and adversarial ablation |
| [studies/08_Direct_Tally_Surrogate](studies/08_Direct_Tally_Surrogate/) | Separate three-tally Gaussian-process surrogate and cost comparison |
| [docs/validation.md](docs/validation.md) | Model inputs and outputs, fresh OpenMC evaluation, benchmark results and limitations |
| [docs/data.md](docs/data.md) | Data generators, manifests, prepared datasets and downloads for the original OpenMC runs |
| [examples/openmc](examples/openmc/) | Complete OpenMC example inputs for each study |
| [docs/reproduction.md](docs/reproduction.md) | Exact snapshot replay, fresh-run setup and provenance |
| [scripts/new_experiment.py](scripts/new_experiment.py) | Copies study code and case designs into a clean workspace outside the clone |

The study directory names match the original archived run manifests. The older notebooks and checkpoint sweep are available at the [previous main commit](https://github.com/kavyawadhwa134/FluxGAN/tree/b6587ff690a1ba4d2991721868c5e6f91453e960). Raw HDF5 tracks and statepoints are available through the [data release](https://github.com/kavyawadhwa134/FluxGAN/releases/tag/validation-data-v1).
