# Reproducing FluxGAN

The repository includes two kinds of reproducible work. Use the bundled tables, prepared windows and locked checkpoints to inspect the saved benchmark or run inference. Create a separate experiment directory to generate fresh OpenMC references, fit new models and measure this machine's runtime.

## Prerequisites

- **Inference and training.** Use Python 3.11–3.13 with the packages in [requirements.txt](../requirements.txt). The bundled prediction commands use CPU and load the checkpoints included in the clone.
- **Archived replay.** Download the archive for your study from the [data guide](data.md#download-the-original-run-files). Use tar to extract it. The saved GAN verification used Python 3.13 and PyTorch 2.12.1. Allow about 3 GB if you download and unpack all four archives, plus space for the Python environment, cross-section data and new simulations.
- **OpenMC transport.** Install both the executable and its matching Python API in the simulation environment. The benchmark used OpenMC 0.15.1, revision de8132a5a431660f5ff515cc7894ea0f283d3bec. The library must contain continuous-energy neutron tables for the pin materials and the hydrogen-in-water thermal scattering table. For the temperature sweep, use tables that bracket the requested temperatures. Exact scalar statepoint verification checks the cross-section index against the recorded checksum. [OpenMC installation](https://docs.openmc.org/en/stable/usersguide/install.html) · [Cross-section configuration](https://docs.openmc.org/en/stable/usersguide/data.html)

Before generating data, activate the OpenMC environment, install the project dependencies there, and check that the executable, Python API and data index are available.

    python -m pip install -r requirements.txt
    export OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml
    openmc --version
    python -c "import openmc; print(openmc.__version__)"
    test -r "$OPENMC_CROSS_SECTIONS"

## Replay the bundled evidence

From the repository root, install the packages in [requirements.txt](../requirements.txt) and run the examples in the [quickstart](../README.md). The saved results used Python 3.13 and PyTorch 2.12.1. Small numerical differences may occur across platforms or PyTorch versions.

The [validation documentation](validation.md) links the model results to the underlying OpenMC references and held-out metrics. The [data guide](data.md) explains how to retrieve the raw run files and saved forecasts for checkpoint verification.

The direct tally study includes all 306 extracted OpenMC summaries and the frozen Gaussian-process checkpoint. Its original timings are recorded in the saved comparison. To recalculate the errors from a copy of the saved checkpoint without altering those results, use the OpenMC environment below and run from the repository root.

    cd studies/08_Direct_Tally_Surrogate
    review_dir=$(mktemp -d)
    cp results/model_lock.json results/surrogate.joblib "$review_dir/"
    python benchmark.py evaluate --output "$review_dir"

The replay reads the archived CPU times for transport and measures model inference on the current machine. Use new OpenMC runs for a performance comparison on another system.

## Generate fresh transport data

Complete the [OpenMC setup checks](#prerequisites), then run the following from the repository root with a real cross-section index path. Record your executable build and library checksums when comparing a new benchmark with the archived one.

    export OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml
    python scripts/new_experiment.py ../FluxGAN-run
    cd ../FluxGAN-run
    python studies/07_FluxGAN_Rebuild/generate_tracks.py --cross-sections "$OPENMC_CROSS_SECTIONS" --jobs 1 --smoke

The smoke test starts one small transport run. For the full GAN study, generate the scalar training references and the original trajectory data before fitting models and evaluating the fresh holdout.

    cd studies/01_Pin_Cell_Validation
    python study/run_study.py --cross-sections "$OPENMC_CROSS_SECTIONS" --jobs 4
    cd ../07_FluxGAN_Rebuild
    python generate_tracks.py --cross-sections "$OPENMC_CROSS_SECTIONS" --jobs 4
    python prepare_tracks.py
    python evaluate_flux.py
    python train_trajectory.py
    python compare_last_state.py
    python verify_rebuild.py
    python adversarial_study/generate_fresh.py --cross-sections "$OPENMC_CROSS_SECTIONS" --jobs 4
    python adversarial_study/fit.py
    python adversarial_study/score_fresh.py

For the distinct three-tally surrogate benchmark, run from the clean experiment directory.

    cd studies/08_Direct_Tally_Surrogate
    python simulate.py --cross-sections "$OPENMC_CROSS_SECTIONS" --jobs 4
    python benchmark.py fit
    python benchmark.py evaluate
    python plot_results.py

Use separate directories for model development and frozen held-out evaluation. The scripts record the input conditions, OpenMC seeds and checkpoint hashes. Heavy raw simulation outputs and intermediate prediction arrays stay in the local experiment directory.
