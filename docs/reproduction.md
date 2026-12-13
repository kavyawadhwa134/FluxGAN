# Reproducing FluxGAN

The repository includes two kinds of reproducible work. Use the bundled tables, prepared windows and locked checkpoints to inspect the saved benchmark or run inference. Create a separate experiment directory to generate fresh OpenMC references, fit new models and measure this machine's runtime.

## Replay the bundled evidence

From the repository root, install the packages in [requirements.txt](../requirements.txt) and run the examples in the [quickstart](../README.md). The saved results used Python 3.13 and PyTorch 2.12.1. Small numerical differences may occur across platforms or PyTorch versions.

For the preprint tables and vector figure, run the following from the repository root. Building the PDF also requires [Tectonic](https://tectonic-typesetting.github.io/).

    cd papers/fluxgan-validation
    python build_evidence.py
    tectonic FluxGAN_Discussion_Preprint.tex

The direct tally study includes all 306 extracted OpenMC summaries and the frozen Gaussian-process checkpoint. Its original timings are recorded in the saved comparison. To recalculate the errors from a copy of the saved checkpoint without altering those results, use the OpenMC environment below and run from the repository root.

    cd studies/08_Direct_Tally_Surrogate
    review_dir=$(mktemp -d)
    cp results/model_lock.json results/surrogate.joblib "$review_dir/"
    python benchmark.py evaluate --output "$review_dir"

The replay reads the archived CPU times for transport and measures model inference on the current machine. Use new OpenMC runs for a performance comparison on another system.

## Generate fresh transport data

Install the OpenMC executable, its matching Python API and a continuous-energy cross-section library. The archived study used OpenMC 0.15.1, build revision 'de8132a5a431660f5ff515cc7894ea0f283d3bec'. The run configurations specify the cross-section index checksum. A different executable build or nuclear-data library produces a new benchmark. [OpenMC installation](https://docs.openmc.org/en/stable/usersguide/install.html) · [Cross-section configuration](https://docs.openmc.org/en/stable/usersguide/data.html)

In the Python environment that can import OpenMC, also install [requirements.txt](../requirements.txt). From the repository root, run the following with a real cross-section index path.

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
