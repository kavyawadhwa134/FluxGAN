# FluxGAN discussion preprint

The draft uses the fresh scalar and trajectory results from the recovered project. The adversarial study is the main comparison, with the earlier scalar analysis included to give the original FluxGAN question its context.

## Build

Run these commands from this directory with Python 3 and Matplotlib installed and Tectonic on PATH.

    python build_evidence.py
    tectonic FluxGAN_Discussion_Preprint.tex

The Python script reads the saved metrics and predictions under the [rebuild folder](../../studies/07_FluxGAN_Rebuild/README.md). It generates the manuscript's tables and vector figure. The generated files are included so Tectonic can also compile the draft directly without regenerating them.

## Evidence

- [Scalar flux predictions and reference errors](../../studies/07_FluxGAN_Rebuild/results/flux/predictions.csv)
- [Original trajectory comparison](../../studies/07_FluxGAN_Rebuild/results/trajectory/metrics.csv)
- [Frozen follow-up protocol](../../studies/07_FluxGAN_Rebuild/adversarial_study/protocol.json) and [checkpoint lock](../../studies/07_FluxGAN_Rebuild/adversarial_study/results/model_lock.json)
- [Fresh trajectory metrics](../../studies/07_FluxGAN_Rebuild/adversarial_study/results/fresh_metrics.csv) and [paired comparisons](../../studies/07_FluxGAN_Rebuild/adversarial_study/results/fresh_summary.json)
- [Historical spreadsheet audit](../../studies/01_Pin_Cell_Validation/ictp_audit.json)
