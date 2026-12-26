# FluxGAN forecasting results replay

This package reproduces the reporting for the 26 December 2026 locked forecasting test. It reads saved per-run mean-square errors for the +20 s power forecast, independently recomputes the paired bootstrap intervals and Holm decisions, and regenerates the LaTeX tables and figures.

From the repository root, use Python 3.13:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r studies/14_Reactor_Forecast_Paper/requirements-replay.txt
.venv/bin/python -B studies/14_Reactor_Forecast_Paper/replay_forecast.py
```

The command prints its output directory. To choose a new directory outside this study, pass `--out /path/to/new-directory`. It writes `summary.json`, the independent verification under `independent/`, and rebuilt LaTeX and PDF files under `generated/` and `figures/`. The LaTeX must match the saved manuscript inputs byte for byte. The report lists any PDF byte differences separately because rendering can vary by platform.

The archive contains all 141 files named in the [original lock](stage6/lock.json), the [run marker](final_result/final_started.json), the [final log](final_result/fluxgan-final-124.log), and the saved contrasts. The scored CSV is stored as [gzip](stage6/final.csv.gz), and the replay checks the SHA-256 of the original decompressed bytes against the value recorded for the manuscript supplement. The preserved simulator source lives in the sibling `13_Twin_Forecast_Review` directory because the original lock includes that relative path.

The final test used 400 runs per forcing family and produced 804,800 score rows. P1, P2, P4, P5 and P6 met their criteria. P3 did not. The replay uses CPU NumPy, SciPy and Matplotlib. It neither loads model weights nor runs training, simulation or the final test. The stored scores support independent recomputation of the reported statistics. Origin-level forecast and observation series would be required to derive those scores directly.

The requirements file describes the replay environment, independently of the original test environment recorded in the lock. See the [combined release instructions](../../REPLAY_RELEASE.md) for the future software archive and companion data deposit.
