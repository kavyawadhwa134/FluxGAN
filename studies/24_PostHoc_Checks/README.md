# Post-hoc checks: longer-trained water, single seeds, finer energy bins

Plan: `PROTOCOL.md` (written before the runs; prompted by the results, on already-used cells; no locked verdict changes).

`python analyse.py` (NumPy, SciPy) scores the saved tallies in `tallies/` against the OpenMC references and table tallies in
`../17_VERA_Pin` and `../13_Table_Comparison`, and writes `results.json`; `analyse.txt` is its printed output. It runs no transport.

`run_checks.py ROOT OUT WORKERS` produced the tallies (`quantiles.py` makes its sub-bin edges, `quantiles.npz`). Rerunning it also
needs the track files of the test cells, which are not in this folder, and the water models in `../18_VERA_Diagnostics/water`.
`run-130.log` and `run-131.log` are the job logs. The first job's VERA tallies used the wrong cladding thickness; all VERA
tallies here come from the corrected job (131), and the frozen rerun matches the saved VERA tallies exactly.
