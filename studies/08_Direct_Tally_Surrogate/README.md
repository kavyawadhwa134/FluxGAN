# Direct fuel tally surrogate

This benchmark measures the query count at which a trained surrogate pays back its OpenMC data and calibration costs. Each query asks for two neutron flux integrals and a fission reaction-rate density from a single fresh-fuel pin cell. The hybrid solver runs the same OpenMC job as the direct solver whenever its surrogate declines a query.

## Results

All 306 fresh OpenMC jobs completed. The table compares the OpenMC tier selected on calibration with the hybrid policy on the held-out states. Each pass requires all three errors to fit the tolerance with the reference uncertainty margin.

| Workload | Tolerance | Active histories in direct OpenMC | Direct passes | Hybrid passes | Surrogate answers | Mean CPU seconds, direct → hybrid | First projected saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| In range | 2% | 72,000 | 23/24 | 23/24 | 3/24 | 11.09 → 9.66 | 676 queries |
| In range | 3% | 12,000 | 24/24 | 24/24 | 17/24 | 3.37 → 0.97 | 405 queries |
| Mixed, 10/34 lower-density cases | 2% | 72,000 | 33/34 | 33/34 | 3/34 | 11.30 → 10.29 | 958 queries |
| Mixed, 10/34 lower-density cases | 3% | 12,000 | 31/34 | 31/34 | 17/34 | 3.43 → 1.74 | 574 queries |

At 1%, the reference-aware test yielded no qualifying direct tier on calibration. The GP without its uncertainty gate passed 11/24 interior tests at 1% and 24/24 at 2%. Its maximum discrepancies from the reference point estimates were 0.69% for thermal flux, 0.26% for above-thermal flux, and 0.54% for fission density. Median OpenMC reference standard errors were 0.30%, 0.12%, and 0.28%, respectively. The tighter error claim is sensitive to that statistical resolution.

All 10 lower-density states used OpenMC. The 72,000-history tier passed 10/10 there at 2%. The 12,000-history tier passed 7/10 there at 3%, even though the overall mixture cleared the observed 90% criterion. The separately tested 36,000-history tier passed 10/10 in that subgroup at 3%.

The cost projection includes 16.17 CPU minutes for training, calibration and fitting. Held-out references are separately accounted for. The break-even counts apply to the observed workload mix and the tested OpenMC budgets on this machine. The small holdout gives a benchmark pass rate with substantial sampling uncertainty. Several fitted GP length scales reached the optimizer's upper bound, so the fitted length scales should not be interpreted as measured physical sensitivities.

[Cost chart](results/compute_crossover.png) · [Compute comparison](results/compute_comparison.csv) · [Per-case errors](results/case_results.csv) · [Standalone GP predictions](results/surrogate_predictions.csv) · [Reference diagnostics](results/reference_diagnostics.csv)

## Transport and targets

The benchmark inherits the recovered fixed, reflective pin geometry from [run_openmc.py](../01_Pin_Cell_Validation/run_openmc.py). Fresh fuel enrichment, moderator density, and fuel temperature vary. Cladding and water temperatures are fixed at 294 K. The solver uses continuous-energy eigenvalue transport, tabulated temperature interpolation, and track-length estimators. Two fuel-cell flux bins cover 0–0.625 eV and 0.625 eV–20 MeV. Each is divided by the fuel volume and reported per source particle in cm⁻². The energy-integrated fuel fission tally is also divided by the fuel volume and is expressed in fissions per source particle per cm³. All costs and errors refer to those same three quantities. [OpenMC tally specification](https://docs.openmc.org/en/stable/io_formats/tallies.html) · [OpenMC temperature settings](https://docs.openmc.org/en/stable/io_formats/settings.html)

[protocol.json](protocol.json) defines the seeded design. Training uses a 36-state Latin hypercube and 60,000 active histories per state. Independent uniform draws supply 20 calibration and 24 interior test states over 2.5–5 wt% enrichment, 0.82–0.997 g/cm³ moderator density, and 450–900 K fuel temperature. Another 10 independently drawn test states have moderator densities of 0.69–0.79 g/cm³. Each calibration and test state has two independent 96,000-active-history reference runs and separately seeded direct runs at 12,000, 36,000, and 72,000 active histories. There are 25 inactive batches at every budget, with the budget-specific particles per batch listed in the protocol.

## Error and compute accounting

For each case, the maximum absolute relative error across the three tallies determines whether it meets 1%, 2%, or 3%. The reference is the mean of two independent OpenMC estimates. Its standard error combines the two reported standard errors in quadrature and divides by two. To pass the primary comparison, the error must fit the tolerance even at the worst endpoint of a simultaneous 95% reference interval. The interval uses Student-t bounds with 95 degrees of freedom and a Bonferroni correction across the three outputs. The intervals depend on OpenMC's batch standard errors and their adequacy for the source correlations. Point-only pass counts and reference-ambiguous cases are also recorded.

The direct tier at each tolerance is the fastest mean CPU cost among those that pass at least 90% of calibration cases. The benchmark freezes that choice before scoring the test cases. A compute crossover is counted only when both methods meet the same 90% observed pass threshold on the indicated holdout; the two observed rates can differ. Within each homogeneous test population, exact binomial confidence intervals show sampling uncertainty. The deliberately stratified combined workload is reported at its observed composition.

The surrogate fits one Gaussian process per log-transformed tally, with the training estimates' Monte Carlo variances used as observation noise. The gate checks a joint bound on all three outputs based on the calibration residuals, including the Monte Carlo reference interval. The multiplier is the conformal order statistic at the specified 10% miscoverage level for in-range cases. Coverage among the accepted cases is assessed separately. Queries outside the declared training box go directly to OpenMC.

OpenMC runs use one thread, with up to seven simulations in parallel on an Apple M2. Query CPU time includes XML generation, OpenMC process CPU time, and tally readback. The surrogate gate is measured on one thread with its model already loaded, including the domain check and prediction. A hybrid query pays that gate cost plus the measured direct cost for its state if it falls back. The one-time hybrid cost includes training and calibration simulations, GP fitting, and calibration calculations. Direct-only queries start with zero setup cost in this comparison. The held-out validation simulations and the saved model's disk load time are separate from query cost. The first saving query is the first integer beyond one-time cost divided by the difference in mean query costs. It projects the measured mix of queries under the same hardware and OpenMC process setup.

## Reproduce

The cloned repository includes extracted run summaries, the frozen model, and benchmark tables. For fresh OpenMC timings, follow the [reproduction guide](../../docs/reproduction.md) and run these commands in a clean experiment directory.

Use the recovered OpenMC Python environment with NumPy, SciPy, scikit-learn, joblib, and threadpoolctl installed, plus the OpenMC executable on PATH. Set OPENMC_CROSS_SECTIONS to the path to the local cross-section index or pass it to the first command.

    python simulate.py --cross-sections /path/to/cross_sections.xml --jobs 7
    python benchmark.py fit
    python benchmark.py evaluate
    python plot_results.py

The simulator writes XML, logs, statepoints, tally data, and timing to its output directory. The repository snapshot includes the extracted tally data and timing in [data/runs](data/runs). [data/provenance.json](data/provenance.json) records the binary, nuclear data checksums, and run settings. The fit stores the GP checkpoint and a lock containing the calibration decisions and hashes. The evaluation produces the per-case errors, the reference diagnostics, the ungated predictions for interior states, and the compute comparison in [results](results).
