# VERA Problem 1 use case: protocol

Fixed before any test cell is generated.

**Question.** Applied to the hot PWR pin of VERA Problem 1, can the structured surrogate stand in for OpenMC for
flux and reaction rates, and does the learned kernel beat a table interpolated in enrichment?

**Set-up.** Benchmark materials (fuel with U-234/236, helium gap, Zircaloy-4, 1300 ppm borated water), ENDF/B-VIII.0,
OpenMC 0.15.3, S(a,b), no resonance-scattering correction. The surrogate treats the helium gap as void. Fixed-source
comparison from the same birth states; no eigenvalue from the surrogate.

**Training.** Same recipe as the pin-cell study, at state 1B (600 K, 0.661 g/cc): 24 training and 4 validation cells,
enrichment 2-5 wt%, pitch 1.15-1.40 cm, fuel radius 0.36-0.44 cm. Three seeds, 64 epochs (water 32), validation
selects the epoch. Tables use the same training flights. No choice is made on test cells.

**Test.** (a) Primary: 20 unseen cells at state 1B. Network minus interpolated table, mean absolute error in flux,
absorption (bins with at least 1% of absorptions) and derived fission; paired t intervals at 98.33%; better if the
interval excludes zero, equivalent if within +/-0.25 points, otherwise unresolved. Step table secondary (95%).
(b) The VERA pin (3.1 wt%, 1.26 cm, 0.4096 cm) at 1B. Acceptance, per model: flux mean < 2% and worst bin < 6%;
total fuel absorption within 2%; derived fission within 2%.
(c) Descriptive, not trained on: VERA 1A, 1C (900 K fuel), 1D (1200 K fuel), and the earlier cold, unborated models
applied to 1B without retraining.
(d) Reference check: OpenMC k of VERA 1B-1D against published KENO ENDF/B-VIII.0 values.

One run. A restart after a crash keeps finished files and the same lock.
