# VERA water and collision diagnostics

These post-hoc experiments use only the original VERA training, validation and development sets. The frozen VERA pin and 20-cell benchmark results remain unchanged. The 30,000-history material substitutions are exploratory and use Monte Carlo sampling. The development cells have been examined, so a new independent test is required for a performance claim.

## Reproduction

Use the VERA study, its original training tracks and the study 12 and 13 code in their recorded relative layout. Set the study directory to the path containing `lock.json`. Use Python 3.13, NumPy 2.2.0, SciPy 1.14.1 and PyTorch 2.12.1 on CPU. The saved-results collision checks and table substitutions do not require OpenMC or a nuclear-data library.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B collision_checks.py --study "$VERA_STUDY" --out collision_validation.json
python -B rate_checks.py --study "$VERA_STUDY" --out rate_validation.json
python -B interventions.py --study "$VERA_STUDY" --out material_repeat0 --repeat 0
python -B interventions.py --study "$VERA_STUDY" --out material_repeat1 --repeat 1
python -B fuel_components.py --study "$VERA_STUDY" --out fuel_components --repeat 2
python -B train_water.py --study "$VERA_STUDY" --out water --epochs 96
python -B compare_extended.py --study "$VERA_STUDY" --water water --out extended_development
```

The rate check compares expected collisions, the sum of learned rate times flight length, to observed collisions in validation flights. The collision check samples one outcome per validation collision and computes pooled marginal Kolmogorov–Smirnov statistics conditional on survival. The material swap substitutes the table for the whole collision kernel in a single material. The fuel-component test swaps its total collision rate or its entire collision outcome, including termination, outgoing energy and angle. These are diagnostic interventions, and common initial seeds do not guarantee variance reduction when different random-number paths are consumed.

## Results

On six development cells, averaged across two independent 30,000-history repeats, the full material substitutions gave mean absolute flux errors of 2.13% for the frozen network, 1.07% with the fuel table, 2.13% with the water table and 2.36% with the cladding table. A separate 30,000-history check gave 2.63% when only the fuel rate was replaced and 1.21% when the fuel collision outcome was replaced. The fuel outcome intervention includes termination, energy and angle, so these tests do not identify a single subcomponent.

The validation-flight water thermal termination fraction was 1.67% observed and 1.48% for a sampled network prediction. Fuel thermal outgoing-energy-change KS was 0.0515 for the network and 0.0275 for the table. The samples are pooled and the estimates do not account for dependence of collisions within a transport run.

Three water models were refit for 96 epochs. Their selected outcome epochs were 36, 23 and 24. Their minimum validation outcome losses were 0.163%, 0.155% and 0.159% higher than the corresponding original models' minima. In two paired 30,000-history repeats on the six development cells, the original ensemble's mean flux error was 2.35% and 2.30%, while the extended-water ensemble's was 2.09% and 1.95%. The corresponding mean signed fuel-thermal error was 4.93% and 5.31% for the original and 1.69% and 1.74% for the extended-water model. These experiments suggest a candidate for future independent evaluation. They do not establish generalization, uncertainty bounds, or improved validation loss.

The archived reference is ENDF/B-VIII.0 with index SHA-256 5a312eab353476c7cc1bc9a56087d58a5311ff2d5ad373d6c92e940fa1207352. The matching original index was not present locally during the follow-up. All 44 available frozen inputs and the original results and training records matched their recorded hashes; the missing external index remains unverified.
