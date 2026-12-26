# New test: structured network against resampling tables on unseen pin cells

Frozen before any test cell was generated. The author approved these criteria and one run on 26 December 2026.

## Question
Does learning a collision kernel give an advantage over a table interpolated in enrichment, for flux, absorption rate and fission rate?

## Models (all already built; nothing is retrained or retuned)
Structured network (3 seeds, histories split equally); plain resampling table; enrichment-step table; enrichment-interpolated table (copied unchanged from the post-hoc script). All use the same 24 training runs.

## New cells
- In range: 40 cells, Latin hypercube over enrichment 2-5 wt%, pitch 1.15-1.40 cm, fuel radius 0.36-0.44 cm (design seed 1301, transport seeds from 91300001).
- Shifted geometry: 30 cells, pitch 1.50-1.70 cm, radius 0.30-0.34 cm (design seed 1302, transport seeds from 91400001).
- Reference: OpenMC 0.15.1, ENDF/B-VII.0, fixed source from the cell's birth states, 200,000 histories. Models: 200,000 histories each.

## Measures, one value per cell
1. Flux: mean absolute percentage error over 9 bins (3 materials x 3 energy groups).
2. Absorption: the same over bins holding at least 1% of the reference absorptions. (Total absorption is one per source neutron by construction and is not informative.)
3. Fission rate in fuel: DERIVED. Each model's 200-group fuel spectrum folded with group cross sections per atom taken from the six development runs. No model predicts fission directly. Folding OpenMC's own spectrum this way errs by 0.14% on development cells.

## Primary comparisons (in-range cells, cell is the unit)
Paired difference, network minus interpolated table, for flux, absorption and fission. Two-sided t interval at 98.33% (Bonferroni over three). Each gets exactly one verdict:
- network better: interval entirely below 0
- table better: interval entirely above 0
- equivalent: interval within +/-0.25 percentage points (reported also when one of the above holds)
- unresolved: none of these

## Secondary (criteria, reported as met or not met)
- S1 network in-range flux: mean below 2% and worst bin below 6%.
- S2 network lower flux error than the step table (95% paired interval below 0).
- S3 network shifted-geometry flux mean below 3%.
- Shifted cells: the three primary comparisons repeated, with the same verdicts, labelled secondary.

## Also reported
Per-cell errors for every model, Monte Carlo floor, energy-group errors, folding error on the reference spectrum.

## What was seen before this was written
The first track test; the post-hoc table comparison on development cells; this pilot on the same six development cells (the network was tuned on them):
flux 0.71 (network) vs 0.50 (interpolated); absorption 1.28 vs 1.78; derived fission 1.79 vs 0.90.

## Run rules
An interrupted step may be restarted under the same lock: finished files are kept and missing ones are computed from the same seeds.
Code, model files, this protocol and the development cross sections are hashed before the first test cell is generated. One run. One process at a time. Whatever the verdicts are, they are reported.
