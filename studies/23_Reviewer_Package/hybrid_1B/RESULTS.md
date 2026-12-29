# VERA fuel collision outcome results

## Development diagnosis

Each column below averages two rollout repeats over six development cells. Flux MAPE includes three energy groups in three materials. The thermal flux, absorption and fission columns give signed relative errors in fuel. The fission rate is derived from the predicted spectrum using development-only group coefficients and compared with the OpenMC reaction-rate tally.

| Fuel outcomes substituted | Flux MAPE | Thermal flux | Absorption | Derived fission |
| --- | ---: | ---: | ---: | ---: |
| Frozen network | 2.00% | +4.32% | −1.18% | +4.31% |
| Termination | 1.44% | −0.37% | −0.56% | +0.21% |
| Outgoing energy | 1.85% | +3.99% | −1.26% | +4.77% |
| Scattering angle | 2.19% | +4.46% | −1.11% | +4.54% |
| Termination and outgoing energy | 1.23% | −1.22% | −0.48% | −0.39% |
| Termination and scattering angle | 1.46% | −0.58% | −0.57% | +0.23% |
| Outgoing energy and scattering angle | 1.89% | +3.83% | −1.04% | +4.53% |
| All three | 1.38% | −0.73% | −0.47% | +0.18% |

Termination gave the largest one-component reduction in flux error and accounted for most of the shift in fuel thermal flux and derived fission bias. Replacing outgoing energy gave a smaller reduction in flux error on its own and an additional reduction when paired with termination. Five cells improved under the selected pair. The descriptive paired cell bootstrap interval for the mean flux MAPE change was −1.53 to +0.31 percentage points. Six development cells provide limited precision, and these interventions cover the full incident-energy range. Their results do not isolate an individual reaction channel or a single cause at the named VERA pin.

The strict angle-only swap used the neural angle in 35.7% of surviving fuel collisions because the donor windows lacked a surviving event in the required outgoing-energy bin. Allowing a nearest-bin donor reduced fallback to 11 out of 2.12 million survivors, and gave 2.01% flux MAPE. The angle substitution with energy from the same donor also had negligible fallback and raised development error slightly compared with energy alone. The development tests provide little evidence that the angle head is the main source of the flux error.

The frozen candidate therefore uses the empirical table for the fuel termination probability and outgoing energy and uses the frozen neural angle distribution conditioned on the sampled energy. The original neural rates and cladding and water models are used throughout.

## Fresh independent comparison

The candidate, 12 cell parameters, random seeds, software and nuclear-data hashes were locked before the fresh OpenMC runs. The cells span 2.18–4.84 wt% enrichment, 1.161–1.389 cm pitch and 0.360–0.435 cm fuel radius at the VERA 1B state. All three models used the same 1,440 OpenMC birth states per cell. The reference used 300,000 fixed-source histories, and each model used two 60,000-history rollouts per cell.

| Model | Flux MAPE | Worst flux-bin error | Signed fuel thermal flux | Absolute fuel thermal flux | Absolute fuel absorption | Absolute derived fission |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen network | 2.07% | 6.32% | +4.50% | 4.50% | 1.04% | 4.50% |
| Termination and energy hybrid | 0.86% | 2.54% | −0.06% | 0.86% | 0.58% | 0.92% |
| Enrichment-interpolated table | 0.87% | 3.98% | +1.19% | 1.62% | 0.31% | 1.71% |

Absolute fuel metrics average the absolute value of the two-repeat mean error for each cell. The worst flux-bin error is the largest absolute error in any cell, group, material or repeat. The median OpenMC flux-bin standard error was 0.15% of the reference tally, and the largest was 0.33%.

The hybrid reduced mean flux MAPE by 1.21 percentage points relative to the frozen network. The paired 95% cell bootstrap interval for the reduction was 0.89–1.46 percentage points, and 11 of 12 cells improved. Compared with the interpolated table, the mean change was −0.014 percentage points, with a paired interval of −0.287 to +0.268. This test does not establish a mean flux advantage over the table. The hybrid had smaller observed fuel thermal flux and derived fission errors, while the table had smaller fuel absorption error.

These findings apply to VERA 1B fixed-source transport over the sampled pin cells. They leave performance at other temperatures, multiplication and reactor-scale accuracy untested. The old VERA benchmark and its data archive were verified against their hashes, without rerunning the original holdout.

- [Fresh protocol and candidate lock](fresh_lock.json)
- [Fresh OpenMC reference manifest](fresh_reference.json)
- [Fresh results by model](fresh_summary.json)
- [Development factorial contrasts](development_contrasts.json)
- [Angle sensitivity summary](angle_sensitivity_summary.json)
- [Offline replay instructions](README.md)
