# FluxGAN validation

FluxGAN benchmarks two GANs against independent continuous-energy OpenMC references for a reflective, fresh-fuel light-water pin cell. The conditional GAN predicts a scalar fuel flux tally from uranium enrichment. The LSTM–GAN forecasts three recorded neutron states from five observed states. Each GAN is compared with the same generator trained without its discriminator.

| Task | Held-out result | What the comparison showed |
| --- | --- | --- |
| Fuel flux | **0.169% mean absolute percentage error (MAPE)** and **0.295% maximum error** across 12 in-range enrichments | The matched neural model also gave 0.169% MAPE, and the Gaussian process gave 0.155%. Median OpenMC reference standard error was 0.209%. |
| Neutron trajectory continuation | **0.3053 cm position RMSE** on 14,328 histories from 12 fresh runs at six in-range enrichments | The LSTM–GAN and matched LSTM gave joint energy scores of 0.176977 and 0.176974. The plain LSTM gave a lower variogram score at all six enrichments. |

Both models reproduced their targets within the scope of these tests. The held-out comparisons showed no measurable gain from adversarial training.

## Fuel flux

**Input.** Uranium-235 enrichment in weight percent. The pin geometry, fuel and cladding dimensions, moderator density and temperatures are fixed.

**Output.** The OpenMC track-length neutron flux tally integrated over energy, averaged over the fuel volume, and normalized per source particle. The example CSV reports the predicted mean in cm⁻² per source particle and the spread of generator draws. This spread has no calibrated uncertainty interpretation.

**Test design.** The scalar model used 37 training and nine validation enrichments. Checkpoints were selected on validation only. The fresh test used two independent OpenMC seeds at each of 14 distinct enrichments. Twelve conditions were inside the training range and two were outside. MAPE is the mean across cases of the absolute prediction error divided by the mean OpenMC reference, expressed as a percentage.

| Model | In-range MAPE | In-range maximum error | Edge MAPE |
| --- | ---: | ---: | ---: |
| Linear interpolation | 0.173% | 0.316% | 0.732% |
| Gaussian process | 0.155% | 0.258% | 0.304% |
| Matched neural model | 0.169% | 0.330% | 0.568% |
| Conditional GAN | 0.169% | 0.295% | 0.539% |

The OpenMC reference errors are comparable in scale to the prediction errors, and the edge test contains just two cases. The archived 99.68% figure used one comparison error in the spreadsheet summary. The table above uses case-level errors on separately seeded test cases. [Scalar metrics](../studies/07_FluxGAN_Rebuild/results/flux/metrics.csv) · [Per-case predictions and reference errors](../studies/07_FluxGAN_Rebuild/results/flux/predictions.csv) · [Spreadsheet audit](../studies/01_Pin_Cell_Validation/ictp_audit.json)

## Neutron trajectories

**Input.** Five recorded neutron states, each with position, log energy and direction cosines, plus the fuel enrichment.

**Output.** An ensemble of possible continuations. Each continuation contains three positions in cm and energies in eV. A record may represent a boundary crossing or another transport event. The task is conditional on the primary neutron track having at least three further nonterminal records.

**Test design.** The follow-up fine-tuned the GAN and plain LSTM from the same starting weights with matched training histories, minibatches and latent draws. The selected GAN caps the norm of the weighted adversarial gradient at 10% of the energy-score gradient norm. The GAN variant and its checkpoint were [locked before scoring](../studies/07_FluxGAN_Rebuild/adversarial_study/results/model_lock.json) the fresh holdout. The 14,328 in-range histories come from two independent OpenMC seeds at each of six enrichments. The 4,773 edge histories are reported separately.

| Model | Joint energy score ↓ | Variogram score ↓ | Position RMSE ↓ | Marginal 90% interval coverage |
| --- | ---: | ---: | ---: | ---: |
| Matched LSTM | 0.176974 | 0.046882 | 0.3051 cm | 79.18% |
| Selected LSTM–GAN | 0.176977 | 0.046977 | 0.3053 cm | 78.26% |
| Matched LSTM, with calibrated spread | 0.186320 | 0.049008 | 0.3037 cm | 89.66% |
| Selected LSTM–GAN, with calibrated spread | 0.186528 | 0.049046 | 0.3039 cm | 89.73% |

The energy score evaluates the ensemble's accuracy and spread over all three forecast states. The variogram score checks dependence between predicted coordinates, energies and steps. The raw GAN wins on the energy score at three of six enrichments. The paired mean difference is about +0.0000034, with a descriptive 95% enrichment-bootstrap range of −0.000079 to +0.000087. Validation-only spread adjustment brings marginal coverage close to 90% for both models and worsens both joint energy scores. [Follow-up method and training diagnostics](../studies/07_FluxGAN_Rebuild/adversarial_study/README.md) · [Held-out metrics by run](../studies/07_FluxGAN_Rebuild/adversarial_study/results/fresh_metrics.csv) · [Paired results](../studies/07_FluxGAN_Rebuild/adversarial_study/results/fresh_summary.json)

## Run or extend the benchmark

- Use the [quickstart](../README.md#clone-and-run-a-prediction) to run the two bundled checkpoints on CPU.
- Use the [reproduction guide](reproduction.md#generate-fresh-transport-data) to regenerate the OpenMC data, train models and score new holdouts. Assign entire enrichments and their transport runs to the same partition.
- Treat this as validation of one fuel tally and short track continuations for the tested pin-cell family. Reactor-level generalization, collision and material-transition consistency, and runtime improvement inside OpenMC require their own tests.
- The [direct tally benchmark](../studies/08_Direct_Tally_Surrogate/README.md) measures CPU savings for a separate Gaussian-process model with OpenMC fallback. Its timing figures apply to that model and workload.
