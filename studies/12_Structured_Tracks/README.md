# Structured neutron-track model

Tests whether a learned model reproduces OpenMC neutron tracks when flight geometry is built in. Straight-line flight and surface crossings are ray traced. Small networks learn the collision rate, termination, outgoing energy and scattering angle for each material. They receive no nuclear data, nuclide identities or collision kinematics.

## Replay the published results

From the repository root, run with Python 3.10 or newer:

```sh
python3 studies/12_Structured_Tracks/replay_results.py
python3 studies/12_Structured_Tracks/replay_results.py --json > track-replay.json
```

The replay uses only the Python standard library. It verifies SHA-256 hashes of the frozen code and model files and of the saved replay inputs. It reconstructs each overall fair energy score from the saved collision-stratum means and counts, recomputes the flux error in every cell and bin from the paired saved tallies, and checks the five claim decisions. The pre-test freeze and the later replay-input checksums document two different stages of the study.

Saved inputs include the [evaluation records](results/), the [case manifests](results/cases/), and the [post-freeze amendment](AMENDMENTS.md). The replay operates at the aggregate-results level. Per-origin draws, transport tracks and statepoints are needed to recompute energy scores directly from trajectories. No model is loaded and no OpenMC job is started.

## Final test

Models, code and five claims were locked in [lock.json](results/lock.json) before the holdout was generated. All five passed ([results](results/holdout_claims.json)). One change was needed after the lock; see [AMENDMENTS.md](AMENDMENTS.md).

| Model | In-range cells: forecast score | In-range flux error, mean / worst | Shifted cells: forecast score | Shifted flux error, mean / worst |
|---|---:|---:|---:|---:|
| OpenMC restart | 0.1015 | reference | 0.1673 | reference |
| **Structured network** | **0.1013** | **0.80% / 3.3%** | **0.1676** | **0.61% / 2.0%** |
| Resampling table by enrichment | 0.1022 | 1.76% / 7.6% | 0.1681 | 1.72% / 7.4% |
| Resampling table | 0.1020 | 5.91% / 36.8% | 0.1685 | 5.16% / 31.9% |
| Network with ray-traced points | 0.1045 | cannot be chained | 0.1789 | cannot be chained |
| LSTM | 0.1152 | cannot be chained | 0.1910 | cannot be chained |
| Ray trace, no collisions | 0.2091 | | 0.5875 | |

Eight in-range and four shifted cells; 3,999 and 2,000 forecast origins with 40 draws each. Lower scores are better. The score is the fair energy score of the next three records. Flux error covers nine bins (fuel, cladding and water; thermal, epithermal and fast) from 90,000 complete histories per cell, against 200,000 in OpenMC. Shifted cells have pitch 1.50-1.70 cm and fuel radius 0.30-0.34 cm; training used 1.15-1.40 and 0.36-0.44.

## How to read the five claims

| Claim | Structured network | Also passed by |
|---|---|---|
| 1. Forecast score within 0.002 of OpenMC | passed | both tables |
| 2. LSTM at least 0.01 worse | passed (0.014, 0.023) | not applicable |
| 3. In-range flux below 2% mean and 6% worst | passed | neither table |
| 4. Better flux than the locked enrichment table | passed | not applicable |
| 5. Shifted-geometry flux below 3% | passed | enrichment table |

- **Claim 4 is limited to the locked table**, which uses four enrichment steps. After the test, a table interpolated in enrichment matched the network on the six development cells (0.75% against 0.73%). A neural network is not shown to be necessary.
- **Claim 2 measures built-in geometry.** In range, the whole LSTM gap comes from windows without a collision. It is not evidence of better learned collision physics.
- **The shifted cells test geometry transfer.** The learned parts see only material, energy and enrichment, which stayed within the training range.

On the original FluxGAN holdouts, examined before, the structured network scores 0.084 and 0.088. A resampling table trained on the same windows scores 0.085 and 0.089, ray tracing alone 0.133 and 0.143, and the published LSTM 0.178 and 0.177.

## Limits

- Thermal fuel flux is about 1.7-3.3% low near the ends of the enrichment range and close to unbiased in the middle. The likely cause is learned fuel absorption that curves with enrichment where the library value is linear.
- The networks were given pitch, radius and enrichment, but not the ray tracing.
- LSTM: two seeds, 100 epochs, best epochs 95 and 81. No GAN arm was run here.
- Fresh fuel, cold water at one density, ENDF/B-VII.0, one infinite pin. No reactor-level claim.
- No speedup is claimed: sampling these collisions directly in OpenMC is already cheap.
- The study was committed after the holdout was scored, so the lock time rests on local file records.

## Original experiment workflow

Set the cross-section path explicitly with `--cross-sections`. In order: `transport.py --sets train validation develop`, `fit_kernel.py` per seed and material, `merge.py`, `sequence.py`, `freeze.py`, `transport.py --sets holdout holdout_shift`, `oracle_duplicates.py`, `tally.py`, `evaluate.py --histories 90000`. `score_existing.py` covers the original holdouts. Generated tracks stay in `data/`, which git ignores.

See the [release and Zenodo plan](RELEASE.md) for the long-term archive.
