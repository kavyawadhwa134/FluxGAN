# Frozen VERA hybrid transfer to 900 K fuel

The VERA 1B hybrid and enrichment-interpolated table were applied without retraining to 12 new pin cells at VERA 1C conditions. Fuel temperature was 900 K and moderator and cladding temperatures were 600 K. The cells spanned 2.05–4.90 wt% enrichment, 1.156–1.394 cm pitch and 0.363–0.439 cm fuel radius. Each cell used 300,000 OpenMC fixed-source reference histories and two 60,000-history repeats per surrogate. Both methods used the same 1,440 OpenMC birth states per cell.

## Comparison with OpenMC

| Metric | Hybrid mean absolute error | Table mean absolute error | Hybrid minus table, percentage points (95% interval) | Cells favoring hybrid |
| --- | ---: | ---: | ---: | ---: |
| Fuel thermal flux | 1.60% | 2.70% | −1.11 (−1.84 to −0.33) | 9/12 |
| Total fuel absorption | 0.68% | 0.42% | +0.26 (+0.16 to +0.37) | 1/12 |
| Total fuel fission, via spectrum folding | 2.01% | 3.08% | −1.08 (−1.74 to −0.42) | 10/12 |
| All nine flux bins, secondary | 0.94% | 1.14% | −0.19 (−0.48 to +0.11) | 8/12 |

Primary endpoints are the first three rows. Each primary cell score is the absolute value of the mean signed relative error across the two repeats. The nine-bin flux score first averages absolute percentage errors over the three materials and three energy groups within a repeat. Intervals are descriptive paired cell bootstrap intervals without a multiple-comparison adjustment.

The hybrid had lower fuel thermal-flux and spectrum-folded fission error, while the interpolated table had lower fuel absorption error. The aggregate flux comparison remained unresolved. Mean signed fuel thermal-flux errors were +0.71% for the hybrid and +2.10% for the table. For absorption they were −0.56% and −0.28%, and for folded fission +1.36% and +2.60%.

OpenMC scored total fuel absorption and total fuel fission directly with track-length tallies. The surrogate absorption estimate counts terminal fuel collisions. The surrogate fission estimate uses each predicted fuel spectrum and the frozen 600 K development coefficients. Comparing with only the three directly scored nuclides included in that fold changed the hybrid-minus-table fission difference by less than 0.001 percentage points. The median relative OpenMC standard errors were 0.27% for fuel thermal flux, 0.18% for total fuel absorption and 0.21% for total fuel fission.

The test evaluates transfer to the 900 K fixed-source state on new cells. It does not estimate a temperature effect at matched geometries, test a direct surrogate fission prediction or validate multiplication. The original benchmark and 600 K follow-up files were retained and hash-checked.

- [Protocol lock](results/transfer_lock.json)
- [Direct OpenMC reference manifest](results/references.json)
- [Full numerical summary](results/summary.json)
- [Offline replay](README.md)
