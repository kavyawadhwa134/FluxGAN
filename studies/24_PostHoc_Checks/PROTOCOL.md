# Post-hoc checks after external AI review (written before any of these runs, 29 December 2026)

All test cells here are spent. Nothing below changes a locked model, result or verdict; results are reported as post hoc, whatever they show.
Reference tallies are the saved OpenMC ones. Histories and rollout seeds follow the original runs (VERA: pin 1,000,000, cells 200,000, seed 17000+10i+0,
pin first; cold water: 200,000, seed 7000+10i+0). Every arm uses the same seed for a cell.

1. Longer-trained water networks. The three water models already refitted for 96 epochs on the VERA training data (study 18, chosen there by validation
   loss) replace the frozen water part. Score: VERA 1B pin against the original pass marks, and the 20 unseen cells against the saved interpolated table.
   Study 18 found their validation loss 0.16% higher than the frozen fits, so "longer-trained" does not mean better fitted.
2. Seed spread. Each frozen training seed (11, 12, 13) is run alone with the full history count: VERA pin and 20 cells, and the 40 in-range and 30 shifted
   cold-water cells. Report the mean over cells for each seed, their range and standard deviation.
3. Finer low-energy bins. Weights unchanged. For every outgoing-energy bin below 4 eV, a draw uses 16 sub-bins at the quantiles of the training collisions
   in that bin (per material) in place of one uniform interval in log E. Score: same cells as check 2 (frozen three-seed ensemble). Reading: if the flux
   excess below 1.5 meV and its fission contribution largely disappear, the within-bin sampling is their cause; otherwise it is not established.

A check of the pipeline: the frozen ensemble is rerun and compared with the saved tallies before any other arm is read.
