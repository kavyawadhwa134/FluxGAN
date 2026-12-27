# VERA Problem 1 saved-results replay

Rebuild the fixed-source VERA 1B comparisons and 20-cell paired intervals from the saved tallies, and verify them against the recorded results.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r studies/17_VERA_Pin/requirements-replay.txt
.venv/bin/python -B studies/17_VERA_Pin/replay.py > vera-replay.json
```

The replay runs on a local CPU using saved NPZ tallies. It checks the bundled inputs and every frozen file present in the checkout, then recomputes the pin metrics, acceptance criteria and paired comparisons using the original analysis code. Its JSON lists the frozen training tracks and nuclear-data index that are not bundled. No frozen test is rerun. The fixed-source surrogate does not calculate an eigenvalue. The OpenMC eigenvalue numbers are reported from the saved run record.

The original frozen code, three combined and nine per-material checkpoints, development cross sections, case manifests, saved tallies and protocol are included. The original run used OpenMC 0.15.3 and ENDF/B-VIII.0. The replay was checked using Python 3.13, NumPy 2.2.0 and SciPy 1.14.1. The nuclear-data library and training tracks are needed for regeneration or retraining. The [VERA raw evidence archive](https://github.com/kavyawadhwa134/FluxGAN/releases/tag/neutron-track-evidence-v1) provides the retained tracks, inputs, and statepoints. Extract it into the repository root. Obtain the ENDF/B-VIII.0 library separately and verify its index against the original lock.

The VERA 1B network failed the pre-set flux and derived-fission marks. The interpolated table passed them. On the 20 unseen cells it had lower errors than the network in all three locked comparisons. These are comparisons against OpenMC on fixed-source pin cells.
