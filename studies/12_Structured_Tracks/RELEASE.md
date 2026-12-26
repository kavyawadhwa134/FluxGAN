# Release and Zenodo plan

The GitHub branch provides a small, self-contained replay of the structured neutron-track study's saved results. It includes the frozen code and checkpoints, the original lock and amendment, saved evaluation JSON, and the case manifests. The replay command works from a clean checkout with Python alone.

For the first archival release:

1. Confirm the creators, contributor roles and redistribution terms for code, checkpoints and data. Record the citation metadata in `CITATION.cff`, including the author-approved name and ORCID if available. Record the licence for each released artifact.
2. Pin a tested Git commit in a versioned GitHub release. Include the replay instructions, the output of `replay_results.py --json`, and the SHA-256 manifests. Record the original simulation and training environment separately from the standard-library replay environment. Enable the repository integration before publishing a release if it should be archived automatically. [Zenodo repository integration](https://help.zenodo.org/docs/vcs/enable-repository/) · [Zenodo software metadata](https://help.zenodo.org/docs/vcs/describe-software/)
3. Inventory the retained per-origin forecasts or restart draws, trajectory arrays, statepoints, and tally artifacts. For data cleared for deposition, prepare a versioned companion archive with split membership, case order, seeds, units, formats, and checksums. Record the OpenMC version and cross-section index checksum. Document any files that must be obtained separately. Use the saved artifacts for this packaging step.
4. Verify the public archive by extracting it into an empty directory and running the replay again. Record the version DOI in the repository and cite that version in the manuscript. Cross-link the software release and any data deposit. [Archiving a GitHub release](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/)
