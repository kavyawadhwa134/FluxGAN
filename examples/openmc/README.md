# Example OpenMC input decks

Each XML file is an exported model from a recorded OpenMC run. Set OPENMC_CROSS_SECTIONS to the path to your continuous-energy cross_sections.xml. Copy the chosen file into an empty directory as model.xml, then run the following command in that directory.

    openmc -s 1

| Input file | Recorded run |
| --- | --- |
| [scalar-flux.xml](scalar-flux.xml) | Blocked scalar training case study_000, seed slot 1 |
| [neutron-tracks.xml](neutron-tracks.xml) | Original trajectory test case pin_355, seed 80913551 |
| [trajectory-holdout.xml](trajectory-holdout.xml) | Follow-up trajectory test case pin_372, seed 81170041 |
| [direct-tallies.xml](direct-tallies.xml) | Direct-tally interior_01 with 36,000 active histories |

See [data and generation](../../docs/data.md) for the case manifests, scripts, raw run files and prepared datasets.
