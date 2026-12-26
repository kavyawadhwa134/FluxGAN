# Changes after the freeze

1. **26 December 2026, before any holdout score was viewed.** `oracle.py` stopped on `holdout_03`: two histories came from one duplicated OpenMC source neutron, so their forecast origins were identical. `oracle_duplicates.py` lets them share one set of restarts. No locked file changed, and no model, metric or claim changed.
