"""Causality and consistency checks for everything new in stage 6."""
import numpy as np
from common6 import *

pr, centre = load_prior(), window_centre()
d = plants(range(1210000, 1210008), "step", "structural")
pk, fut = d["packets"]["poor"], ahead(d["rod"], ORIGINS[3:4])
o = ORIGINS[3]
bad = pk.copy(); bad[:, o + 1:, :3] = 1e4
for name, fn in (("codex filter", lambda z: codex_filter(z, [o], fut, .3, .003)), ("window fit", lambda z: window_fit(z, [o], fut.reshape(-1, 20), 10., centre)),
                 ("trend", lambda z: trend_rod(z, [o])), ("estimating", lambda z: filter_forecast("estimating", dict(bias_sd=1., walk=.003), z, [o], fut.reshape(-1, 20), pr))):
    a, b = fn(pk), fn(bad)
    assert np.array_equal(a, b) and np.isfinite(a).all(), name
    signal, unit = (d['rod'], 'rod percentage points') if name == 'trend' else (d['clean'], 'power percentage points')
    truth = ahead(signal, [o]).reshape(-1, 20)
    error = np.sqrt(np.mean((a.reshape(-1, 20)[:, -1] - truth[:, -1])**2))
    print(f"{name:14s} passed future-input check, 20 s RMSE {error:.3f} {unit}")
for kind in ("poison", "outside", "conductance only"):
    q = plants(range(1210000, 1210004), "sine", kind)
    print(f"{kind:18s} power {q['clean'].min():.1f}-{q['clean'].max():.1f}")
