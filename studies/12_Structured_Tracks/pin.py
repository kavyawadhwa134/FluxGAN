"""Pin-cell geometry shared by the OpenMC runs, the ray tracer and every simulator.

Regions: 0 fuel, 1 gap (void), 2 cladding, 3 water. The cell is infinite along z.
"""
import numpy as np

GAP = 0.01
CLAD = 0.06
REGIONS = ("fuel", "gap", "clad", "water")


def radii(fuel_radius):
    r = np.asarray(fuel_radius, float)
    return np.stack([r, r + GAP, r + GAP + CLAD], -1)


def region(x, u, rad, nudge):
    p = x[:, :2] + nudge * u[:, :2]
    return (np.hypot(p[:, 0], p[:, 1])[:, None] > rad).sum(1)


def next_surface(x, u, rad, half, eps, half_z=None):
    """Distance to the next surface, and the reflecting axis (-1 for a cylinder)."""
    best = np.full(len(x), np.inf)
    axis = np.full(len(x), -1)
    a = np.maximum(u[:, 0]**2 + u[:, 1]**2, 1e-15)
    b = (x[:, :2] * u[:, :2]).sum(1)
    rr = (x[:, :2]**2).sum(1)
    for k in range(3):
        disc = b * b - a * (rr - rad[:, k]**2)
        s = np.sqrt(np.maximum(disc, 0))
        for t in ((-b - s) / a, (-b + s) / a):
            hit = (disc > 0) & (t > eps) & (t < best)
            best[hit] = t[hit]
    for k in range(3 if half_z else 2):
        h = half if k < 2 else half_z
        with np.errstate(all="ignore"):
            t = (np.sign(u[:, k]) * h - x[:, k]) / u[:, k]
        t = np.maximum(t, 0)
        hit = np.isfinite(t) & (t < best)
        best[hit] = t[hit]
        axis[hit] = k
    return best, axis


def rotate(u, mu, phi):
    """Rotate directions by polar cosine mu and azimuth phi."""
    helper = np.where(np.abs(u[:, 2:3]) < 0.9, [[0., 0., 1.]], [[1., 0., 0.]])
    e1 = np.cross(u, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(u, e1)
    s = np.sqrt(np.clip(1 - mu**2, 0, 1))
    v = mu[:, None] * u + s[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    return v / np.linalg.norm(v, axis=1, keepdims=True)
