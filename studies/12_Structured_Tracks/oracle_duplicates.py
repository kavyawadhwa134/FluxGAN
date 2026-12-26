"""Run oracle.py when a case holds duplicated source neutrons (same command-line options).

OpenMC can copy a banked fission site, giving two histories the same state at a forecast origin. The locked
oracle.py stops there because restarts are matched by state. Such origins have the same conditional
distribution, so they share one set of restarts. Nothing else changes.
"""
import numpy as np
import oracle

original = oracle.one


def one(job):
    case, c, idx, state, lib, exe = job
    key = np.round(np.c_[state[:, :3], state[:, 4:]], 7)
    _, first, group = np.unique(key, axis=0, return_index=True, return_inverse=True)
    group = group.ravel()
    order = np.sort(first)
    if len(order) < len(idx):
        print(case["case"], len(idx) - len(order), "duplicated origin(s)")
    if not np.array_equal(state[first[group]], state):
        raise ValueError("Origins with one key differ in energy or beyond rounding.")
    got, draws = original((case, c, idx[order], state[order], lib, exe))
    found = {int(i): d for i, d in zip(got, draws)}
    keep = [j for j in range(len(idx)) if int(idx[first[group[j]]]) in found]
    return idx[keep], np.stack([found[int(idx[first[group[j]]])] for j in keep])


if __name__ == "__main__":
    oracle.one = one
    oracle.main()
