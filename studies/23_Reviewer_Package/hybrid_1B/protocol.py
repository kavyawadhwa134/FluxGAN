"""Frozen settings for the VERA 1B outcome follow-up."""
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV_HISTORIES = 30_000
FRESH_HISTORIES = 60_000
REFERENCE_HISTORIES = 300_000
REPEATS = 2
FRESH_DESIGN = (12, 190151, 19110000)
ORIGINAL_INDEX = "5a312eab353476c7cc1bc9a56087d58a5311ff2d5ad373d6c92e940fa1207352"
ORIGINAL_LOCK = "55a6ef50fa6a1fae92ba5001bd0091a8df6b65deffcc18f135ba09944c1b3e03"
ORIGINAL_RESULTS = "f2710652d0da553211aaa541b376bfb76f605fe2a3ca88f94302b5a1dc75ed9e"
ARMS = {
    "+".join(name for name, enabled in zip(("termination", "energy", "angle"), bits) if enabled)
    or "network": bits
    for bits in product((False, True), repeat=3)
}


def digest(path):
    with path.open("rb") as f:
        import hashlib
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def code_hashes():
    return {name: digest(HERE / name) for name in ("components.py", "protocol.py", "evaluate.py", "reference.py")}


def check_lock(study, out):
    lock = read(out / "fresh_lock.json")
    if code_hashes() != lock["code"] or digest(study / "lock.json") != lock["original_lock"]:
        raise ValueError("Fresh protocol code or archived study lock has changed.")
    return lock


def import_study(study):
    import sys
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(study))
    import vera
    return vera


def fresh_cases(vera):
    vera.SETS["fresh"] = FRESH_DESIGN
    cases = vera.design("fresh")
    key = lambda c: (c["enrichment"], c["pitch"], c["fuel_radius"])
    previous = [c for name in ("train", "validation", "develop", "test", "vera") for c in vera.design(name)]
    if {key(c) for c in cases} & {key(c) for c in previous}:
        raise ValueError("Fresh geometry and enrichment parameters overlap an original case.")
    if len({key(c) for c in cases}) != len(cases):
        raise ValueError("Fresh design contains duplicate cells.")
    occupied = {c["seed"] + offset for c in previous for offset in (0, 901)}
    if occupied & {c["seed"] + offset for c in cases for offset in (0, 901)}:
        raise ValueError("Fresh OpenMC seeds overlap the original design.")
    return cases


def path_guard(study, out):
    if out.is_relative_to(study.parent.parent):
        raise ValueError("Output must be outside the archived VERA study.")
    if digest(study / "lock.json") != ORIGINAL_LOCK or digest(study / "results.json") != ORIGINAL_RESULTS:
        raise ValueError("Archived lock or results do not match the original hashes.")
