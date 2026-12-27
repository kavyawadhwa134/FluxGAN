"""Recompute the VERA comparisons from saved tallies in a temporary directory."""
import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import types

ROOT = Path(__file__).resolve().parent


def compare(actual, expected, where="results"):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError(f"{where}: keys differ")
        for key in expected:
            compare(actual[key], expected[key], f"{where}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"{where}: lengths differ")
        for index, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{where}[{index}]")
    elif isinstance(expected, bool):
        if actual is not expected:
            raise ValueError(f"{where}: decision differs")
    elif isinstance(expected, (int, float)):
        if not math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-11):
            raise ValueError(f"{where}: {actual} != {expected}")
    elif actual != expected:
        raise ValueError(f"{where}: value differs")


def main():
    manifest = json.loads((ROOT / "replay-sha256.json").read_text())
    for name, expected in manifest.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed input: {name}")
    lock = json.loads((ROOT / "lock.json").read_text())
    repo = ROOT.parents[1]
    verified, external = [], []
    for rel, digest in lock["sha256"].items():
        path = repo / rel
        if path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed frozen input: {rel}")
            verified.append(rel)
        else:
            external.append(rel)
    with tempfile.TemporaryDirectory(prefix="fluxgan-vera-replay-") as temp:
        directory = Path(temp)
        (directory / "lock.json").write_bytes((ROOT / "lock.json").read_bytes())
        (directory / "development_sigma.npz").write_bytes((ROOT / "development_sigma.npz").read_bytes())
        shim = types.ModuleType("vera")
        shim.HERE, shim.DATA = directory, ROOT / "data"
        sys.modules["vera"] = shim
        spec = importlib.util.spec_from_file_location("vera_saved_analysis", ROOT / "analyse.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with contextlib.redirect_stdout(io.StringIO()):
            module.main()
        result = json.loads((directory / "results.json").read_text())
    compare(result, json.loads((ROOT / "results.json").read_text()))
    print(json.dumps({"verified_replay_files": len(manifest), "verified_frozen_files": len(verified),
                      "frozen_files_not_bundled": external,
                      "acceptance_VERA_1B": result["acceptance_VERA_1B"],
                      "primary_paired": [r for r in result["paired"] if r["other"] == "interpolated table"],
                      "keff": result["keff"]}, indent=2))


if __name__ == "__main__":
    main()
