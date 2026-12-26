"""Network and loss from stage 2, imported without its data module."""
import importlib.util
import sys
import types

from plant import HERE

stub = types.ModuleType("data"); stub.training = None
old = sys.modules.get("data"); sys.modules["data"] = stub
spec = importlib.util.spec_from_file_location("stage2_learn", HERE.parent / "stage2" / "learn.py")
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
sys.modules.pop("data")
if old: sys.modules["data"] = old
Net, loss = module.Net, module.loss
