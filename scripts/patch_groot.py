"""groot-trees 0.0.17 imports numpy.lib.function_base (removed in numpy 2); patch the import in place."""
import importlib.util, pathlib
spec = importlib.util.find_spec("groot")
p = pathlib.Path(spec.submodule_search_locations[0]) / "model.py"
s = p.read_text()
if "from numpy.lib.function_base import iterable" in s:
    p.write_text(s.replace("from numpy.lib.function_base import iterable", "from numpy import iterable"))
    print("patched", p)
