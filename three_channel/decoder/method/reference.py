"""Run the pinned msSAME authors' notebook function with equivalent batched TDCA scoring."""
import ast
import importlib
import json
import sys
from sklearn.model_selection import LeaveOneOut, ShuffleSplit


def author_function(src,dataset="Benchmark"):
    sys.path.insert(0, str(src.resolve()))
    tb = importlib.import_module("toolbox1")
    nb = json.loads((src/f"demo_msSAME_{dataset}.ipynb").read_text(encoding="utf8"))
    function="benchmark_TDCAmssame" if dataset=="Benchmark" else "BETA_TDCAmssame"
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.FunctionDef) and node.name == function:
                mod = ast.Module(body=[node], type_ignores=[])
                env = dict(vars(tb), LeaveOneOut=LeaveOneOut, ShuffleSplit=ShuffleSplit)
                exec(compile(mod, str(src), "exec"), env)
                return env, tb
    raise KeyError("author function")
