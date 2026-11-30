"""Run all code cells of 08_model_C_knn.ipynb via exec()."""
import json, os, pathlib, sys, traceback
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for headless run

ROOT = pathlib.Path(r"c:\Users\H P\cairogo-ride-failure-prediction")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT / "notebooks")

nb_path = ROOT / "notebooks" / "08_model_C_knn.ipynb"
with open(nb_path, encoding="utf-8") as f:
    nb = json.load(f)

ns = {"__name__": "__main__"}
errors = []

for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    if not src.strip():
        continue
    try:
        exec(compile(src, f"<cell {i}>", "exec"), ns)
        print(f"Cell {i}: OK")
    except Exception as e:
        print(f"Cell {i}: ERROR — {e}")
        traceback.print_exc()
        errors.append((i, str(e)))

print("\n=== DONE ===")
if errors:
    print(f"ERRORS in cells: {[e[0] for e in errors]}")
else:
    print("All cells executed successfully ✅")
