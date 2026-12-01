import json, pathlib, sys

ROOT = pathlib.Path(r"c:\Users\H P\cairogo-ride-failure-prediction")
sys.path.insert(0, str(ROOT))

nb = json.loads((ROOT / "notebooks" / "08_model_C_knn.ipynb").read_text(encoding="utf-8"))
ns = {}

for idx in [2, 4, 6, 8, 10, 12, 14]:
    src = "".join(nb["cells"][idx]["source"])
    print(f"Executing cell {idx}...")
    try:
        exec(src, ns)
        print(f"Cell {idx} SUCCESS")
    except Exception as e:
        print(f"Cell {idx} FAILED: {type(e).__name__}: {e}")
        break
