import json, pathlib

nb = json.loads(pathlib.Path(r"c:\Users\H P\cairogo-ride-failure-prediction\notebooks\08_model_C_knn.ipynb").read_text(encoding="utf-8"))
for idx, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    first_line = src.split("\n")[0] if src else ""
    print(f"Cell {idx} ({c['cell_type']}): {first_line[:80]}")
