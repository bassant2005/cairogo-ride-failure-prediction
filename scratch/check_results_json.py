import json, pathlib

ROOT = pathlib.Path(r"c:\Users\H P\cairogo-ride-failure-prediction")
res = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
print("knn_scaling:", res.get("knn_scaling"))
print("validation:", res.get("validation", {}).get("knn"))
