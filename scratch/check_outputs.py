import json, pathlib

nb = json.loads(pathlib.Path(r"c:\Users\H P\cairogo-ride-failure-prediction\notebooks\08_model_C_knn.ipynb").read_text(encoding="utf-8"))
for idx, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code" and c.get("outputs"):
        for o in c["outputs"]:
            if "ename" in o:
                print(f"Cell {idx} error: {o['ename']} - {o.get('evalue')}")
            elif "text" in o:
                print(f"Cell {idx} output: {''.join(o['text'])[:100]}")
