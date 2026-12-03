import json, pathlib

nb = json.loads(pathlib.Path(r"c:\Users\H P\cairogo-ride-failure-prediction\notebooks\08_model_C_knn.ipynb").read_text(encoding="utf-8"))
for idx in [12, 13, 14, 21, 22, 27, 28]:
    c = nb["cells"][idx]
    print(f"=== Cell {idx} ({c['cell_type']}) ===")
    print("".join(c["source"]))
    if c.get("outputs"):
        print("--- Outputs ---")
        for o in c["outputs"]:
            if "text" in o:
                print("".join(o["text"]))
            if "ename" in o:
                print(f"ERR: {o['ename']} - {o.get('evalue')}")
