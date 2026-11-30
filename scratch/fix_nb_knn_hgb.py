"""Quick fix: add lr definition to ROC cell in 08_model_C_knn.ipynb."""
import json, pathlib

ROOT = pathlib.Path(r"c:\Users\H P\cairogo-ride-failure-prediction")
nb_path = ROOT / "notebooks" / "08_model_C_knn.ipynb"

with open(nb_path, encoding="utf-8") as f:
    nb = json.load(f)

code_cells = [(i, c) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]

# Cell index 10 defines LR (Logistic Regression)
# Cell index 10 is the comparison cell, cell index 13 is the ROC cell
# Check what's currently in the comparison cell (code #9 = LR+HGB+MLP) 
# and ROC cell (code #13)

# The issue: in the original build, LR was in code cell #9 (nb[20]) 
# but after fix it's still in nb[20] - check
for idx, (i, c) in enumerate(code_cells):
    src = "".join(c["source"])
    if "Logistic" in src or "lr =" in src:
        print(f"Code #{idx} (nb[{i}]): has LR code")
        print(src[:200])
        print("---")
