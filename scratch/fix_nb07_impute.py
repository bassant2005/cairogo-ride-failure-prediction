"""Rebuild 07_feature_pipeline.ipynb with the missing imputation step fixed."""
import json, pathlib

ROOT = pathlib.Path(r"c:\Users\H P\cairogo-ride-failure-prediction")
nb_path = ROOT / "notebooks" / "07_feature_pipeline.ipynb"

with open(nb_path, encoding="utf-8") as f:
    nb = json.load(f)

def code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src}
def md(src):   return {"cell_type":"markdown","metadata":{},"source":src}

# Insert missing imputation cell after engineer_features (nb index 13 = code cell #6)
# and add rating_median line before imputation
# Also fix cell 10 (rating_median undefined)

# Find the nb index of the engineer_features cell (nb[13]) and the check cell (nb[15])
# We need to insert TWO new cells between nb[13] and nb[15]:
#   1. Compute rating_median  (code)
#   2. Call apply_missing_imputation for train, val, hold  (code)

imputation_cells = [
    md("## Step 6b — Imputation (fit rating_median on train only)"),
    code(
        "# Compute train median BEFORE imputing val/holdout\n"
        "rating_median = float(trips['rating_avg'].median())\n"
        "print(f'rating_avg train median: {rating_median:.4f}')\n"
        "\n"
        "trips   = apply_missing_imputation(trips,   rating_median)\n"
        "val_raw = apply_missing_imputation(val_raw, rating_median)\n"
        "hold    = apply_missing_imputation(hold,    rating_median)\n"
        "\n"
        "print('Missing after imputation:')\n"
        "check_cols = ['weather','rating_avg','customer_tenure_days','driver_tenure_days',\n"
        "              'pickup_zone_type','pickup_has_metro']\n"
        "print(trips[check_cols].isna().sum())\n"
    ),
]

# Find the index in nb['cells'] where the engineer_features code cell ends (nb index 13)
# and where the check cell starts (nb index 15)
# We'll insert the new cells right after index 13 (the md "## Step 6" is at 12, code at 13)
# After insertion, the check cell moves to nb[17] etc.

insert_after_nb_idx = 13   # after engineer_features code cell
new_cells = nb["cells"][:insert_after_nb_idx+1] + imputation_cells + nb["cells"][insert_after_nb_idx+1:]
nb["cells"] = new_cells

# Also fix the last code cell: replace `rating_median` standalone ref with the already-defined var
# It's used in feature_meta dict — it's now defined earlier so no change needed.

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"Notebook fixed: {nb_path}")
print(f"Total cells now: {len(nb['cells'])}")
