import json, pathlib

nb = json.loads(pathlib.Path(r'c:\Users\H P\cairogo-ride-failure-prediction\notebooks\07_feature_pipeline.ipynb').read_text(encoding='utf-8'))
code_cells = [(i, c) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']

# Print cells 0-8 in full to understand the pipeline
for idx, (i, c) in enumerate(code_cells):
    src = ''.join(c['source'])
    print(f'\n{"="*60}')
    print(f'=== Code cell #{idx} (nb index {i}) ===')
    print(src)
