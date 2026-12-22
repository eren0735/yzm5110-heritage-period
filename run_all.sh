#!/usr/bin/env bash
# Full evaluation. Every number in the report comes from files this script writes.
# Expects data/raw/ (the Roboflow export, no augmentation) and data/labels.csv (checked by hand).
set -euo pipefail
python -c "import torch,sys; ok=torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'NONE'); sys.exit(0 if ok or '${ALLOW_CPU:-}' else 1)" || { echo "No GPU: switch the Colab runtime to GPU (or set ALLOW_CPU=1)."; exit 1; }
python env_info.py
[ -f features/heritage_vitb32.pt ] || python extract_features.py --root data/raw --labels data/labels.csv
python auto_group_buildings.py --thr 0.92   # building ids (idempotent; see README)
[ -f features/text_weights.pt ] || python compute_text_weights.py
python run_experiments.py --splits 0 1 2 3 4 --shots 1 2 4 8 all
python save_bundle.py
python measure_resources.py
python make_tables.py
python make_figures.py
python make_examples.py --root data/raw
echo "DONE: results/tables, results/figures, results/model/bundle.pt"
