# Period recognition for Turkish architectural heritage (YZM5110 Practical Project)

Given a photo of a historical building in Türkiye, predict its period (Byzantine, Ottoman,
Roman, Seljuk) for a building the system has **never seen**, and show which Turkish
architectural features support the decision.

**Modalities.** Image (the photo) + Turkish text (short descriptions of the visible features of
each period, e.g. "mukarnaslı taç kapı", "kurşun kaplı kubbe ve yarım kubbeler").

**Method.** Frozen CLIP ViT-B/32 image encoder; Turkish descriptions encoded once with the
multilingual M-CLIP text encoder (XLM-R-Large, aligned to the same image space); a cache of
labelled training photos; the two are fused as in Tip-Adapter (Zhang et al., ECCV 2022) with
the photo weight α chosen on the validation split, so the balance between text and photos
follows the amount of labelled data. At deployment only the image encoder runs per photo;
the text vectors are precomputed.

**Evaluation.** Building-level splits (no building in two of train/val/test), 5 different
splits, 1/2/4/8/all training photos per period. Image-only and text-only alternatives,
ablations (class names instead of descriptions, descriptions without class names, CLIP instead
of M-CLIP, English descriptions), degraded photos (blur, dark, low resolution, occlusion, JPEG),
missing and conflicting text evidence, converted buildings, latency and memory.

## Data

The photos come from my undergraduate thesis project at İstanbul Üniversitesi-Cerrahpaşa
(Küner and Eygi, 2025, supervised by Prof. Dr. Zeynep Orman), where they were collected and
labelled with Roboflow. In this project they are re-exported **without augmentation**,
relabelled with a building id per photo and split by building. The images are not in this
repository: [access instructions — fill in: Roboflow workspace link or "on request from the
author"]. `data/labels.csv` (paths, periods, building ids, flags) is included.

1. Roboflow → the project → generate a version with **no augmentation** (auto-orient only) →
   export as COCO (or folder structure) → unzip into `data/raw/`.
2. `python prepare_labels.py --src data/raw --out data/labels.csv`
3. `python extract_features.py --root data/raw --labels data/labels.csv`
4. `python auto_group_buildings.py --thr 0.92` assigns building ids, erring towards merging:
   same numbered file stem, same landmark keyword in the file name, or CLIP cosine similarity
   above 0.92 (same period). Groups are listed in `results/building_groups.txt` for a manual
   check. Optional: write `converted` in the `flag` column of `data/labels.csv` for buildings
   whose use changed across periods, then re-run step 4 to copy the flags.

## Protocol

The Turkish descriptions in `heritage/data.py` were written from general architectural
history before any experiment was run and were not changed after seeing test results.
Hyper-parameters (α, β, the probe's C) are chosen on the validation split only.

## Run (Google Colab, GPU runtime)

```bash
pip install -r requirements.txt
python -m tests.test_offline        # 1 min, CPU, fake data and tiny random models
bash run_all.sh                      # full evaluation (needs data/raw and data/labels.csv)
python predict.py some_photo.jpg --corrupt blur
python app.py                        # Gradio demo with a public link
```

Or open `colab_run.ipynb`.

## Outputs

| Path | Content |
|---|---|
| `results/env.json` | versions, GPU, pip freeze |
| `results/data_checks.json` | images and buildings per period, near-duplicates |
| `results/runs.jsonl` | one line per system × split × shot budget: accuracy per condition, macro-F1, confusion, predictions, α/β, explanations |
| `results/tables/` | main, modality, ablation, robustness, text_stress, alpha, converted, resources |
| `results/figures/` | accuracy vs shots, robustness, confusion matrix, α vs shots, examples |
| `results/model/bundle.pt` | the deployed classifier (split 0); `demo_test_images.txt` lists its unseen test photos |

## Reproducibility limits

CLIP and M-CLIP checkpoints are downloaded from OpenAI and Hugging Face at run time; their
files could change. Exact package versions of the reported runs are in `results/env.json`.

## Credits and AI use

CLIP (Radford et al., 2021), M-CLIP (Carlsson et al., 2022), Tip-Adapter (Zhang et al., 2022).
`heritage/text_encoders.py` is reused from my YZM5110 research project
(github.com/eren0735/yzm5110-coop-turkish). AI assistance (Claude, Anthropic) was used to draft
code, the first version of the Turkish descriptions and parts of the report; the author checked
the descriptions, labelled the buildings, ran all experiments and verified the results.
