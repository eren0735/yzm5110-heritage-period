"""Build data/labels.csv from a Roboflow export (COCO) or from class folders.

Use the version of the dataset WITHOUT augmentation, so every file is a different photo.

  python prepare_labels.py --src data/raw --out data/labels.csv

Columns written:
  path      image path relative to --src
  period    bizans | osmanli | roma | selcuklu
  building  a guess at the building id, from the original file name (bizans12_1 -> bizans12).
            CHECK AND CORRECT THIS COLUMN BY HAND: every photo of the same building must have
            the same id, because the train/val/test split is done by building.
  original  the original file name, with Roboflow's suffix removed
  flag      empty; write "converted" for a building whose use changed across periods
            (e.g. a Byzantine church later turned into a mosque). Used as the "conflicting
            evidence" test set.
  notes     free text
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heritage.data import CLASSES, normalize_period  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def original_name(fname):
    base = os.path.basename(fname)
    base = re.sub(r"_(jpe?g|png|webp|bmp)\.rf\.[0-9a-fA-F]+\.(jpe?g|png|webp)$", "", base, flags=re.I)
    return os.path.splitext(base)[0]


def guess_building(orig):
    # bizans12_1 -> bizans12; the rest must still hold a number, so bizans_1 stays its own building
    m = re.match(r"^(.+?)[_\-\s]+\(?(\d+)\)?$", orig)
    return m.group(1) if m and re.search(r"\d", m.group(1)) else orig


def from_coco(src):
    rows = []
    for js in sorted(glob.glob(os.path.join(src, "**", "*annotations*.json"), recursive=True)):
        d = json.load(open(js, encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d.get("categories", [])}
        per_img = collections.defaultdict(list)
        for a in d.get("annotations", []):
            per_img[a["image_id"]].append(cats.get(a["category_id"], ""))
        folder = os.path.dirname(js)
        for im in d.get("images", []):
            periods = [normalize_period(n) for n in per_img.get(im["id"], [])]
            periods = [p for p in periods if p]
            if not periods:
                print(f"skip (no period label): {im['file_name']}")
                continue
            period = collections.Counter(periods).most_common(1)[0][0]
            rows.append((os.path.relpath(os.path.join(folder, im["file_name"]), src), period))
    return rows


def from_folders(src):
    rows = []
    for root, _, files in os.walk(src):
        period = normalize_period(os.path.basename(root))
        for f in files:
            if f.lower().endswith(IMG_EXT) and period:
                rows.append((os.path.relpath(os.path.join(root, f), src), period))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/labels.csv")
    args = ap.parse_args()

    rows = from_coco(args.src) or from_folders(args.src)
    if not rows:
        raise SystemExit("No labelled images found: expected COCO *annotations*.json or class folders.")
    df = pd.DataFrame(rows, columns=["path", "period"])
    df["original"] = df["path"].map(original_name)
    df["building"] = df["original"].map(guess_building)
    df["flag"] = ""
    df["notes"] = ""

    dup = df.duplicated("original", keep="first")
    if dup.any():
        print(f"WARNING: {dup.sum()} files share an original name with another file "
              f"(augmented copies?). Keeping the first of each. Export the version without augmentation.")
        df = df[~dup]
    df = df.sort_values(["period", "building", "original"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df[["path", "period", "building", "original", "flag", "notes"]].to_csv(args.out, index=False)

    print(f"\nwrote {len(df)} images -> {args.out}")
    for c in CLASSES:
        sub = df[df.period == c]
        print(f"  {c:9s} {len(sub):4d} images, {sub.building.nunique():3d} buildings (guessed)")
    print("\nNext: open the CSV, fix the 'building' column, mark converted buildings in 'flag'.")


if __name__ == "__main__":
    main()
