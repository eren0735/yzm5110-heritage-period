"""Example figure for the failure analysis: correct and wrong predictions of the proposed
system (split 0, all training photos), each with the Turkish features it matched.

  python make_examples.py --root data/raw
"""
import argparse
import json
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from heritage.data import CLASSES, CLASSNAMES, DESCRIPTORS

PROPOSED = "fuse_mclip_tr_desc"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--features", default="features/heritage_vitb32.pt")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--n", type=int, default=4)
    args = ap.parse_args()
    import torch
    d = torch.load(args.features, weights_only=False)
    row = next(json.loads(l) for l in open("results/runs.jsonl", encoding="utf-8")
               if f'"system": "{PROPOSED}"' in l and f'"split": {args.split},' in l and '"shots": "all"' in l)
    ex = list(zip(row["test_idx"], row["explanations"]))
    right = [e for e in ex if e[1]["pred"] == e[1]["true"]][: args.n]
    wrong = [e for e in ex if e[1]["pred"] != e[1]["true"]][: args.n]
    picks = [(e, True) for e in right] + [(e, False) for e in wrong]
    if not picks:
        raise SystemExit("no examples")
    cols = args.n
    rows = 2
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.9 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for k, ((i, e), ok) in enumerate(picks):
        ax = axes[0 if ok else 1, (k if ok else k - len(right))]
        ax.imshow(Image.open(os.path.join(args.root, d["paths"][i])).convert("RGB"))
        p, t = CLASSES[e["pred"]], CLASSES[e["true"]]
        ev = "\n".join(textwrap.fill(DESCRIPTORS["tr"][p][j], 34) for j, _ in e["pred_desc"][:2])
        ax.set_title(f"{'✓' if ok else '✗'} tahmin: {CLASSNAMES['tr'][e['pred']]}  (gerçek: {CLASSNAMES['tr'][e['true']]})",
                     fontsize=9, color="#1a2233")
        ax.text(0.5, -0.04, ev, transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color="#4a5568")
    axes[0, 0].text(-0.08, 0.5, "doğru", transform=axes[0, 0].transAxes, rotation=90, va="center", fontsize=11)
    axes[1, 0].text(-0.08, 0.5, "yanlış", transform=axes[1, 0].transAxes, rotation=90, va="center", fontsize=11)
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig("results/figures/examples.png", dpi=150, bbox_inches="tight")
    print("results/figures/examples.png")


if __name__ == "__main__":
    main()
