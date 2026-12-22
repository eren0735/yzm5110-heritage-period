"""Fit the proposed system on split 0 (train photos, alpha/beta on validation) and save the
small bundle the demo and predict.py use: results/model/bundle.pt.

The demo therefore runs on a model that has never seen the test buildings of split 0, so
test photos (results/model/demo_test_images.txt) can be shown as honest examples.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from heritage.data import CLASSES, group_split
from heritage.methods import fit_fusion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features/heritage_vitb32.pt")
    ap.add_argument("--text", default="features/text_weights.pt")
    ap.add_argument("--config", default="mclip/tr/desc")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--out", default="results/model/bundle.pt")
    args = ap.parse_args()
    d = torch.load(args.features, weights_only=False)
    tw = torch.load(args.text, weights_only=False)
    X = F.normalize(d["feats"]["clean"].float(), dim=-1)
    y = d["labels"].long()
    S = group_split(y.numpy(), np.array(d["buildings"]), seed=args.split)
    tr, va = torch.as_tensor(S["train"]), torch.as_tensor(S["val"])
    W = tw[args.config]["W"]
    m = fit_fusion(X[tr], y[tr], X[va], y[va], W, len(CLASSES))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"W": W, "D": tw[args.config]["D"], "K": m["K"], "V": m["V"], "alpha": m["alpha"],
                "beta": m["beta"], "config": args.config, "split": args.split, "classes": CLASSES}, args.out)
    with open(os.path.join(os.path.dirname(args.out), "demo_test_images.txt"), "w") as f:
        for i in S["test"]:
            f.write(f"{d['paths'][i]}\t{CLASSES[int(y[i])]}\t{d['buildings'][i]}\n")
    print(f"saved {args.out}: alpha={m['alpha']:.2f} beta={m['beta']:.1f} val_acc={m['val_acc']:.3f}")


if __name__ == "__main__":
    main()
