"""Run every system on every building-level split and shot budget; write results/runs.jsonl.

Systems (see heritage/methods.py for the formulas):
  lp                     image only, logistic regression         simple reference system
  cache                  image only, similarity to training photos
  zs_<enc>_<lang>_<mode> text only, zero-shot
  fuse_<enc>_<lang>_<mode>  image + text (cache + text classifier, alpha/beta on validation)
  PROPOSED = fuse_mclip_tr_desc: Turkish feature descriptions, M-CLIP text encoder, photo cache

Text-side stress tests (on the proposed configuration):
  *_halfdesc  each class keeps a random half of its descriptions        (missing evidence)
  *_swapped   Ottoman and Seljuk descriptions exchanged, no class names (conflicting evidence)
Image-side stress tests: every fitted system is also scored on corrupted test photos.

  python run_experiments.py --splits 0 1 2 3 4 --shots 1 2 4 8 all
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score

from heritage.data import CLASSES, group_split, sample_shots
from heritage.methods import (explain, fit_fusion, fit_linear_probe, predict_fusion,
                              predict_linear_probe, text_logits)

PROPOSED = "fuse_mclip_tr_desc"
ZS = ["clip/en/name", "clip/tr/name", "mclip/tr/name", "clip/en/desc", "clip/tr/desc",
      "mclip/tr/desc", "mclip/tr/attr", "mclip/en/desc"]
FUSE = ["mclip/tr/desc", "mclip/tr/name", "mclip/tr/attr", "clip/tr/desc", "clip/en/desc",
        "clip/en/name", "clip/tr/name"]


def tag(cfg):
    return cfg.replace("/", "_")


def stressed_weights(tw, seed):
    """Text-side stress versions of the proposed configuration."""
    out = {}
    D = tw["mclip/tr/desc"]["D"]
    g = torch.Generator().manual_seed(seed)
    half = []
    for c in range(D.shape[0]):
        keep = torch.randperm(D.shape[1], generator=g)[: D.shape[1] // 2]
        half.append(D[c, keep].mean(0))
    out["mclip/tr/desc_halfdesc"] = F.normalize(torch.stack(half), dim=-1)
    W = tw["mclip/tr/attr"]["W"].clone()
    o, s = CLASSES.index("osmanli"), CLASSES.index("selcuklu")
    W[[o, s]] = W[[s, o]]
    out["mclip/tr/attr_swapped"] = W
    return out


def scores(logits_by_cond, y_by_cond, flags_test):
    r = {}
    for cond, lg in logits_by_cond.items():
        p = lg.argmax(-1)
        r[f"acc_{cond}"] = float((p == y_by_cond).float().mean() * 100)
    p = logits_by_cond["clean"].argmax(-1).numpy()
    y = y_by_cond.numpy()
    r["macro_f1"] = float(f1_score(y, p, average="macro", labels=list(range(len(CLASSES)))) * 100)
    r["confusion"] = confusion_matrix(y, p, labels=list(range(len(CLASSES)))).tolist()
    r["preds"] = p.tolist()
    conv = np.array([f == "converted" for f in flags_test])
    r["n_converted"] = int(conv.sum())
    r["acc_converted"] = float((p[conv] == y[conv]).mean() * 100) if conv.any() else None
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features/heritage_vitb32.pt")
    ap.add_argument("--text", default="features/text_weights.pt")
    ap.add_argument("--splits", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--shots", nargs="+", default=["1", "2", "4", "8", "all"])
    ap.add_argument("--out", default="results/runs.jsonl")
    args = ap.parse_args()

    d = torch.load(args.features, weights_only=False)
    tw = torch.load(args.text, weights_only=False)
    X = {c: F.normalize(v.float(), dim=-1) for c, v in d["feats"].items()}
    y = d["labels"].long()
    groups = np.array(d["buildings"])
    flags = np.array(d["flags"])
    n_cls = len(CLASSES)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fout = open(args.out, "w", encoding="utf-8")

    def write(row):
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    for sp in args.splits:
        S = group_split(y.numpy(), groups, seed=sp)
        te, va = torch.as_tensor(S["test"]), torch.as_tensor(S["val"])
        yte, yva = y[te], y[va]
        Xte = {c: v[te] for c, v in X.items()}
        Wst = stressed_weights(tw, sp)
        base = {"split": sp, "n_train_all": len(S["train"]), "n_val": len(va), "n_test": len(te),
                "test_idx": S["test"].tolist(),
                "test_buildings": int(len(set(groups[S["test"]])))}
        print(f"split {sp}: train {len(S['train'])} / val {len(va)} / test {len(te)} images")

        # text only: independent of the shot budget
        for cfg in ZS + list(Wst):
            W = tw[cfg]["W"] if cfg in tw else Wst[cfg]
            lg = {c: text_logits(Xte[c], W) for c in Xte}
            write({**base, "system": "zs_" + tag(cfg), "family": "text", "shots": "0",
                   **scores(lg, yte, flags[S["test"]])})

        for k in args.shots:
            kk = None if k == "all" else int(k)
            tr = torch.as_tensor(sample_shots(S["train"], y.numpy(), kk, sp))
            Xtr, ytr = X["clean"][tr], y[tr]
            info = {**base, "shots": k, "n_train": len(tr)}

            m = fit_linear_probe(Xtr, ytr, X["clean"][va], yva)
            lg = {c: predict_linear_probe(m, Xte[c]) for c in Xte}
            write({**info, "system": "lp", "family": "image", "C": m["C"], "val_acc": m["val_acc"],
                   **scores(lg, yte, flags[S["test"]])})

            m = fit_fusion(Xtr, ytr, X["clean"][va], yva, None, n_cls, text=False)
            lg = {c: predict_fusion(m, Xte[c], None) for c in Xte}
            write({**info, "system": "cache", "family": "image", "beta": m["beta"],
                   "val_acc": m["val_acc"], **scores(lg, yte, flags[S["test"]])})

            for cfg in FUSE + list(Wst):
                W = tw[cfg]["W"] if cfg in tw else Wst[cfg]
                m = fit_fusion(Xtr, ytr, X["clean"][va], yva, W, n_cls)
                lg = {c: predict_fusion(m, Xte[c], W) for c in Xte}
                row = {**info, "system": "fuse_" + tag(cfg), "family": "fusion",
                       "alpha": m["alpha"], "beta": m["beta"], "val_acc": m["val_acc"],
                       **scores(lg, yte, flags[S["test"]])}
                if cfg == "mclip/tr/desc":
                    D = tw[cfg]["D"]
                    pred = lg["clean"].argmax(-1)
                    row["explanations"] = [
                        {"pred": int(p), "true": int(t),
                         "pred_desc": explain(Xte["clean"][i], D, int(p)),
                         "true_desc": explain(Xte["clean"][i], D, int(t))}
                        for i, (p, t) in enumerate(zip(pred.tolist(), yte.tolist()))]
                write(row)
            print(f"  shots={k}: done")
    fout.close()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
