"""Assign building ids semi-automatically, erring towards merging (safe against leakage).

Photos are put in the same building group when, within one period, either
  (a) their file names mention the same landmark keyword (alaaddin, sultanhani, sircali, ...), or
  (b) their CLIP image features are very similar (cosine > --thr), which catches several
      photos of one building and near-duplicate downloads.
Groups are closed under these links (union-find). Merging two different buildings only makes
the test harder; failing to merge one building would leak it across the split, so the rule
deliberately over-merges. The result is written back to data/labels.csv (old guess kept in
building_guess) and into the feature file, and listed in results/building_groups.txt for a
manual check. Flags edited in labels.csv are also copied into the feature file.

  python auto_group_buildings.py --thr 0.92
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from heritage.data import CLASSES, load_labels

_TR = str.maketrans("ıİşŞçÇğĞöÖüÜ", "iIsScCgGoOuU")
KEYWORDS = [  # (substring of the compacted file name, group id)
    ("ayasofya", "ayasofya"), ("hagiasophia", "ayasofya"), ("kariye", "kariye"), ("chora", "kariye"),
    ("alaaddin", "alaaddin"), ("alaatin", "alaaddin"), ("aladdin", "alaaddin"), ("alladdin", "alaaddin"),
    ("alaeddin", "alaaddin"), ("sultanhan", "sultanhani"), ("sircali", "sircali"), ("sircal", "sircali"),
    ("inceminare", "inceminare"), ("ciftemin", "ciftemin"), ("gokmedrese", "gokmedrese"),
    ("karatay", "karatay"), ("mahperi", "mahperi"), ("sahabiye", "sahabiye"), ("lalasahin", "lalasahin"),
    ("suleymanpasa", "suleymanpasa"), ("ishakpasa", "ishakpasa"), ("haciozbek", "haciozbek"),
    ("muradiye", "muradiye"), ("yesilcami", "yesilcami"), ("yesilkul", "yesilkulliye"),
    ("eskicami", "eskicami"), ("beyazit", "beyazit"), ("bayezid", "beyazit"), ("bayezit", "beyazit"),
    ("orhan", "orhan"), ("hudavendigar", "hudavendigar"), ("ulucami", "ulucami"), ("kozahan", "kozahan"),
    ("pirinchan", "pirinchan"), ("inebey", "inebey"), ("cinilikosk", "cinilikosk"), ("tiledkiosk", "cinilikosk"),
    ("gazimihal", "gazimihal"), ("sumbulefendi", "sumbulefendi"), ("mbulefendi", "sumbulefendi"),
    ("hacibayram", "hacibayram"), ("fatih", "fatih"), ("egriminare", "egriminare"), ("pazarcami", "pazarcami"),
    ("ucserefeli", "ucserefeli"), ("divrigi", "divrigi"), ("aspendos", "aspendos"), ("efes", "efes"),
    ("ephesus", "efes"), ("celsus", "efes"), ("hierapolis", "hierapolis"), ("perge", "perge"),
]


def compact(name):
    return re.sub(r"[^a-z]", "", str(name).translate(_TR).lower())


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--features", default="features/heritage_vitb32.pt")
    ap.add_argument("--thr", type=float, default=0.92)
    ap.add_argument("--no-merge", action="store_true", help="only copy flags into the feature file")
    args = ap.parse_args()

    df = load_labels(args.labels)
    d = torch.load(args.features, weights_only=False)
    assert list(d["paths"]) == df.path.tolist(), "labels.csv and features are out of order: re-run extract_features.py"

    if not args.no_merge:
        if "building_guess" not in df.columns:
            df["building_guess"] = df["building"]
        base = df["building_guess"].tolist()
        uf = UF(len(df))
        first = {}
        for i, b in enumerate(base):                       # same guessed id (e.g. bizans12_1, _2)
            key = (df.period[i], b)
            if key in first:
                uf.union(i, first[key])
            else:
                first[key] = i
        kw = [next((g for s, g in KEYWORDS if s in compact(df.original[i])), None) for i in range(len(df))]
        firstkw = {}
        for i, g in enumerate(kw):                          # same landmark keyword, same period
            if g:
                key = (df.period[i], g)
                if key in firstkw:
                    uf.union(i, firstkw[key])
                else:
                    firstkw[key] = i
        x = F.normalize(d["feats"]["clean"].float(), dim=-1)
        sim = (x @ x.t()).numpy()
        per = df.period.values
        n_sim = 0
        for i in range(len(df)):                            # very similar photos, same period
            for j in range(i + 1, len(df)):
                if per[i] == per[j] and sim[i, j] > args.thr and uf.find(i) != uf.find(j):
                    uf.union(i, j)
                    n_sim += 1
        roots = [uf.find(i) for i in range(len(df))]
        names = {}
        for r in set(roots):
            members = [i for i in range(len(df)) if roots[i] == r]
            g = next((kw[i] for i in members if kw[i]), None) or base[members[0]]
            names[r] = f"{df.period[members[0]]}_{g}"
        used = {}
        for r in sorted(names, key=lambda r: names[r]):     # keep ids unique
            k = names[r]
            used[k] = used.get(k, 0) + 1
            if used[k] > 1:
                names[r] = f"{k}_{used[k]}"
        df["building"] = [names[r] for r in roots]
        print(f"merged by similarity (> {args.thr}): {n_sim} links")

    df["flag"] = df["flag"].fillna("")
    df[["path", "period", "building", "original", "flag", "notes"] +
       (["building_guess"] if "building_guess" in df.columns else [])].to_csv(args.labels, index=False)
    d["buildings"] = df.building.tolist()
    d["flags"] = df.flag.tolist()
    torch.save(d, args.features)

    os.makedirs("results", exist_ok=True)
    with open("results/building_groups.txt", "w", encoding="utf-8") as f:
        for b, g in df.groupby("building"):
            if len(g) > 1:
                f.write(f"{b}  ({len(g)} photos)\n" + "".join(f"    {o}\n" for o in g.original))
    sizes = df.building.value_counts()
    for c in CLASSES:
        sub = df[df.period == c]
        print(f"  {c:9s} {len(sub):4d} photos, {sub.building.nunique():3d} buildings, "
              f"largest group {sub.building.value_counts().max()}")
    print(f"groups with >1 photo: {(sizes > 1).sum()}; largest: {sizes.index[0]} ({sizes.iloc[0]})")
    print(f"converted flags: {(df.flag == 'converted').sum()} photos")
    print("details: results/building_groups.txt")


if __name__ == "__main__":
    main()
