"""Aggregate results/runs.jsonl into the report tables (results/tables/*.md and .csv).

Accuracy = top-1 on the test buildings (%), mean ± sample std over the building-level splits.
Deltas are paired by split (same test buildings, same training photos).
"""
import json
import os

import numpy as np
import pandas as pd

PROPOSED = "fuse_mclip_tr_desc"
SHOTS = ["1", "2", "4", "8", "all"]
CONDS = ["clean", "blur", "dark", "lowres", "occlude", "jpeg"]
NAMES = {
    "lp": "Image only: linear probe (reference)",
    "cache": "Image only: photo cache",
    "zs_clip_en_name": "Text only: CLIP, English class names",
    "zs_clip_tr_name": "Text only: CLIP, Turkish class names",
    "zs_mclip_tr_name": "Text only: M-CLIP, Turkish class names",
    "zs_clip_en_desc": "Text only: CLIP, English descriptions",
    "zs_clip_tr_desc": "Text only: CLIP, Turkish descriptions",
    "zs_mclip_tr_desc": "Text only: M-CLIP, Turkish descriptions",
    "zs_mclip_en_desc": "Text only: M-CLIP, English descriptions",
    "zs_mclip_tr_attr": "Text only: M-CLIP, Turkish descriptions without class names",
    "fuse_clip_en_name": "Image+text: Tip-Adapter, CLIP, English class names",
    "fuse_clip_tr_name": "Image+text: CLIP, Turkish class names",
    "fuse_mclip_tr_name": "Image+text: M-CLIP, Turkish class names",
    "fuse_clip_en_desc": "Image+text: CLIP, English descriptions",
    "fuse_clip_tr_desc": "Image+text: CLIP, Turkish descriptions",
    "fuse_mclip_tr_attr": "Image+text: M-CLIP, Turkish descriptions without class names",
    PROPOSED: "**Proposed: M-CLIP, Turkish descriptions + photo cache**",
}


def load(path="results/runs.jsonl"):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return pd.DataFrame([{k: v for k, v in r.items()
                          if k not in ("preds", "confusion", "explanations", "test_idx")} for r in rows])


def ms(x):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return "–"
    return f"{x.mean():.1f}" if len(x) == 1 else f"{x.mean():.1f} ± {x.std(ddof=1):.1f}"


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def get(df, system, shots, col="acc_clean"):
    q = df[(df.system == system) & (df.shots == shots)]
    return q.set_index("split")[col]


def acc_at(df, system, shots, col="acc_clean"):
    return get(df, system, "0" if system.startswith("zs_") else shots, col)


def paired(a, b):
    c = a.index.intersection(b.index)
    return b[c] - a[c]


def main_table(df):
    systems = ["zs_clip_en_name", "zs_clip_tr_name", "zs_mclip_tr_desc", "lp", "cache",
               "fuse_clip_en_name", "fuse_mclip_tr_name", PROPOSED]
    rows = []
    for s in systems:
        r = {"System": NAMES[s]}
        for k in [k for k in SHOTS if (df.shots == k).any()]:
            r[f"{k}-shot" if k != "all" else "all train"] = ms(acc_at(df, s, k))
        rows.append(r)
    return pd.DataFrame(rows)


def modality_table(df):
    rows = []
    for k in [k for k in SHOTS if (df.shots == k).any()]:
        img = acc_at(df, "lp", k)
        cache = acc_at(df, "cache", k)
        txt = acc_at(df, "zs_mclip_tr_desc", k)
        fus = acc_at(df, PROPOSED, k)
        rows.append({"Shots": k, "Image only (probe)": ms(img), "Image only (cache)": ms(cache),
                     "Text only": ms(txt), "Image + text (proposed)": ms(fus),
                     "Fusion − probe": ms(paired(img, fus)), "Fusion − cache": ms(paired(cache, fus)),
                     "Fusion − text": ms(paired(txt, fus))})
    return pd.DataFrame(rows)


def ablation_table(df):
    abl = [("fuse_mclip_tr_name", "class names instead of descriptions"),
           ("fuse_mclip_tr_attr", "descriptions without class names"),
           ("fuse_clip_tr_desc", "CLIP text encoder instead of M-CLIP"),
           ("fuse_clip_en_desc", "English descriptions, CLIP (English reference)")]
    rows = []
    for k in ["1", "4", "all"]:
        p = acc_at(df, PROPOSED, k)
        rows.append({"Shots": k, "Variant": "proposed", "Accuracy": ms(p), "Δ vs proposed": "–"})
        for s, label in abl:
            a = acc_at(df, s, k)
            rows.append({"Shots": k, "Variant": label, "Accuracy": ms(a), "Δ vs proposed": ms(paired(p, a))})
    return pd.DataFrame(rows)


def robustness_table(df, shots):
    rows = []
    for s in ["lp", "cache", "zs_mclip_tr_desc", PROPOSED]:
        r = {"System": NAMES[s]}
        for c in CONDS:
            r[c] = ms(acc_at(df, s, shots, f"acc_{c}"))
        r["mean drop"] = ms(np.mean([acc_at(df, s, shots, "acc_clean") - acc_at(df, s, shots, f"acc_{c}")
                                     for c in CONDS[1:]], axis=0))
        rows.append(r)
    return pd.DataFrame(rows)


def text_stress_table(df):
    rows = []
    for label, zs, fu in [("all descriptions", "zs_mclip_tr_desc", PROPOSED),
                          ("half of the descriptions missing", "zs_mclip_tr_desc_halfdesc", "fuse_mclip_tr_desc_halfdesc"),
                          ("descriptions without class names", "zs_mclip_tr_attr", "fuse_mclip_tr_attr"),
                          ("Ottoman and Seljuk descriptions swapped", "zs_mclip_tr_attr_swapped", "fuse_mclip_tr_attr_swapped")]:
        rows.append({"Text evidence": label, "Text only": ms(acc_at(df, zs, "0")),
                     "Fusion, 4-shot": ms(acc_at(df, fu, "4")), "Fusion, all train": ms(acc_at(df, fu, "all"))})
    return pd.DataFrame(rows)


def alpha_table(df):
    rows = []
    for k in SHOTS:
        q = df[(df.system == PROPOSED) & (df.shots == k)]
        if len(q) == 0:
            continue
        rows.append({"Shots": k, "chosen alpha (median)": f"{q.alpha.median():.2f}",
                     "range": f"{q.alpha.min():.2f}–{q.alpha.max():.2f}"})
    return pd.DataFrame(rows)


def converted_table(df):
    rows = []
    for s in ["lp", "zs_mclip_tr_desc", PROPOSED]:
        q = df[(df.system == s) & (df.shots == ("0" if s.startswith("zs") else "all"))]
        n = q.n_converted.sum()
        if n == 0:
            continue
        hit = (q.acc_converted.fillna(0) * q.n_converted / 100).sum()
        rows.append({"System": NAMES[s], "converted test photos (pooled)": int(n),
                     "accuracy": f"{100 * hit / n:.1f}"})
    return pd.DataFrame(rows)


def resources_table(path="results/resources.json"):
    if not os.path.exists(path):
        return None
    r = json.load(open(path))
    return pd.DataFrame([{"Measure": k, "Value": v} for k, v in r.items()])


def main():
    df = load()
    os.makedirs("results/tables", exist_ok=True)
    tables = {"main": main_table(df), "modality": modality_table(df), "ablation": ablation_table(df),
              "robustness_all": robustness_table(df, "all"), "robustness_4shot": robustness_table(df, "4"),
              "text_stress": text_stress_table(df), "alpha": alpha_table(df),
              "converted": converted_table(df), "resources": resources_table()}
    for name, t in tables.items():
        if t is None or len(t) == 0:
            continue
        t.to_csv(f"results/tables/{name}.csv", index=False)
        open(f"results/tables/{name}.md", "w", encoding="utf-8").write(md(t) + "\n")
        print(f"\n## {name}\n{md(t)}")
    print("\nAccuracy: % on test buildings, mean ± std over building-level splits; Δ paired by split.")


if __name__ == "__main__":
    main()
