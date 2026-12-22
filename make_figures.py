"""Report figures in results/figures/: accuracy vs shots, robustness, confusion matrix, alpha."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from heritage.data import CLASSNAMES

PROPOSED = "fuse_mclip_tr_desc"
SHOTS = ["1", "2", "4", "8", "all"]
CONDS = ["clean", "blur", "dark", "lowres", "occlude", "jpeg"]
COL = {"lp": "#6f6e69", "cache": "#1baf7a", "fuse_mclip_tr_name": "#2a78d6", PROPOSED: "#eb6834",
       "zs_mclip_tr_desc": "#eda100", "zs_clip_tr_name": "#9b9a94"}
LAB = {"lp": "Image only: linear probe", "cache": "Image only: photo cache",
       "fuse_mclip_tr_name": "Image + class names (M-CLIP)", PROPOSED: "Proposed: image + Turkish descriptions",
       "zs_mclip_tr_desc": "Text only: Turkish descriptions (M-CLIP)",
       "zs_clip_tr_name": "Text only: CLIP, Turkish class names"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#8a8984", "savefig.dpi": 200, "savefig.bbox": "tight"})


def load():
    rows = [json.loads(l) for l in open("results/runs.jsonl", encoding="utf-8")]
    return pd.DataFrame(rows)


def series(df, s, col="acc_clean"):
    m, e = [], []
    for k in SHOTS:
        q = df[(df.system == s) & (df.shots == ("0" if s.startswith("zs_") else k))][col]
        m.append(q.mean())
        e.append(q.std(ddof=1) if len(q) > 1 else 0)
    return np.array(m), np.array(e)


def acc_vs_shots(df, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(SHOTS))
    for s, ls in [("lp", "-"), ("cache", "-"), ("fuse_mclip_tr_name", "-"), (PROPOSED, "-"),
                  ("zs_mclip_tr_desc", "--"), ("zs_clip_tr_name", ":")]:
        m, e = series(df, s)
        lw = 2.6 if s == PROPOSED else 1.8
        if s.startswith("zs_"):
            ax.plot(x, m, ls=ls, color=COL[s], lw=1.8, label=LAB[s])
        else:
            ax.errorbar(x, m, yerr=e, color=COL[s], ls=ls, lw=lw, marker="o", ms=5, capsize=3, label=LAB[s])
    ax.set_xticks(x)
    ax.set_xticklabels(["1", "2", "4", "8", "all"])
    ax.set_xlabel("training photos per period")
    ax.set_ylabel("accuracy on unseen buildings (%)")
    ax.axhline(25, color="#c3c2b7", lw=1)
    ax.text(x[-1], 26, "chance 25%", ha="right", va="bottom", fontsize=8, color="#8a8984")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(os.path.join(out, "acc_vs_shots.png"))
    plt.close(fig)


def robustness(df, out, shots="all"):
    systems = ["lp", "cache", "zs_mclip_tr_desc", PROPOSED]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.2
    x = np.arange(len(CONDS))
    for i, s in enumerate(systems):
        q = df[(df.system == s) & (df.shots == ("0" if s.startswith("zs_") else shots))]
        m = [q[f"acc_{c}"].mean() for c in CONDS]
        e = [q[f"acc_{c}"].std(ddof=1) for c in CONDS]
        ax.bar(x + (i - 1.5) * w, m, w * 0.92, yerr=e, capsize=2, color=COL[s], label=LAB[s],
               edgecolor="white", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["clean", "blur", "dark", "low-res", "occluded", "JPEG q8"])
    ax.set_ylabel("accuracy (%)")
    ax.set_title(f"Degraded photos ({'all training photos' if shots == 'all' else shots + '-shot'})")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    fig.savefig(os.path.join(out, f"robustness_{shots}.png"))
    plt.close(fig)


def confusion(df, out, shots="all"):
    q = df[(df.system == PROPOSED) & (df.shots == shots)]
    cm = np.sum([np.array(c) for c in q.confusion], axis=0).astype(float)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    names = CLASSNAMES["tr"]
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{100 * cmn[i, j]:.0f}%\n({int(cm[i, j])})", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "#2b2b29")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_yticklabels(names)
    ax.grid(False)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Proposed, all splits pooled", fontsize=9)
    fig.savefig(os.path.join(out, "confusion_proposed.png"))
    plt.close(fig)


def alpha_plot(df, out):
    fig, ax = plt.subplots(figsize=(4.5, 3))
    x = np.arange(len(SHOTS))
    for s in [PROPOSED, "fuse_mclip_tr_name"]:
        med = [df[(df.system == s) & (df.shots == k)].alpha.median() for k in SHOTS]
        ax.plot(x, med, marker="o", color=COL[s], lw=2, label=LAB[s])
    ax.set_xticks(x)
    ax.set_xticklabels(SHOTS)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xlabel("training photos per period")
    ax.set_ylabel("chosen photo weight α (median)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(out, "alpha_vs_shots.png"))
    plt.close(fig)


def main():
    df = load()
    out = "results/figures"
    os.makedirs(out, exist_ok=True)
    acc_vs_shots(df, out)
    robustness(df, out, "all")
    robustness(df, out, "4")
    confusion(df, out)
    alpha_plot(df, out)
    print("figures ->", out)


if __name__ == "__main__":
    main()
