"""Encode every image (clean and corrupted) with the frozen CLIP ViT-B/32 image encoder.

The image encoder never changes, so features are computed once and shared by every method.
Corrupted copies simulate photos a user might really take:
  blur      out of focus / camera shake      (Gaussian blur, radius 2% of the short side)
  dark      dusk or an unlit interior         (brightness x0.3)
  lowres    a distant or heavily zoomed shot  (short side down to 32 px, then back up)
  occlude   a person, car or tree in front    (grey box over 40% of the image, fixed per image)
  jpeg      a heavily compressed upload       (JPEG quality 8)

Also writes results/data_checks.json: near-duplicate photos across different buildings
(cosine similarity of clean features > 0.95), which would leak across the split.

  python extract_features.py --root data/raw --labels data/labels.csv
"""
import argparse
import io
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter

from heritage.data import CLASSES, load_labels

CONDITIONS = ["clean", "blur", "dark", "lowres", "occlude", "jpeg"]


def corrupt(img, cond, idx):
    w, h = img.size
    if cond == "clean":
        return img
    if cond == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=max(2, 0.02 * min(w, h))))
    if cond == "dark":
        return ImageEnhance.Brightness(img).enhance(0.3)
    if cond == "lowres":
        s = 32 / min(w, h)
        small = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)
    if cond == "occlude":
        rng = np.random.RandomState(idx)
        bw, bh = int(w * np.sqrt(0.4)), int(h * np.sqrt(0.4))
        x0, y0 = rng.randint(0, w - bw + 1), rng.randint(0, h - bh + 1)
        out = img.copy()
        out.paste((128, 128, 128), (x0, y0, x0 + bw, y0 + bh))
        return out
    if cond == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=8)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder the 'path' column is relative to")
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--out", default="features/heritage_vitb32.pt")
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()

    import clip
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=dev, jit=False)
    model = model.float().eval()
    df = load_labels(args.labels)

    feats, timing = {}, {}
    for cond in args.conditions:
        out = []
        t0 = time.perf_counter()
        for s in range(0, len(df), args.bs):
            batch = []
            for i in range(s, min(s + args.bs, len(df))):
                img = Image.open(os.path.join(args.root, df.path[i])).convert("RGB")
                batch.append(preprocess(corrupt(img, cond, i)))
            with torch.no_grad():
                out.append(model.encode_image(torch.stack(batch).to(dev)).float().cpu())
        feats[cond] = torch.cat(out)
        timing[cond] = time.perf_counter() - t0
        print(f"{cond:8s} {tuple(feats[cond].shape)}  {timing[cond]:.1f}s")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({
        "feats": feats, "labels": torch.tensor(df.label.values), "paths": df.path.tolist(),
        "buildings": df.building.tolist(), "flags": df.flag.tolist(), "classes": CLASSES,
        "timing_s": timing, "n_images": len(df), "device": dev,
    }, args.out)

    x = F.normalize(feats["clean"], dim=-1)
    sim = (x @ x.t()).numpy()
    b = np.array(df.building)
    pairs = [(df.path[i], df.path[j], float(sim[i, j]))
             for i in range(len(df)) for j in range(i + 1, len(df))
             if sim[i, j] > 0.95 and b[i] != b[j]]
    os.makedirs("results", exist_ok=True)
    json.dump({"n_images": len(df), "n_buildings": int(df.building.nunique()),
               "per_class": {c: {"images": int((df.period == c).sum()),
                                 "buildings": int(df[df.period == c].building.nunique())} for c in CLASSES},
               "near_duplicates_across_buildings": pairs}, open("results/data_checks.json", "w"),
              ensure_ascii=False, indent=1)
    print(f"saved -> {args.out};  {len(pairs)} near-duplicate pairs across buildings "
          f"(see results/data_checks.json; merge their building ids if they are the same building)")


if __name__ == "__main__":
    main()
