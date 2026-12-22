"""Classify photos from the command line and show what each modality says.

  python predict.py photo.jpg [more.jpg ...] [--corrupt blur|dark|lowres|occlude|jpeg]
"""
import argparse

from PIL import Image

from extract_features import corrupt
from heritage.infer import Predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--bundle", default="results/model/bundle.pt")
    ap.add_argument("--corrupt", default="clean")
    args = ap.parse_args()
    P = Predictor(args.bundle)
    for i, path in enumerate(args.images):
        img = corrupt(Image.open(path).convert("RGB"), args.corrupt, i)
        r = P.predict(img)
        print(f"\n{path}  [{args.corrupt}]  ->  {r['prediction']}")
        for k in ("text", "image", "fused"):
            top = max(r[k], key=r[k].get)
            print(f"  {k:6s}: {top:9s} " + "  ".join(f"{c} {p:.2f}" for c, p in r[k].items()))
        print("  evidence: " + "; ".join(f"{d} ({s:.2f})" for d, s in r["evidence"]))


if __name__ == "__main__":
    main()
