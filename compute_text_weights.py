"""Encode the class prompts once for every text configuration and save them.

At deployment only these saved vectors are needed: the text encoder (even M-CLIP's 560M-
parameter XLM-R) runs once per label set, never per photo.

Saved per configuration "<encoder>/<lang>/<mode>":
  W     (C, 512) normalised class vectors (mean of the description vectors for desc/attr)
  D     (C, n, 512) normalised vectors of each description (desc/attr only), for explanations
  ms    time to encode all prompts of the configuration
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

from heritage.data import (ATTR_TEMPLATES, CLASSES, CLASSNAMES, DESC_TEMPLATES, DESCRIPTORS,
                           TEMPLATES)
from heritage.text_encoders import load_encoder

CONFIGS = [
    ("clip", "en", "name"), ("clip", "tr", "name"), ("clip", "en", "desc"), ("clip", "tr", "desc"),
    ("clip", "tr", "attr"),
    ("mclip", "en", "name"), ("mclip", "tr", "name"), ("mclip", "en", "desc"), ("mclip", "tr", "desc"),
    ("mclip", "tr", "attr"),
]


def prompts_for(lang, mode):
    names = CLASSNAMES[lang]
    if mode == "name":
        return [[TEMPLATES[lang].format(name=n)] for n in names]
    tpl = DESC_TEMPLATES[lang] if mode == "desc" else ATTR_TEMPLATES[lang]
    return [[tpl.format(name=n, d=d) for d in DESCRIPTORS[lang][c]] for c, n in zip(CLASSES, names)]


@torch.no_grad()
def encode_config(enc, lang, mode):
    groups = prompts_for(lang, mode)
    t0 = time.perf_counter()
    per = [F.normalize(enc.encode_texts(g).float().cpu(), dim=-1) for g in groups]
    ms = 1000 * (time.perf_counter() - t0)
    W = F.normalize(torch.stack([p.mean(0) for p in per]), dim=-1)
    out = {"W": W, "ms": ms, "prompts": groups, "n_prompts": sum(map(len, groups))}
    if mode != "name":
        out["D"] = torch.stack(per)
    return out


def main(encoder_loader=load_encoder):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="features/text_weights.pt")
    ap.add_argument("--encoders", nargs="+", default=["clip", "mclip"])
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}
    for e in args.encoders:
        enc = encoder_loader(e, dev)
        for (ee, lang, mode) in CONFIGS:
            if ee != e:
                continue
            encode_config(enc, lang, mode)  # warm-up
            res[f"{e}/{lang}/{mode}"] = encode_config(enc, lang, mode)
            res[f"{e}/{lang}/{mode}"]["text_encoder_params"] = enc.text_params()
            print(f"{e}/{lang}/{mode}: {res[f'{e}/{lang}/{mode}']['n_prompts']} prompts, "
                  f"{res[f'{e}/{lang}/{mode}']['ms']:.1f} ms")
        del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(res, args.out)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
