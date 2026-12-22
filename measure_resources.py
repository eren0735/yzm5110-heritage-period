"""Deployment cost of the proposed system vs. the alternatives -> results/resources.json.

Per photo: image encoding (the only neural network that runs per photo) and the classifier
on top. Once per label set: encoding the class texts. Memory: peak GPU memory of encoding,
size of the photo cache.
"""
import json
import time

import torch
import torch.nn.functional as F
from PIL import Image

from heritage.methods import cache_affinity, text_logits


def timed(fn, reps, sync):
    fn()
    if sync:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if sync:
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / reps


def main():
    import clip
    res = {}
    b = torch.load("results/model/bundle.pt", weights_only=False)
    tw = torch.load("features/text_weights.pt", weights_only=False)
    img = Image.new("RGB", (640, 480), (120, 110, 100))
    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        model, pre = clip.load("ViT-B/32", device=dev, jit=False)
        model = model.float().eval()
        x = pre(img).unsqueeze(0).to(dev)
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            ms = timed(lambda: model.encode_image(x), 50 if dev == "cuda" else 10, dev == "cuda")
        res[f"image encoding per photo, {dev} (ms)"] = round(ms, 2)
        if dev == "cuda":
            res["peak GPU memory, image encoding (MB)"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            res["GPU"] = torch.cuda.get_device_name(0)
        res["image encoder parameters (M)"] = round(sum(p.numel() for p in model.visual.parameters()) / 1e6, 1)
    f = F.normalize(torch.randn(1, b["W"].shape[1]), dim=-1)
    res["text-only classifier per photo, cpu (ms)"] = round(timed(lambda: text_logits(f, b["W"]), 1000, False), 4)
    res["proposed classifier per photo, cpu (ms)"] = round(timed(
        lambda: text_logits(f, b["W"]) + b["alpha"] * cache_affinity(f, b["K"], b["V"], b["beta"]), 1000, False), 4)
    res["photo cache size (photos)"] = int(b["K"].shape[0])
    res["photo cache memory (KB)"] = round(b["K"].numel() * 4 / 1024, 1)
    res["bundle file size (KB)"] = round(sum(v.numel() * 4 for v in b.values() if torch.is_tensor(v)) / 1024, 1)
    for k in ("clip/tr/name", "mclip/tr/name", "mclip/tr/desc"):
        res[f"one-off text encoding {k} (ms)"] = round(tw[k]["ms"], 1)
        res[f"text encoder parameters {k.split('/')[0]} (M)"] = round(tw[k]["text_encoder_params"] / 1e6, 1)
    json.dump(res, open("results/resources.json", "w"), indent=1)
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
