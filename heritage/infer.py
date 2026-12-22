"""Deployment-time predictor: the CLIP image encoder plus a small saved bundle.

The bundle holds the class text vectors (encoded once, offline, with M-CLIP), the description
vectors used for explanations, and the photo cache. M-CLIP itself is not loaded at deployment.
"""
import torch
import torch.nn.functional as F

from .data import CLASSES, CLASSNAMES, DESCRIPTORS
from .methods import cache_affinity, text_logits


class Predictor:
    def __init__(self, bundle_path, device=None, clip_model=None, preprocess=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        b = torch.load(bundle_path, map_location="cpu", weights_only=False)
        self.b = b
        if clip_model is None:
            import clip
            clip_model, preprocess = clip.load("ViT-B/32", device=self.dev, jit=False)
        self.model = clip_model.float().eval()
        self.preprocess = preprocess

    @torch.no_grad()
    def encode(self, images):
        x = torch.stack([self.preprocess(im.convert("RGB")) for im in images]).to(self.dev)
        return F.normalize(self.model.encode_image(x).float().cpu(), dim=-1)

    def scores(self, x):
        b = self.b
        t = text_logits(x, b["W"])
        a = cache_affinity(x, b["K"], b["V"], b["beta"])
        return {"text": t, "image": a, "fused": t + b["alpha"] * a}

    def predict(self, image, top=3):
        x = self.encode([image])
        s = self.scores(x)
        out = {}
        for k, v in s.items():
            p = torch.softmax(v[0] if k != "image" else v[0] * 10, -1)
            out[k] = {CLASSNAMES["tr"][i]: float(p[i]) for i in range(len(CLASSES))}
        pred = int(s["fused"][0].argmax())
        sims = (self.b["D"][pred] @ x[0]).tolist()
        order = sorted(range(len(sims)), key=lambda i: -sims[i])[:top]
        out["prediction"] = CLASSNAMES["tr"][pred]
        out["evidence"] = [(DESCRIPTORS["tr"][CLASSES[pred]][i], sims[i]) for i in order]
        return out
