"""Classifiers on frozen, L2-normalised CLIP image features X (N, 512).

text-only    zero-shot:      logits = 100 X W^T                      (W: class text vectors)
image-only   linear probe:   logistic regression on X               (simple reference system)
image-only   cache:          A = exp(-beta (1 - X K^T)) V            (K: training features,
                                                                     V: one-hot labels)
image+text   fusion:         logits = 100 X W^T + alpha * A          (Tip-Adapter form,
                                                                     Zhang et al., ECCV 2022)
alpha, beta (and the probe's C) are chosen on the validation split, never on test.
alpha = 0 is text only; a large alpha lets the photos dominate. Searching it on validation
lets the system weigh the two modalities by how much labelled data it has.
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

SCALE = 100.0
ALPHAS = np.concatenate([[0.0], np.logspace(-1, 2, 19)])   # 0, 0.1 ... 100
BETAS = np.array([1.0, 2.0, 3.5, 5.5, 8.0, 12.0])


def text_logits(X, W):
    return SCALE * X @ W.t()


def cache_affinity(X, K, V, beta):
    return torch.exp(-beta * (1.0 - X @ K.t())) @ V


def one_hot(y, n):
    return torch.nn.functional.one_hot(torch.as_tensor(y), n).float()


def acc(logits, y):
    return float((logits.argmax(-1) == y).float().mean())


def fit_fusion(Xtr, ytr, Xva, yva, W, n_cls, alphas=ALPHAS, betas=BETAS, text=True):
    """Pick alpha, beta on validation. text=False: cache only (image-only), alpha fixed to 1."""
    V = one_hot(ytr, n_cls)
    best = (-1.0, None)
    for b in betas:
        A = cache_affinity(Xva, Xtr, V, b)
        base = text_logits(Xva, W) if text else 0.0
        for a in (alphas if text else [1.0]):
            s = acc(base + a * A, yva)
            # ties: prefer the smaller alpha (more text), then the smaller beta
            if s > best[0] + 1e-9:
                best = (s, (float(a), float(b)))
    a, b = best[1]
    return {"alpha": a, "beta": b, "val_acc": best[0], "K": Xtr, "V": V, "text": text}


def predict_fusion(model, X, W):
    A = cache_affinity(X, model["K"], model["V"], model["beta"])
    return (text_logits(X, W) if model["text"] else 0.0) + model["alpha"] * A


def fit_linear_probe(Xtr, ytr, Xva, yva, Cs=np.logspace(-2, 3, 11)):
    Xtr_, Xva_ = Xtr.numpy(), Xva.numpy()
    best = (-1.0, Cs[0])
    for c in Cs:
        clf = LogisticRegression(C=c, max_iter=3000).fit(Xtr_, ytr.numpy())
        s = float((clf.predict(Xva_) == yva.numpy()).mean())
        if s > best[0] + 1e-9:
            best = (s, c)
    clf = LogisticRegression(C=best[1], max_iter=3000).fit(Xtr_, ytr.numpy())
    return {"clf": clf, "C": float(best[1]), "val_acc": best[0]}


def predict_linear_probe(model, X):
    return torch.from_numpy(model["clf"].predict_log_proba(X.numpy())).float()


def explain(x, D, cls, top=3):
    """Indices and similarities of the descriptions of class `cls` closest to image feature x."""
    s = (D[cls] @ x).numpy()
    order = np.argsort(-s)[:top]
    return [(int(i), float(s[i])) for i in order]
