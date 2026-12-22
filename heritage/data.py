"""Classes, Turkish/English class names and feature descriptions, labels file and splits.

DESCRIPTORS are short noun phrases naming visible architectural features of each period.
They were written from general architectural history before any experiment was run and are
never changed after looking at test results (see README, "Protocol").
"""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CLASSES = ["bizans", "osmanli", "roma", "selcuklu"]

CLASSNAMES = {
    "tr": ["Bizans", "Osmanlı", "Roma", "Selçuklu"],
    "en": ["Byzantine", "Ottoman", "Roman", "Seljuk"],
}

# class-name prompt (baseline / ablation)
TEMPLATES = {
    "tr": "{name} dönemine ait tarihi bir yapının fotoğrafı.",
    "en": "a photo of a historical building from the {name} period.",
}
# description prompt with the class name (proposed)
DESC_TEMPLATES = {
    "tr": "{name} dönemine ait tarihi bir yapı: {d}.",
    "en": "a historical building from the {name} period, with {d}.",
}
# description prompt without the class name (ablation: do the features alone carry the class?)
ATTR_TEMPLATES = {
    "tr": "tarihi bir yapı: {d}.",
    "en": "a historical building with {d}.",
}

DESCRIPTORS = {
    "tr": {
        "bizans": [
            "kırmızı tuğla ve taş sıralarıyla örülmüş duvarlar",
            "merkezi büyük kubbe ve pandantifler",
            "haç planlı kilise yapısı",
            "altın yaldızlı mozaikler ve ikonalar",
            "apsis ve narteks",
            "kubbe kasnağında sıralı küçük pencereler",
            "tuğla örgülü kemerler ve dekoratif tuğla desenleri",
            "duvarlarda fresk kalıntıları",
        ],
        "osmanli": [
            "kurşun kaplı kubbe ve yarım kubbeler",
            "ince uzun kalem minareler",
            "şadırvanlı avlu ve revaklar",
            "İznik çinileri",
            "kalem işi süslemeler",
            "düzgün kesme taş cephe",
            "basamaklı kubbe silueti",
            "sivri kemerli pencere dizileri",
        ],
        "roma": [
            "sütunlar ve korint başlıkları",
            "antik tiyatro basamakları",
            "yuvarlak kemerler ve su kemerleri",
            "üçgen alınlıklı tapınak cephesi",
            "mermer kalıntılar ve yıkık duvarlar",
            "büyük taş bloklarla örülmüş antik yapı",
            "sütunlu cadde",
            "anıtsal kemerli kapı",
        ],
        "selcuklu": [
            "mukarnaslı taç kapı",
            "geometrik desenli taş oymacılığı",
            "sade ve masif kesme taş cephe",
            "konik külahlı kümbet",
            "sırlı tuğla ve çini süslemeli minare",
            "kalın duvarlı kervansaray",
            "medrese avlusu ve eyvan",
            "rumi ve geçmeli motifler",
        ],
    },
    "en": {
        "bizans": [
            "walls of alternating red brick and stone courses",
            "a large central dome on pendentives",
            "a cross-in-square church plan",
            "gold mosaics and icons",
            "an apse and a narthex",
            "a ring of small windows around the dome drum",
            "brick arches and decorative brickwork patterns",
            "remains of frescoes on the walls",
        ],
        "osmanli": [
            "lead-covered domes and semi-domes",
            "slender pencil-shaped minarets",
            "a courtyard with an ablution fountain and porticoes",
            "Iznik tiles",
            "painted floral decorations",
            "a smooth cut-stone facade",
            "a cascading silhouette of domes",
            "rows of pointed-arch windows",
        ],
        "roma": [
            "columns with Corinthian capitals",
            "the tiered seating of an ancient theatre",
            "round arches and aqueducts",
            "a temple front with a triangular pediment",
            "marble ruins and broken walls",
            "large stone blocks of an ancient structure",
            "a colonnaded street",
            "a monumental arched gate",
        ],
        "selcuklu": [
            "a portal with muqarnas vaulting",
            "geometric patterns carved in stone",
            "a plain and massive cut-stone facade",
            "a tomb tower with a conical roof",
            "a minaret decorated with glazed brick and tiles",
            "a caravanserai with thick walls",
            "a madrasa courtyard with an iwan",
            "interlaced arabesque motifs",
        ],
    },
}

_TR = str.maketrans("ıİşŞçÇğĞöÖüÜ", "iIsScCgGoOuU")
_ALIASES = {
    "bizans": ["bizans", "byzant"],
    "osmanli": ["osmanli", "ottoman"],
    "roma": ["roma", "roman"],
    "selcuklu": ["selcuk", "seljuk", "seljuq"],
}


def normalize_period(name):
    """Map a folder or category name such as 'Selçuklu' or 'ottoman-mosques' to a class key."""
    s = re.sub(r"[^a-z]", "", str(name).translate(_TR).lower())
    for key, aliases in _ALIASES.items():
        if any(s.startswith(a) for a in aliases):
            return key
    return None


def load_labels(path):
    df = pd.read_csv(path, dtype=str).fillna("")
    for col in ("path", "period", "building"):
        if col not in df.columns:
            raise ValueError(f"{path}: missing column '{col}'")
    df["period"] = df["period"].map(lambda p: normalize_period(p) or p)
    bad = sorted(set(df["period"]) - set(CLASSES))
    if bad:
        raise ValueError(f"{path}: unknown periods {bad}")
    if (df["building"] == "").any():
        raise ValueError(f"{path}: every row needs a building id")
    if "flag" not in df.columns:
        df["flag"] = ""
    df["label"] = df["period"].map(CLASSES.index)
    return df.reset_index(drop=True)


def group_split(labels, groups, seed, n_test=5, n_val=4):
    """Building-level split: no building appears in two of train / val / test.

    StratifiedGroupKFold keeps class proportions roughly equal: about 20% of buildings go to
    test and 20% of the rest to validation. Different seeds give different splits.
    """
    labels, groups = np.asarray(labels), np.asarray(groups)
    idx = np.arange(len(labels))
    outer = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=seed)
    rest, test = next(outer.split(idx, labels, groups))
    inner = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=seed)
    tr, va = next(inner.split(rest, labels[rest], groups[rest]))
    train, val = rest[tr], rest[va]
    sets = [set(groups[s]) for s in (train, val, test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "building leak"
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def sample_shots(train_idx, labels, k, seed):
    """k images per class from the training split; k=None keeps all of it."""
    if k is None:
        return np.asarray(train_idx)
    rng = np.random.RandomState(1000 + seed)
    labels = np.asarray(labels)
    out = []
    for c in np.unique(labels[train_idx]):
        cand = np.asarray(train_idx)[labels[train_idx] == c]
        out.extend(rng.choice(cand, size=min(k, len(cand)), replace=False).tolist())
    return np.sort(out)
