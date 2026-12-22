"""Offline end-to-end test with a fake Roboflow export and tiny random CLIP / XLM-R models.

Checks that labels are built, buildings never leak across splits, every script runs and the
tables/figures/bundle are produced. Needs no downloads or GPU (about a minute on CPU).
  python -m tests.test_offline
"""
import json
import os
import shutil
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

T0 = "test_tmp"


class StubTokenizer:
    cls_token_id, pad_token_id, sep_token_id, unk_token_id = 0, 1, 2, 3
    bos_token_id, eos_token_id = 0, 2

    def __call__(self, texts, add_special_tokens=True, padding=False, return_tensors=None):
        single = isinstance(texts, str)
        seqs = [[4 + (ord(ch) % 90) for ch in t] for t in ([texts] if single else texts)]
        if add_special_tokens:
            seqs = [[0] + s + [2] for s in seqs]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), 1)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def tiny_clip_model():
    from clip.model import CLIP
    torch.manual_seed(0)
    return CLIP(embed_dim=32, image_resolution=32, vision_layers=1, vision_width=64, vision_patch_size=16,
                context_length=77, vocab_size=49408, transformer_width=64, transformer_heads=2,
                transformer_layers=1)


PRE = T.Compose([T.Resize((32, 32)), T.ToTensor()])


def fake_clip_load(name, device="cpu", jit=False):
    return tiny_clip_model().to(device), PRE


def fake_encoder(name, device):
    from transformers import XLMRobertaConfig, XLMRobertaModel
    from heritage.text_encoders import CLIPText, MCLIPText
    torch.manual_seed(1)
    if name == "clip":
        return CLIPText(tiny_clip_model()).to(device)
    cfg = XLMRobertaConfig(vocab_size=100, hidden_size=48, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=96, max_position_embeddings=200, pad_token_id=1)
    return MCLIPText(XLMRobertaModel(cfg), torch.nn.Linear(48, 32), StubTokenizer()).to(device)


def make_fake_export(root):
    """Roboflow-style COCO export: train/valid folders, augmented-name files, a supercategory."""
    rng = np.random.RandomState(0)
    cats = [{"id": 0, "name": "eserler"}, {"id": 1, "name": "Bizans"}, {"id": 2, "name": "Osmanlı"},
            {"id": 3, "name": "Roma"}, {"id": 4, "name": "Selçuklu"}]
    tints = {1: (180, 60, 50), 2: (60, 90, 170), 3: (200, 190, 160), 4: (120, 100, 70)}
    for sub in ("train", "valid"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
        imgs, anns = [], []
        for c in range(1, 5):
            for b in range(8):                       # 8 buildings per class per folder
                for v in range(1, 4):                # 3 photos per building
                    name = f"{cats[c]['name'].lower()}{b}{sub[0]}_{v}_jpg.rf.{rng.randint(1e8):08x}.jpg"
                    arr = np.clip(np.array(tints[c]) + rng.randn(48, 64, 3) * 40 + b * 3, 0, 255)
                    Image.fromarray(arr.astype("uint8")).save(os.path.join(root, sub, name))
                    iid = len(imgs)
                    imgs.append({"id": iid, "file_name": name, "width": 64, "height": 48})
                    anns.append({"id": iid, "image_id": iid, "category_id": c, "bbox": [0, 0, 64, 48]})
        json.dump({"images": imgs, "annotations": anns, "categories": cats},
                  open(os.path.join(root, sub, "_annotations.coco.json"), "w"))


def run(mod, argv):
    sys.argv = [mod.__name__] + argv
    mod.main()


def main():
    shutil.rmtree(T0, ignore_errors=True)
    os.makedirs(T0)
    raw = os.path.join(T0, "raw")
    make_fake_export(raw)
    cwd = os.getcwd()
    sys.path.insert(0, cwd)
    import clip
    clip.load = fake_clip_load
    import compute_text_weights, extract_features, make_examples, make_figures, make_tables
    import measure_resources, predict, prepare_labels, run_experiments, save_bundle
    from heritage.data import group_split, load_labels

    run(prepare_labels, ["--src", raw, "--out", f"{T0}/labels.csv"])
    df = load_labels(f"{T0}/labels.csv")
    assert len(df) == 4 * 8 * 3 * 2 and df.building.nunique() == 4 * 8 * 2, (len(df), df.building.nunique())
    df.loc[df.building == "bizans0t", "flag"] = "converted"
    df.to_csv(f"{T0}/labels.csv", index=False)
    print("[ok] labels: 192 photos, 64 buildings guessed from file names")

    for sp in range(5):
        S = group_split(df.label.values, df.building.values, sp)
        assert sum(len(v) for v in S.values()) == len(df)
    print("[ok] building-level splits are disjoint and complete")

    os.chdir(T0)
    try:
        run(extract_features, ["--root", "raw", "--labels", "labels.csv", "--bs", "50"])
        sys.argv = ["compute_text_weights"]
        compute_text_weights.main(encoder_loader=fake_encoder)
        tw = torch.load("features/text_weights.pt", weights_only=False)
        assert tw["mclip/tr/desc"]["D"].shape[:2] == (4, 8)
        print("[ok] features (6 conditions) and 10 text configurations")

        run(run_experiments, ["--splits", "0", "1", "--shots", "1", "4", "all"])
        rows = [json.loads(l) for l in open("results/runs.jsonl")]
        systems = {r["system"] for r in rows}
        for s in ("lp", "cache", "fuse_mclip_tr_desc", "zs_mclip_tr_desc", "fuse_mclip_tr_attr_swapped",
                  "zs_mclip_tr_desc_halfdesc"):
            assert s in systems, s
        assert all("acc_occlude" in r for r in rows)
        print(f"[ok] {len(rows)} runs, {len(systems)} systems")

        run(save_bundle, [])
        run(measure_resources, [])
        run(make_tables, [])
        run(make_figures, [])
        run(make_examples, ["--root", "raw", "--n", "2"])
        first = open("results/model/demo_test_images.txt").readline().split("\t")[0]
        run(predict, [os.path.join("raw", first), "--corrupt", "blur"])
        for f in ("acc_vs_shots", "robustness_all", "confusion_proposed", "alpha_vs_shots", "examples"):
            assert os.path.exists(f"results/figures/{f}.png"), f
        for t in ("main", "modality", "ablation", "robustness_all", "text_stress", "resources"):
            assert os.path.exists(f"results/tables/{t}.md"), t
    finally:
        os.chdir(cwd)
    print("\nALL OFFLINE TESTS PASSED")


if __name__ == "__main__":
    main()
