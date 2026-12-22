"""Gradio demo: upload a photo, optionally degrade it, see the period, the per-modality votes
and the Turkish features that support the decision.

  pip install gradio && python app.py        (in Colab: share link printed)
"""
import gradio as gr

from extract_features import corrupt
from heritage.infer import Predictor

P = Predictor("results/model/bundle.pt")


def run(img, cond):
    if img is None:
        return None, None, None, ""
    img = corrupt(img.convert("RGB"), cond, 0)
    r = P.predict(img)
    ev = "\n".join(f"• {d}  (benzerlik {s:.2f})" for d, s in r["evidence"])
    return img, r["fused"], {"Sadece metin": max(r["text"], key=r["text"].get),
                             "Sadece görüntü": max(r["image"], key=r["image"].get),
                             "Birleşik": r["prediction"]}, ev


demo = gr.Interface(
    fn=run,
    inputs=[gr.Image(type="pil", label="Yapının fotoğrafı"),
            gr.Radio(["clean", "blur", "dark", "lowres", "occlude", "jpeg"], value="clean",
                     label="Girdi koşulu (bozulma testi)")],
    outputs=[gr.Image(label="Modelin gördüğü"), gr.Label(num_top_classes=4, label="Dönem"),
             gr.JSON(label="Modalitelerin kararı"), gr.Textbox(label="Kararı destekleyen özellikler")],
    title="Tarihi yapı dönem tanıma (Bizans · Osmanlı · Roma · Selçuklu)",
    description="Görüntü + Türkçe mimari özellik tanımları. YZM5110 Practical Project.",
)

if __name__ == "__main__":
    demo.launch(share=True)
