import os, re, joblib
from flask import Flask, request, render_template
from markupsafe import Markup, escape
from prep import bersihkan
from llm import PROMPTS, tanya

LABEL = ["Normal", "Penipuan", "Promo"]
TANDA = {
  "Tautan": r"(?:https?://|www\.)\S+|\b\S+\.(?:com|id|ly|me|xyz)\b\S*",
  "File APK": r"\S*\.apk\b|\bapk\b",
  "Nomor HP/rekening": r"\+?\d[\d\-]{8,}\d",
  "Data rahasia": r"\b(?:otp|pin|password|kata sandi|cvv)\b",
  "Desakan atau iming-iming": r"\b(?:segera|hadiah|menang|pemenang|diblokir|transfer|gratis|klik)\b",
}
app = Flask(__name__)
tfidf = joblib.load("model/tfidf.joblib")
bert = None
if os.path.isdir("model/indobert"):
    from transformers import pipeline
    bert = pipeline("text-classification", model="model/indobert")

def sorot(teks):
    pola = "|".join(f"(?:{p})" for p in TANDA.values())
    hasil, akhir = Markup(""), 0
    for m in re.finditer(pola, teks, re.I):
        hasil += escape(teks[akhir:m.start()]) + Markup("<mark>%s</mark>") % m.group(); akhir = m.end()
    return hasil + escape(teks[akhir:])

@app.route("/", methods=["GET", "POST"])
def index():
    f, h = request.form, None
    teks = f.get("teks", "").strip()[:2000]
    if teks:
        x = bersihkan(teks)
        p = tfidf.predict_proba([x])[0]
        skor = {"TF-IDF": (LABEL[p.argmax()], p.max())}
        if bert:
            b = bert(x, truncation=True)[0]
            skor["IndoBERT"] = (LABEL[int(b["label"].split("_")[-1])], b["score"])
        utama = "IndoBERT" if bert else "TF-IDF"
        h = dict(utama=utama, label=skor[utama][0], skor=skor, bersih=x, sorot=sorot(teks),
                 tanda=[n for n, pola in TANDA.items() if re.search(pola, teks, re.I)])
        if f.get("llm"):
            try:
                h["llm"] = tanya(teks, f["prompt"])
                vonis = str(h["llm"].get("label", "")).strip().title()
                if vonis in LABEL:
                    h.update(label=vonis, utama="LLM")
            except Exception as e:
                h["galat"] = f"Analisis LLM gagal ({type(e).__name__}). Periksa LLM_API_KEY, model, dan internet."
    return render_template("index.html", h=h, teks=teks, prompts=PROMPTS, f=f)

if __name__ == "__main__":
    app.run(port=5000)
