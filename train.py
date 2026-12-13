import sys, os, joblib, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from prep import bersihkan

LABEL = ["Normal", "Penipuan", "Promo"]   # 0, 1, 2
try: df = pd.read_csv(sys.argv[1])
except UnicodeDecodeError: df = pd.read_csv(sys.argv[1], encoding="latin-1")
df.columns = [c.strip().lower() for c in df.columns]
df["x"] = df["teks"].map(bersihkan)
df = df[df.x != ""].drop_duplicates("x")
df["y"] = df["label"].astype(int)
print(df.y.value_counts())
tr, sisa = train_test_split(df, test_size=0.3, stratify=df.y, random_state=42)
va, te = train_test_split(sisa, test_size=2/3, stratify=sisa.y, random_state=42)  # 70/10/20
os.makedirs("model", exist_ok=True)

def evaluasi(nama, pred):
    lap = classification_report(te.y, pred, target_names=LABEL, digits=4)
    print(nama, "\n", lap)
    open(f"model/{nama}_laporan.txt", "w").write(lap)
    ConfusionMatrixDisplay.from_predictions(te.y, pred, display_labels=LABEL)
    plt.title(nama); plt.savefig(f"model/{nama}_cm.png"); plt.close()

m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                  LogisticRegression(max_iter=2000, class_weight="balanced"))
m.fit(tr.x, tr.y); joblib.dump(m, "model/tfidf.joblib")
evaluasi("tfidf", m.predict(te.x))

if "--tanpa-bert" not in sys.argv:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nama = "indobenchmark/indobert-base-p1"
    tok = AutoTokenizer.from_pretrained(nama)
    bert = AutoModelForSequenceClassification.from_pretrained(nama, num_labels=3).to(dev)
    enc = lambda s: tok(list(s), padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev)
    def prediksi(s):
        bert.eval()
        with torch.no_grad():
            return [p for i in range(0, len(s), 32) for p in bert(**enc(s[i:i+32])).logits.argmax(1).tolist()]
    opt = torch.optim.AdamW(bert.parameters(), lr=2e-5)
    terbaik = 0
    for ep in range(4):
        bert.train(); acak = tr.sample(frac=1, random_state=ep); total = 0
        for i in range(0, len(acak), 16):
            b = acak.iloc[i:i+16]
            loss = bert(**enc(b.x), labels=torch.tensor(b.y.values).to(dev)).loss
            loss.backward(); opt.step(); opt.zero_grad(); total += loss.item() * len(b)
        akur = (pd.Series(prediksi(list(va.x))).values == va.y.values).mean()
        print(f"epoch {ep+1} loss {total/len(tr):.4f} val_acc {akur:.4f}")
        if akur > terbaik:
            terbaik = akur; bert.save_pretrained("model/indobert"); tok.save_pretrained("model/indobert")
    bert = AutoModelForSequenceClassification.from_pretrained("model/indobert").to(dev)
    evaluasi("indobert", prediksi(list(te.x)))
