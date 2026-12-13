import time, pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support as prf
from llm import PROMPTS, tanya

df = pd.read_csv("data/uji_baru.csv")
for p in PROMPTS:
    pred = []
    for t in df.teks:
        try: pred.append(str(tanya(t, p)["label"]).title())
        except Exception as e: print("gagal:", e); pred.append("Gagal")
        time.sleep(2)   # hindari rate limit
    df[p] = pred
    pr, rc, f1, _ = prf(df.label, pred, labels=["Normal","Penipuan","Promo"], average="macro", zero_division=0)
    print(f"{p}: acc {accuracy_score(df.label, pred):.3f} precision {pr:.3f} recall {rc:.3f} f1 {f1:.3f}")
df.to_csv("data/hasil_prompt.csv", index=False)
