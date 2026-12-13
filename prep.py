import re
SLANG = {"yg":"yang","gk":"tidak","ga":"tidak","gak":"tidak","tdk":"tidak","dgn":"dengan","utk":"untuk","sdh":"sudah","udh":"sudah","blm":"belum","bpk":"bapak","sy":"saya","lu":"kamu","km":"kamu","hub":"hubungi","trf":"transfer","rek":"rekening","dpt":"dapat","bs":"bisa","aja":"saja"}

def bersihkan(t):
    t = str(t).lower()                                      # case folding
    t = re.sub(r"(https?://|www\.)\S+|\S+\.(com|id|ly|me|xyz)\S*", " tautan ", t)
    t = re.sub(r"\+?\d[\d\-]{8,}", " nomor ", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)                      # cleaning
    return " ".join(SLANG.get(k, k) for k in t.split())     # tokenisasi + normalisasi
