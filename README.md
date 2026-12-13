# CekModus: deteksi penipuan SMS/WhatsApp (NLP + LLM)

## Dataset
SMS spam bahasa Indonesia (Yudi Wibisono): http://bit.ly/yw_sms_spam_indonesia
Label 0 normal, 1 penipuan, 2 promo. Simpan CSV (kolom `Teks`, `label`) sebagai `data/sms.csv`.

## 1. Training (Google Colab, GPU T4)
Upload cekmodus.zip, lalu jalankan:

    !unzip cekmodus.zip
    %cd cekmodus
    # upload sms.csv ke folder data
    !python train.py data/sms.csv
    !zip -r model.zip model

Unduh model.zip dan ekstrak di folder proyek.

## 2. Menjalankan web (Windows PowerShell)
    pip install -r requirements.txt
    $env:LLM_API_KEY="kunci_groq_kalian"
    python app.py

Buka http://127.0.0.1:5000. Jika model TF-IDF gagal dimuat: `python train.py data/sms.csv --tanpa-bert`.
Untuk penyedia lain (API kompatibel OpenAI), set juga `LLM_URL` dan `LLM_MODEL`.

## 3. Banding prompt
    python banding_prompt.py

## Inovasi
Sorotan tanda bahaya (tautan, APK, nomor, OTP), penjelasan modus dan saran oleh LLM, serta perbandingan TF-IDF, IndoBERT, dan 3 prompt.

## Keterbatasan dan pengembangan
Dataset kecil dan lama, belum membaca gambar/APK, LLM butuh internet. Pengembangan: tambah data modus baru, OCR tangkapan layar, bot WhatsApp.
