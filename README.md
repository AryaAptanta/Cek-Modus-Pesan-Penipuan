# CekModus: Deteksi Penipuan SMS dan WhatsApp Berbasis NLP dan LLM

Project UAS Kecerdasan Buatan, Prodi D3 Manajemen Informatika, Polinema PSDKU Kota Kediri.

Anggota:
- Arya Farrel Aptanta
- M. Azril Mustofa

## Ringkasan

CekModus menerima teks pesan SMS atau WhatsApp, lalu mengklasifikasikannya sebagai **Normal**, **Penipuan**, atau **Promo**. Sistem menyorot tanda bahaya (tautan, file APK, nomor HP/rekening, permintaan OTP, dan kata desakan), serta memakai LLM untuk menjelaskan modus dan memberi saran tindakan.

## Tautan

- Repository: -
- Web (demo): -
- Model (model.zip): -

## Dataset

**Dataset utama (publik):** SMS berbahasa Indonesia dari Yudi Wibisono, http://bit.ly/yw_sms_spam_indonesia
- 1.143 pesan, tiga label: 0 Normal (567), 1 Penipuan (333), 2 Promo (238)
- Kolom: `Teks`, `label`. Simpan sebagai `data/sms.csv`.

**Dataset uji tambahan (buatan sendiri):** `data/uji_baru.csv`, 30 pesan teks baru. Dibuat oleh penulis dengan bantuan AI, lalu labelnya diperiksa manual. Dataset ini kecil dan hanya dipakai untuk membandingkan prompt, bukan untuk melatih model.

## Cara Menjalankan

### 1. Training model lokal (Google Colab, GPU T4)
Unggah `cekmodus.zip`, lalu jalankan:

    !unzip cekmodus.zip
    %cd cekmodus
    # unggah sms.csv ke folder data
    !python train.py data/sms.csv
    !zip -r model.zip model

Unduh
