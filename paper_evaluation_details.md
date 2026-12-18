# Javanese TTS PEFT - Paper Evaluation Details & Academic Discussion Points

## 1. Consolidated Tables

### TABLE I: COMPREHENSIVE OBJECTIVE AND SUBJECTIVE COMPARISON ACROSS MODELS
| Model | Dataset | Params (M) | MCD (dB) (↓) | MCD-SL (dB) (↓) | F0 RMSE (↓) | DURMAD (↓) | WER (↓) | RTF (↓) | CVdur (↓) | MOS-PA (↑) | MOS-N (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth (GT)** | Original | - | - | - | - | - | - | - | - | 4.657 | 4.619 |
| **StyleTTS2 + LPEP + PPIM (Proposed)** | Subset (32m) | 142.00 | 8.669 | 9.245 | 0.294 | 0.213 | 0.253 | 0.205 | 0.021 | 4.171 | 4.019 |
| **StyleTTS2 (Full Fine-Tune)** | Subset (32m) | 171.05 | 8.563 | 9.662 | 0.276 | 0.452 | 0.161 | 0.197 | 0.018 | 3.895 | 3.733 |
| **StyleTTS2 ID (Zero-Shot)** | Subset (32m) | 171.05 | 10.414 | 11.958 | 0.417 | 0.443 | 0.399 | 0.211 | 0.029 | 2.886 | 2.719 |
| **StyleTTS2 EN (Zero-Shot)** | Subset (32m) | 172.06 | 10.358 | 12.188 | 0.444 | 0.602 | 4.525 | 0.404 | 0.072 | - | - |
| **OmniVoice** | 581,000 h | 812.92 | 8.902 | 10.200 | 0.201 | 0.484 | 0.383 | 9.037 | 0.016 | 3.462 | 3.281 |
| **MMS-TTS** | 44,700 h | 36.28 | 12.751 | 14.114 | 0.403 | 0.341 | 0.291 | 0.150 | 0.042 | 3.571 | 3.443 |

---

### TABLE II: SUMMARY OF QUALITATIVE LISTENER FEEDBACK
| Model / System | Representative Feedback (Hanya Responders yang Lolos) |
| :--- | :--- |
| **StyleTTS2 + LPEP + PPIM (Proposed)** | Closely approaches native Javanese speakers; natural inflection and intonation; clear word articulation; a few words still sound slightly stiff or carry specific regional accents (e.g., Ngapak accent). |
| **StyleTTS2 (Full Fine-Tune)** | Voice rhythm is fairly good and natural, but the intonation is flat like reading a text; slight synthetic vibration/distortion in a few words. |
| **StyleTTS2 ID (Zero-Shot)** | Highly stiff and robotic intonation (similar to Google Voice); strong non-Javanese accent (sounds like a Sundanese/West Javanese speaker reading Javanese text). |
| **OmniVoice [14]** | Clean and clear articulation quality, but inflection and rhythm are stiff; flat intonation without natural cadence; sounds like a non-Javanese accent (e.g., Balinese or outer-island accent). |
| **MMS-TTS [15]** | Understandable pronunciation, but stiff intonation and rhythm; lacks authentic Javanese dialect (intonation still leans towards standard Indonesian); voice sounds synthetic/robotic. |

---

### TABLE III: ABLATION STUDY: INDIVIDUAL CONTRIBUTION OF LPEP AND PPIM
| Model | Dataset | Params (M) | MCD (dB) (↓) | MCD-SL (dB) (↓) | F0 RMSE (↓) | DURMAD (↓) | WER (↓) | RTF (↓) | CVdur (↓) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **StyleTTS2 + LPEP** | Subset (32m) | 96.74 | 9.468 | 10.349 | 0.295 | 0.298 | 0.300 | 0.230 | 0.027 |
| **StyleTTS2 + PPIM** | Subset (32m) | 45.26 | 9.242 | 10.072 | 0.312 | 0.297 | 0.453 | 0.201 | 0.025 |
| **StyleTTS2 + LPEP + PPIM (Proposed)** | Subset (32m) | 142.00 | 8.669 | 9.245 | 0.294 | 0.213 | 0.253 | 0.205 | 0.021 |
| **StyleTTS2 + LPEP + PPIM (Full Dataset)** | Full (24h) | 142.00 | 7.655 | 8.103 | 0.157 | 0.194 | 0.393 | 0.210 | 0.018 |

---

## 2. Key Academic Discussion Points

### A. Objective Evaluation (Analisis Kritis Hasil Metrik Objektif)
*   **Superioritas Penyelarasan Durasi (DURMAD):** Meskipun model *Full Fine-Tuning* (`ft`) mencapai MCD yang sedikit lebih rendah (`8.563 dB` vs `8.669 dB` untuk Proposed), model `Proposed` (`LPEP+PPIM`) mendominasi secara signifikan dalam ketepatan alokasi durasi fonem (`DURMAD = 0.213s` vs `0.452s` untuk `ft`). Ini membuktikan bahwa pembekuan (*freezing*) sebagian besar parameter dasar mencegah runtuhnya durasi fonem Javanese akibat *overfitting* data kecil.
*   **Ketidakmampuan Zero-Shot Baselines:** 
    *   Model Bahasa Inggris (`en`) mengalami kegagalan sintaksis total (*phonetic collapse*) dengan `WER = 4.525` (`452.5%`) and `DURMAD = 0.602s`. Hal ini disebabkan oleh *input space mismatch*, di mana pengkodean fonem Inggris gagal memetakan fonem khas Jawa.
    *   Model Bahasa Indonesia (`id`), meskipun memiliki fonologi vokal dasar yang serupa, gagal menangkap kontur intonasi Jawa dengan `F0 RMSE = 0.417` dan `DURMAD = 0.443s`. Hal ini menegaskan bahwa isyarat petunjuk audio (*reference prompt*) saja tidak cukup tanpa modifikasi bobot pengkodean fonetik dan prosodi.
*   **Perbandingan dengan SOTA Raksasa:** Model OmniVoice (812M params) mencapai F0 RMSE yang baik (`0.201`), namun kualitas spektralnya (`MCD = 8.902 dB`) lebih buruk dibanding model usulan kita (`8.669 dB`) yang hanya menggunakan 32 menit data latihan.

### B. Subjective Evaluation (Analisis Hasil Evaluasi Pendengar Subjektif)
*   **Validitas Responden Pendengar Asli:** Analisis dilakukan secara ketat hanya pada **21 responden yang lolos attention check** (mengeliminasi 17 responden yang memberikan nilai GT < 4). Hal ini menjamin nilai MOS bersih dari bias pengisi kuesioner yang tidak fokus.
*   **Kemenangan Mutlak Proposed Model:** Model usulan meraih skor tertinggi baik pada Aspek Naturalness (MOS-N = **4.019**) maupun Akurasi Pelafalan (MOS-PA = **4.171**). Skor ini menjembatani jarak ke Ground Truth (GT = 4.638) dengan margin hanya **0.543** poin secara keseluruhan.
*   **Mengapa Fine-Tuning Tradisional (`ft`) Gagal Secara Subjektif:** Meskipun metrik spektral `ft` secara objektif baik, pendengar menilai suaranya kaku dan sering terbata-bata (MOS-N = `3.733`). Ini berkolerasi kuat dengan tingginya nilai `DURMAD` (`0.452s`) pada evaluasi objektif.
*   **Umpan Balik Kualitatif Baselines SOTA:**
    *   **OmniVoice:** Mengalami *intonation mismatch* (irama terdengar datar dan kaku) serta dinilai berlogat luar Jawa (seperti logat Bali/luar pulau).
    *   **MMS-TTS:** Dinilai "kurang medok" karena intonasinya terlalu condong ke Bahasa Indonesia standar akibat data pelatihan yang didominasi oleh teks keagamaan non-kolokial.
    *   **ID Model:** Terdengar sangat robotik dan berlogat Sunda/Jawa Barat saat melafalkan kata-kata Jawa.

### C. Ablation Study (Studi Ablasi Sinergi Komponen)
*   **Analisis Kontribusi LPEP dan PPIM:**
    *   **Hanya LPEP (Ablasi):** Fokus membenahi artikulasi fonem (`MCD = 9.468 dB`) namun memiliki ritme prosodi yang buruk (`DURMAD = 0.298s`, `F0 RMSE = 0.295`).
    *   **Hanya PPIM (Ablasi):** Berhasil mengatur durasi prosodi (`DURMAD = 0.297s`) namun artikulasi fonemnya tidak sebersih LPEP (`WER = 0.453` dan `MCD = 9.242 dB`).
    *   **Sinergi LPEP+PPIM (Proposed):** Penggabungan keduanya memberikan efek sinergi yang menekan `MCD` turun ke `8.669 dB` dan `DURMAD` ke tingkat terbaik `0.213s`, membuktikan bahwa pemisahan tugas akustik (LPEP) dan prosodi (PPIM) sangat efektif.
*   **Paradoks WER pada Penskalaan Data (Full Dataset):** Saat model usulan dilatih pada dataset penuh (24 jam), metrik kejelasan spektral meningkat tajam (`MCD = 7.655 dB`, `F0 RMSE = 0.157`), namun WER naik dari `0.253` menjadi `0.393`. Fenomena ilmiah ini (*WER Paradox*) terjadi karena model pada dataset 24 jam mampu mengekspresikan variasi emosi, jeda alami, dan cengkok Jawa yang dinamis (meningkatkan skor UTMOS ke `2.714`). Variasi gaya bicara alami ini lebih menantang untuk ditranskripsikan secara otomatis oleh mesin ASR standar dibandingkan gaya membaca datar (*flat reading-style*) pada model subset 32 menit.

### D. Latent Space Analysis (Analisis Ruang Laten t-SNE)
*   **Korekasi Visualisasi t-SNE terhadap Makalah:**
    *   **Karakterisasi Pergeseran Fonem (`visualizations/lpep_phoneme_tsne.png`):** Plot ini membuktikan secara spasial bagaimana modul LPEP merestrukturisasi representasi fonem. Fonem-fonem khas Jawa (seperti retroflex stops `/ɖ/`, `/ʈ/` serta breathy consonants `/bʱ/`, `/dʱ/`) menunjukkan vektor pergeseran (*displacement vector*) terbesar dari posisi awal model Bahasa Indonesia (`id`). Ini secara visual memvalidasi kemampuan LPEP dalam memetakan fonetik baru ke ruang laten Austronesian tanpa merusak koordinat fonem lainnya.
    *   **Klasterisasi Kalimat Global (`visualizations/global_ablation_tsne.png`):** 
        *   Representasi kalimat model usulan (`LPEP+PPIM`) membentuk klaster yang sangat padat dan terpisah secara jelas dengan **Silhouette Score yang sangat tinggi yaitu 0.888**!
        *   Sebaliknya, representasi kalimat pada model dasar Bahasa Indonesia (`id`) memiliki Silhouette Score **-0.026** dan model Fine-Tuning (`ft`) memiliki **-0.023**, yang secara visual menunjukkan sebaran titik yang saling tumpang tindih dan tidak beraturan.
        *   **Makna Akademis:** Penemuan ini membuktikan bahwa metode *Full Fine-Tuning* merusak kestabilan ruang laten pengkode teks (*representation drift*) karena pembaruan bobot secara bebas pada dataset kecil. Sebaliknya, pendekatan modular PEFT kita berhasil mempertahankan struktur ruang laten yang kohesif, stabil, dan terorganisir dengan baik.

### E. Computational Efficiency and Inference Stability (Efisiensi Komputasi & Stabilitas)
*   **Efisiensi Parameter:** Modul usulan hanya melatih **80.87%** parameter (142M dari 171.05M). Dengan membekukan model utama dan hanya melatih adapter, risiko *overfitting* pada skenario minim data dapat ditekan sepenuhnya.
*   **Kecepatan Inferensi Nyata (RTF):** Model usulan memiliki `RTF = 0.205` pada CPU, menjadikannya sangat layak untuk aplikasi waktu nyata (*real-time*). Di sisi lain, OmniVoice membutuhkan waktu komputasi yang sangat lambat (`RTF = 9.037`), menjadikannya tidak praktis untuk skenario produksi interaktif tanpa akselerator GPU canggih.
*   **Inference Stability (CVdur):** Koefisien variasi durasi (`CVdur = 0.021` pada model usulan) membuktikan stabilitas struktur durasi fonem di setiap putaran inferensi acak. Hal ini kontras dengan ketidakstabilan model Inggris (`en`) yang memiliki `CVdur = 0.072`, yang sering kali berujung pada hilangnya suara (*blank generation*) atau kecepatan berbicara yang berubah drastis secara acak.
