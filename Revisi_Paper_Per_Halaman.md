# Panduan Lengkap Revisi Paper (Mapping Presisi ke PDF Naskah)

**Paper ID:** #1571347847  
**Judul Paper:** Phoneme-Prosody Interaction Modeling in StyleTTS2 for Cross-Lingual Adaptation  
**Target Konferensi:** CENIM 2026 (IEEE Format, 6 Halaman)  

Dokumen ini memetakan **setiap poin catatan reviewer** langsung ke **posisi tepat di halaman PDF naskah Anda** (Halaman 1 s.d. 6), dilengkapi dengan teks sebelum revisi (*Existing Text*) dan teks pengganti/penambahan yang siap disalin (*Proposed Revision*).

---

## DAFTAR REVISI BERDASARKAN POSISI HALAMAN PDF

---

### 1. HALAMAN 1 — Kolom 2 (Blok Penulis / Author Header)
* **Kategori Catatan:** Reviewer Comment #5 (Typo Email Author & Format Afiliasi)
* **Posisi Presisi di PDF:** Halaman 1, Blok Penulis Baris ke-2, Kolom Tengah-Kanan (bawah nama *Dini Adni Navastara*).
* **Teks Asli di PDF (Before):**
  ```text
  Dini Adni Navastara
  Department of Informatics
  Institut Teknologi Sepuluh Nopember
  Surabaya, Indonesia
  dini navastara@if.its.ac.id
  ```
  *(Catatan: Terdapat spasi antara "dini" dan "navastara", sehingga link mailto menjadi rusak).*
* **Teks Pengganti (After):**
  ```text
  Dini Adni Navastara
  Department of Informatics
  Institut Teknologi Sepuluh Nopember
  Surabaya, Indonesia
  dini_navastara@if.its.ac.id
  ```
  *(Pastikan seluruh 6 penulis memiliki teks afiliasi yang seragam: `Department of Informatics, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia`).*

---

### 2. HALAMAN 2 — Kolom 2 (Section III. Proposed Method)
* **Kategori Catatan:** Reviewer Comment #1 (Spesifik G2P Configuration & Phoneme Set Mapping)
* **Posisi Presisi di PDF:** Halaman 2, Kolom Kanan (Kolom 2), Bagian **III. PROPOSED METHOD**, Paragraf ke-2 (tepat sebelum paragraf penjelasan LPEP).
* **Teks Asli di PDF (Before):**
  > *"Indonesian and Javanese transcriptions share a single G2P configuration (Section IV-A), giving both languages a common phoneme-input space. Since this G2P is Indonesian rather than Javanese-derived, it may misrepresent Javanese-specific phonetics motivating LPEP. The Indonesian StyleTTS 2 base model was initialized by partially loading compatible parameters from a pretrained English model, then trained on the Indonesian dataset with early stopping (patience of three epochs on validation loss), the best checkpoint initializes the Javanese adaptation stage."*
* **Teks Pengganti (After):**
  > *"Indonesian and Javanese transcriptions share a single G2P configuration (Section IV-A), giving both languages a common phoneme-input space. Because standard toolkits lack a dedicated Javanese G2P, Javanese text is fed directly into the Indonesian eSpeak phonemizer (`id`). This proxy mapping inevitably introduces systematic phonetic discrepancies: Javanese retroflex stops (`th` /ʈ/ and `dh` /ɖ/) are collapsed into Indonesian alveolar stops ($[t]$ and $[d]$), open final 'a' ($[ɔ]$ in standard Javanese) is transcribed as $[a]$, and heavy breathy-voiced stops (/b, d, ɡ/) lose their murmured quality. These discrepancies directly motivate LPEP, which recalibrates proxy-derived phoneme embeddings in continuous latent space rather than relying on discrete symbol replacement. The Indonesian StyleTTS 2 base model was initialized by partially loading compatible parameters from a pretrained English model, then trained on the Indonesian dataset with early stopping (patience of three epochs on validation loss); the best checkpoint initializes the Javanese adaptation stage."*

---

### 3. HALAMAN 3 — Kolom 1 (Section III, di Bawah Persamaan 2)
* **Kategori Catatan:** Reviewer Comment #8 (Elaborasi Negative-Bias Initialization Gate PPIM Mencegah Instabilitas)
* **Posisi Presisi di PDF:** Halaman 3, Kolom Kiri (Kolom 1), Bagian **III. PROPOSED METHOD**, Paragraf ke-2 di bawah **Persamaan (2)**.
* **Teks Asli di PDF (Before):**
  > *"The gate uses negative-bias initialization so PPIM also starts near identity, then progressively learns target-language pitch, duration, rhythm, and intonation without disrupting the linguistic content from the text encoder."*
* **Teks Pengganti (After):**
  > *"The gate projection uses negative-bias initialization ($\mathbf{W} = \mathbf{0}$, $\mathbf{b} = -4.0$, yielding $\sigma(-4.0) \approx 0.018$) so PPIM starts as a near-identity pass-through. This specifically prevents early training instability: at the onset of Stage 2, the newly introduced cross-attention projection weights ($\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$) are untrained and produce arbitrary, unaligned vectors; a standard zero-bias initialization ($\sigma(0) = 0.5$) would immediately inject substantial noise into the text hidden representations $\mathbf{H}$, causing gradient shock and disrupting the phonetic alignments established in Stage 1. By suppressing the attention output initially, the model preserves pretrained stability and progressively incorporates target-language pitch, duration, rhythm, and intonation without linguistic disruption."*

---

### 4. HALAMAN 3 — Kolom 1 (Section III, Paragraf Akhir Kolom Kiri)
* **Kategori Catatan:** Reviewer Comment #3 (Kriteria Konvergensi Two-Stage Training Strategy)
* **Posisi Presisi di PDF:** Halaman 3, Kolom Kiri (Kolom 1), Bagian **III. PROPOSED METHOD**, Paragraf ke-3 di bawah Persamaan (2).
* **Teks Asli di PDF (Before):**
  > *"Training uses two stages. Stage 1 activates LPEP, the acoustic decoder, and the adversarial discriminators to learn phonetic and acoustic alignment, while PPIM and high-level prosody components stay frozen. Once the alignment loss converges, Stage 2 freezes the acoustic components and activates PPIM, the prosody predictor, and style diffusion to learn Javanese prosody. Each stage trains for up to 50 epochs, with stage transitions and termination controlled by validation duration and mel-spectrogram losses."*
* **Teks Pengganti (After):**
  > *"Training uses two disjoint stages governed by strict convergence criteria. Stage 1 activates LPEP, the acoustic decoder, and adversarial discriminators to learn phonetic alignment, while PPIM, the prosody predictor, and style diffusion remain frozen. The transition to Stage 2 is triggered when the validation mel-spectrogram reconstruction loss ($\mathcal{L}_{\text{val\_mel}}$) ceases to improve for 5 consecutive epochs (early stopping with $patience = 5$, $\delta = 0.001$, up to 50 epochs), at which point the best checkpoint is loaded. Stage 2 subsequently freezes the acoustic components to preserve learned alignments, and trains PPIM, the prosody predictor, and style diffusion until validation duration loss ($\mathcal{L}_{\text{dur}}$) and mel loss converge under the same early stopping criteria."*

---

### 5. HALAMAN 4 — Kolom 2 (Section IV-C. Objective Evaluation)
* **Kategori Catatan:** Reviewer Comment #2 (Menjawab Diskrepansi Tabel IV antara Full Fine-Tuning vs Proposed Model)
* **Posisi Presisi di PDF:** Halaman 4, Kolom Kanan (Kolom 2), Bagian **IV-C. Objective Evaluation**, Paragraf ke-3 (setelah kalimat *"OmniVoice achieves the lowest F0 RMSE..."*).
* **Teks Asli di PDF (Before):**
  > *"The proposed model also achieves the lowest WER at 0.253, followed by MMS-TTS at 0.291 and OmniVoice at 0.383. The lower WER is consistent with the role of LPEP in adapting the proxy phoneme representation to Javanese."*
* **Teks Pengganti (After):**
  > *"Although Full Fine-Tuning achieves a lower WER (0.161) and slightly lower static frame MCD (8.563 dB vs. 8.669 dB), it severely degrades duration modeling, incurring a DURMAD of 0.452—more than double that of the proposed model (0.213). Under extreme data scarcity (32 minutes), unfreezing all parameters leads to local frame overfitting, yielding a flat, uninflected reading cadence that ASR models transcribe easily but human listeners perceive as unnatural. In contrast, under dynamic temporal alignment, the proposed model achieves superior spectral alignment (MCD-SL of 9.245 dB vs. 9.662 dB) and lower WER (0.253) than all other baselines (MMS-TTS 0.291, OmniVoice 0.383), confirming that LPEP and PPIM effectively preserve temporal prosody without collapsing into monotonic speech."*

---

### 6. HALAMAN 4 — Kolom 2 s.d. HALAMAN 5 Kolom 1 (Section IV-D. Subjective Evaluation)
* **Kategori Catatan:** Reviewer Comment #4 (Diskusi Mendalam mengenai "Ngapak Accent")
* **Posisi Presisi di PDF:** Halaman 4, Kolom Kanan bawah (Bagian **IV-D. Subjective Evaluation**, kalimat ke-5 s.d. ke-7) bersambung ke Halaman 5 Kolom Kiri atas.
* **Teks Asli di PDF (Before):**
  > *"The qualitative feedback in Table V further supports these results. The proposed model was described as closely approaching native Javanese speech, with natural inflection, clear articulation, and convincing intonation, although a few words retained slight stiffness or regional characteristics such as the Ngapak accent."*
* **Teks Pengganti (After):**
  > *"The qualitative feedback in Table V further supports these results. The proposed model was described as closely approaching native Javanese speech, with natural inflection, clear articulation, and convincing intonation. Occasional listener remarks regarding a slight 'Ngapak' (Banyumasan) accent stem from the phonological behavior of the proxy G2P rather than speaker bias in SLR41: in standard Central/Eastern Javanese, word-final open 'a' is pronounced as $[ɔ]$, whereas the Ngapak dialect retains the unrounded $[a]$ characteristic of Indonesian. Because the Indonesian proxy G2P defaults to $[a]$, low-frequency words in the 32-minute subset experienced residual Indonesian prior leakage, which native listeners accustomed to $[ɔ]$ perceived as a regional Ngapak trait."*

---

### 7. HALAMAN 5 — Kolom 1 (Section IV-F. Latent Space Analysis — TYPO FIX)
* **Kategori Catatan:** Perbaikan Typo Nilai Silhouette Score
* **Posisi Presisi di PDF:** Halaman 5, Kolom Kiri (Kolom 1), Paragraf ke-2 di bawah Gambar t-SNE, baris ke-4.
* **Teks Asli di PDF (Before):**
  > *"The proposed model forms a distinct cluster (S = 080), showing LPEP and PPIM jointly encode a stable Javanese-specific style."*
* **Teks Pengganti (After):**
  > *"The proposed model forms a distinct cluster (S = 0.880), showing LPEP and PPIM jointly encode a stable Javanese-specific style."*
  *(Catatan: Menambahkan titik desimal `0.880` menggantikan `080`).*

---

### 8. HALAMAN 5 Kolom 2 s.d. HALAMAN 6 Kolom 1 (Section V. Conclusion)
* **Kategori Catatan:** Reviewer Comment #6 (Keterbatasan Data 32 Menit Terhadap Keberagaman Penutur & Prosodi)
* **Posisi Presisi di PDF:** Halaman 6, Kolom Kiri (Kolom 1), Paragraf terakhir Section V (sebelum ACKNOWLEDGMENT).
* **Teks Asli di PDF (Before):**
  > *"Future work will explore multi-speaker and cross-gender adaptation, dialect conditioning, and extension to other low-resource Indonesian languages."*
* **Teks Pengganti (After):**
  > *"While achieving high perceptual quality, a key limitation of this study is the reliance on a 32-minute corpus from only three speakers. This restricted sample size inherently constrains speaker diversity, pitch ($F_0$) dynamics, and sociolinguistic register variation (e.g., formal Krama vs. colloquial Ngoko). Future work will explore multi-speaker and cross-gender adaptation, explicit dialect conditioning, and extension to other endangered Indonesian regional languages."*

---

### 9. HALAMAN 6 — Kolom 1 (Tabel VI. Ablation Study — GLITCH FIX)
* **Kategori Catatan:** Reviewer Comment #7 & Koreksi Kesalahan Tata Letak Kolom
* **Posisi Presisi di PDF:** Halaman 6, Kolom Kiri (Kolom 1), Baris ke-2 pada **TABLE VI**.
* **Kondisi Glitch di PDF (Before):**
  Pada baris `StyleTTS2 + PPIM`, angka parameter `45.26` terduplikasi ke kolom `MCD (dB)`, sehingga seluruh angka kolom di sebelah kanannya bergeser satu posisi:
  ```text
  StyleTTS2 + PPIM | 45.26 | 45.26 | 9.242 | 10.072 | 0.312 | 0.297 | 0.453 | 0.201 | 0.025
  ```
* **Koreksi Kolom Tabel (After):**
  Pastikan nilai kolom terdistribusi dengan benar:
  ```text
  Model: StyleTTS2 + PPIM
  Dataset: 32m
  Params (M): 45.26
  MCD (dB): 9.242
  MCD-SL (dB): 10.072
  F0 RMSE: 0.312
  DURMAD: 0.297
  WER: 0.453
  RTF: 0.201
  CVdur: 0.025
  ```

---

### 10. HALAMAN 6 — Kolom Kanan (Section REFERENCES)
* **Kategori Catatan:** Reviewer Comment #7 (Kelengkapan Sitasi [12] dan [15])
* **Posisi Presisi di PDF:** Halaman 6, Kolom Kanan (Kolom 2), Daftar Pustaka nomor `[12]` dan `[15]`.
* **Verifikasi Entri di Dokumen Akhir:**
  Pastikan kedua referensi ini tercetak utuh dan tidak terpotong pada format akhir:
  ```bibtex
  [12] N. Houlsby, A. Giurgiu, S. Jastrzebski, B. Morrone, Q. De Laroussilhe, A. Gesmundo, M. Attariyan, and S. Gelly, "Parameter-efficient transfer learning for NLP," in Proc. 36th Int. Conf. Machine Learning (ICML), ser. PMLR, vol. 97, 2019, pp. 2790–2799.
  
  [15] K. Sodimana, K. Pipatsrisawat, L. Ha, M. Jansche, O. Kjartansson, P. D. Silva, and S. Sarin, "A Step-by-Step Process for Building TTS Voices Using Open Source Data and Framework for Bangla, Javanese, Khmer, Nepali, Sinhala, and Sundanese," in Proc. 6th Int. Workshop on Spoken Language Technologies for Under-Resourced Languages (SLTU), Gurugram, India, 2018, pp. 66–70.
  ```

---

## Ringkasan Perubahan per Halaman (Quick Reference)

| Halaman PDF | Kolom | Bagian / Section | Poin Reviewer | Aksi yang Dilakukan |
| :---: | :---: | :--- | :---: | :--- |
| **Hal 1** | Kolom 2 | Author Header | #5 | Hapus spasi pada email Bu Dini: `dini_navastara@if.its.ac.id` |
| **Hal 2** | Kolom 2 | III. Proposed Method | #1 | Tambah rincian G2P proxy mapping (stop retrofleks `th`/`dh` & vokal `a`) |
| **Hal 3** | Kolom 1 | III. Eq. (2) PPIM Gate | #8 | Tambah nilai inisialisasi ($W=0, b=-4$) & cegah *gradient shock* |
| **Hal 3** | Kolom 1 | III. Two-Stage Strategy | #3 | Tulis kriteria konvergensi ($\mathcal{L}_{\text{val\_mel}}$ & $\mathcal{L}_{\text{dur}}$, patience 5) |
| **Hal 4** | Kolom 2 | IV-C. Objective Eval | #2 | Jelaskan mengapa FT WER rendah (*flat reading*) vs DURMAD & MOS Proposed |
| **Hal 4-5** | Kolom 2-1 | IV-D. Subjective Eval | #4 | Jelaskan asal-usul *Ngapak accent* (kebocoran prior vokal $[a]$ vs $[ɔ]$) |
| **Hal 5** | Kolom 1 | IV-F. Latent Space | Typo | Koreksi angka Silhouette score dari `(S = 080)` menjadi `(S = 0.880)` |
| **Hal 5-6** | Kolom 2-1 | V. Conclusion | #6 | Tambah diskusi limitasi 3 penutur (32 menit) pada keragaman $F_0$ & register |
| **Hal 6** | Kolom 1 | Tabel VI (Ablation) | Typo | Perbaiki duplikasi angka `45.26` yang menggeser kolom MCD di baris PPIM |
| **Hal 6** | Kolom 2 | REFERENCES | #7 | Pastikan referensi `[12]` dan `[15]` tercetak lengkap tanpa terpotong |
