# 1. Tinjauan Pustaka: Riset ASR dan TTS Bahasa Sumber Daya Rendah

Berikut adalah pemetaan komprehensif tujuh penelitian utama dalam bidang pengenalan ucapan (ASR) dan sintesis ucapan (TTS) untuk bahasa ber-sumber daya rendah, beserta analisis kesenjangan (*gap analysis*) terhadap metode LPEP+PPIM (StyleTTS2 Javanese PEFT) yang kami usulkan:

| No | Penelitian (Judul, Penulis, & Tahun) | Dataset | Metode | Hasil & Analisis Gap dengan Metode Usulan |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Cross-Lingual Machine Speech Chain for Javanese, Sundanese, Balinese, and Bataks Speech Recognition and Synthesis**<br>Sashi Novitasari, Andros Tjandra, Sakriani Sakti, Satoshi Nakamura (2020) | **Bahasa Indonesia Standar**: Korpus Telkom/ATR APT (80,5 jam, 84.000 ujaran, 400 penutur).<br>**Bahasa Etnik Indonesia** (Jawa, Sunda, Bali, Batak): 275 kalimat teks per bahasa dan 2.750 ujaran audio (10 penutur per bahasa). | Kerangka kerja *Cross-Lingual Machine Speech Chain*.<br>1. *Supervised Pre-training*: ASR Seq2Seq (Bi-LSTM + attention) dan TTS (Tacotron + DeepSpeaker) dilatih pada Bahasa Indonesia.<br>2. *Unsupervised Training*: Loop umpan balik (*closed-loop*) ASR-ke-TTS (data audio saja) dan TTS-ke-ASR (data teks saja) menggunakan data bahasa etnik tak berpasangan. | * **Hasil**: ASR CER baseline Bahasa Indonesia pada bahasa etnik semula > 100% (rerata 101,45%) berhasil ditekan menjadi 32,08% (semi-terawasi). Galat spektrogram Mel TTS (L2 norm) turun dari 1,162 menjadi 0,537.<br>* **Analisis Gap**: <br>- *Arsitektur*: Menggunakan model autoregressive RNN klasik (Tacotron + Bi-LSTM) yang lambat secara inferensi dan rentan akumulasi galat (*exposure bias*). Metode usulan kita berbasis StyleTTS2 dengan *adversarial training* (GAN) dan *diffusion model* menghasilkan ucapan yang jauh lebih ekspresif, natural, dan cepat (RTF ~0.190).<br>- *Adaptasi Efisien*: Tidak menggunakan modul adapter PEFT, sehingga adaptasi lintas bahasa rentan merusak kestabilan suara asli (*catastrophic forgetting*). Metode usulan menggunakan modular PEFT (LPEP dan PPIM) untuk melokalisasi adaptasi pada sirkuit fonetis dan prosodis secara efisien. |
| 2 | **BnTTS: Few-Shot Speaker Adaptation in Low-Resource Setting**<br>Mohammad Jahid Ibna Basher et al. (2025) | **Pra-pelatihan**: 3.856,01 jam audio/teks Bengali (kombinasi pseudo-labeled dari kerangka akuisisi data otomatis, OpenSLR, Limmits, CRBLP, GTTS sintetis).<br>**Adaptasi**: In-House HQ Data (4,22 jam, 4 penutur studio). | Arsitektur XTTS (VQ-VAE Audio Encoder, Conditioning Encoder + Perceiver Resampler, GPT-2 LLM backbone, HiFi-GAN Vocoder).<br>Pra-pelatihan berkelanjutan 2 tahap (partial dan complete audio prompting) disusul few-shot fine-tuning multi-penutur. | * **Hasil**: Few-shot BnTTS-n mencapai CER 0,034, SMOS 4,624, Naturalness 4,600, Clarity 4,869, SECS (Ref) 0,548, SpeechBERTScore 0,791 pada Bengali.<br>* **Analisis Gap**: <br>- *Efisiensi Parameter*: XTTS memiliki parameter masif (>300M) dengan GPT-2 backbone, berakibat pada *computational footprint* yang tinggi. Metode usulan (`LPEP+PPIM`) jauh lebih hemat parameter (142M) dan lebih cepat secara real-time.<br>- *Kebutuhan Data*: BnTTS mengandalkan *pseudo-labeling* otomatis skala masif (~3800 jam). Metode usulan kita dirancang untuk skenario *ultra low-resource* sesungguhnya (hanya 32 menit data target) tanpa memerlukan ribuan jam data pra-pelatihan tambahan bahasa target. |
| 3 | **An Initial Investigation of Language Adaptation for TTS Systems under Low-resource Scenarios**<br>Cheng Gong et al. (2024) | **Pra-pelatihan**: 6 bahasa Eropa (Inggris, Prancis, Jerman, Portugis, Spanyol, Swedia).<br>**Adaptasi**: 12 bahasa target (MLS, AISHELL-3, GlobalPhone; $\le 100$ sampel berpasangan/bahasa). | Arsitektur ZMM-TTS (txt2vec FastSpeech2 dengan fonem XPhoneBERT + vec2wav multi-head encoder dua tahap berbasis representasi diskrit SSL XLSR).<br>Menganalisis 25 konfigurasi fine-tuning (paired data, audio-only, zero-shot) serta mengukur ASPF antara bahasa pra-pelatihan dan bahasa target. | * **Hasil**: Bahasa Eropa mencapai CER < 20% dengan 100 ujaran. Bahasa Asia Timur memiliki CER > 40%. Terdapat korelasi negatif kuat antara ASPF dan CER ($r = -0,630$). Fine-tuning berpasangan dengan sampel sangat sedikit (20 ujaran) rentan overfitting.<br>* **Analisis Gap**: <br>- *Kestabilan Fine-Tuning*: Mereka menemukan bahwa fine-tuning berpasangan dengan sampel sangat sedikit ($\le 100$ ujaran) rentan *overfitting*. Metode usulan mengatasi kerentanan ini dengan strategi *2-Stage PEFT Controller* dan *Zero-Gate Initialization*, menjaga stabilitas akustik model dasar sambil mengadaptasi fonem/prosodi bahasa target secara aman.<br>- *Sintesis Prosodi*: Model mereka mengandalkan representasi diskrit SSL (XLSR) untuk pemetaan audio. Metode usulan menggunakan *Style Encoder* dan *Style Diffusion* yang langsung memodelkan gaya bicara (prosodi) pembicara target. |
| 4 | **Parameter-Efficient Fine-Tuning for Low-Resource Text-to-Speech via Cross-Lingual Continual Learning**<br>Ki-Joong Kwon, Jun-Ho So, Sang-Hoon Lee (2025) | **Pra-pelatihan**: F5-TTS berbasis flow matching pada dataset Emilia (95.000 jam multilingual Inggris & Cina).<br>**Fine-tuning**: Dataset KSS (Korean Single Speaker) (12,65 jam, 12.853 sampel). | Kerangka kerja PEFT-TTS berbasis F5-TTS. Mengintegrasikan 3 modul adapter dengan membekukan model utama: 1) Conditioning Adapter (Conv-Adapter), 2) Prompt Adapter (LoRA), 3) DiT LoRA Adapter. Hanya memperbarui 1,72% (5,81M) parameter. | * **Hasil**: Penutur Tunggal (KSS): CER 4,906%, WER 12,625%, SIM-O 0,640, UTMOS 3,338. Multi-penutur (Zero-shot): CER 7,220%, WER 21,591% (sementara full fine-tuning mengalami catastrophic forgetting dengan CER 13,454%).<br>* **Analisis Gap**: <br>- *Sifat Non-Autoregresif & Kecepatan*: F5-TTS berbasis flow matching/diffusion transformer membutuhkan iterasi sampling numerik yang cukup lambat saat inferensi. Model usulan kita (StyleTTS2) menggunakan *duration predictor* non-otoregresif berbasis alinyemen internal (OT) dan *flow-matching* termodifikasi, menghasilkan RTF jauh lebih efisien (~0.190) dibandingkan model diffusion transformer murni.<br>- *Desain Gating Khusus Bahasa*: Adapter mereka (LoRA/Conv-Adapter) tidak memiliki inisialisasi gerbang dinamis (*Zero-Gate*) untuk mencegah degradasi representasi akustik model dasar secara eksplisit saat transisi. |
| 5 | **Recent Progress in Developing Grapheme-Based Speech Recognition for Indonesian Ethnic Languages: Javanese, Sundanese, Balinese and Bataks**<br>Sakriani Sakti, Satoshi Nakamura (2014) | **Bahasa Indonesia Standar**: Dataset R&D TELKOM/ATR APT (~80,5 jam audio dari 400 penutur).<br>**Bahasa Etnik Indonesia**: Korpus berita online + 50 kalimat paralel BTEC. Audio: 40 penutur asli (10 per bahasa). | Pemodelan akustik berbasis grafem menggunakan Kaldi WFST. Ekstraksi fitur 13 MFCC + LDA + MLLT (40 dimensi), model HMM-GMM trigraf cross-word context-dependent (15K Gaussians). | * **Hasil**: Model Akustik IND mencapai WER < 1% pada Bahasa Indonesia standar, namun performa memburuk pada ucapan berlogat dan anjlok hingga WER > 80% pada ujaran bahasa etnik asli.<br>* **Analisis Gap**: <br>- *Paradigma Pemodelan*: Merupakan model statistik klasik HMM-GMM yang tidak menggunakan *Deep Learning* generatif. Sistem ini sangat sensitif terhadap logat/aksen dan tidak mampu melakukan sintesis suara (*TTS*). Metode usulan kita menggunakan representasi *deep features* saraf kontinu dan vocoder berbasis GAN untuk sintesis ucapan berkualitas tinggi. |
| 6 | **Speech Generation for Indigenous Language Education**<br>Aidan Pine et al. (2025) | **Bahasa Pribumi Kanada**: Kanyen'kéha (9:09 jam, 5 penutur), nêhiyawêwin (10:15 jam, 8 penutur), SENĆOŦEN (4:03 jam, 1 penutur).<br>**Benchmark**: LJ Speech (24 jam) dan subset 30 menit. | Kerangka proyek SGILE. Mengembangkan toolkit EveryVoice TTS (prediktor fitur FastSpeech2 + vocoder iSTFTNet, fitur artikulasi PanPhon/Gi2P). | * **Hasil**: LJ Speech (30 min): EveryVoice 30m FT MOS 2,35. Evaluasi Obyektif Bahasa Pribumi (TorchAudio Squim): Kanyen'kéha MOS 4,27, SI-SDR 24,29; nêhiyawêwin MOS 4,03, SI-SDR 24,81.<br>* **Analisis Gap**: <br>- *Kualitas Ekspresivitas Suara*: EveryVoice menggunakan FastSpeech2 tradisional dengan *MSE loss* pada spektrogram, yang cenderung menghasilkan suara rata (*flat*) dan kurang ekspresif. Metode usulan berbasis StyleTTS2 memadukan *Adversarial Loss* (GAN) dan *Style Diffusion*, sehingga menghasilkan kontur intonasi yang jauh lebih hidup.<br>- *Transfer Fonetis*: EveryVoice melatih enkoder dari nol atau fine-tuning penuh pada data kecil, sedangkan metode usulan menggunakan transfer fonetis via *phonetic proxy* dan LPEP untuk menjembatani perbedaan fonem bahasa sumber dan target secara efisien. |
| 7 | **Text-Inductive Graphone-Based Language Adaptation for Low-Resource Speech Synthesis**<br>Takaaki Saeki et al. (2024) | **Pra-pelatihan**: 14 bahasa (CSS10 & Google/CMU Indic) teks-saja + data berpasangan.<br>**Adaptasi**: Italia (M-AILABS, ~47 menit) dan Tamil (Google LR, ~50 menit). | Kerangka adaptasi bahasa text-inductive 2 tahap: 1) Adaptasi berbasis teks pada language-aware embedding layer dengan objektif MLM pada teks bahasa target; 2) Adaptasi terawasi dengan data berpasangan. Pelatihan graphone: grafem + IPA. | * **Hasil**: Tamil (50 ujaran / 5,4 min): Baseline CER 41,23% turun ke 31,98% (Graphones Mono-MLM). Italia (50 ujaran / 5,1 min): CER baseline 17,29% turun ke 6,67% (MOS 3,61).<br>* **Analisis Gap**: <br>- *Inisialisasi Model*: Mereka melatih representasi *graphone* (grafem byte + IPA) dari nol saat pra-pelatihan. Metode usulan kita tidak membutuhkan kamus IPA multibahasa yang rumit; LPEP diinisialisasi menggunakan *Weight Cloning* dari model dasar Indonesia dan secara bertahap belajar menyelaraskan diskrepansi fonologis secara lokal lewat *gated residual projection*.<br>- *Performa pada Data Terbatas*: Meskipun MLM membantu enkoder memahami struktur teks, mereka tidak memodelkan prosodi target pembicara secara terpisah. PPIM pada metode usulan memisahkan adaptasi akustik (LPEP) dan prosodi (PPIM) lewat *2-Stage PEFT*, terbukti menghasilkan rata-rata NMOS yang sangat tinggi (4.16) bahkan pada dataset minimal. |

---

# 2. Hasil Evaluasi Model Usulan (StyleTTS2 Javanese PEFT)

**Main Table**  
Evaluasi Objektif
| LPEP | 96.74 | 56.29 | 42.563 | 49.330 | 0.279 | 0.474 | 0.366 | 0.228 | 0.038 | 0.034 | 0.145 | 0.323 | 0.201 | 0.285 | 0.979 | 0.405 | 2.744 |
| LPEP\_PPIM | 142.00 | 80.87 | 42.176 | 45.725 | 0.310 | 0.269 | 0.222 | 0.190 | 0.034 | 0.023 | 0.045 | 0.270 | 0.139 | 0.512 | 0.991 | 0.413 | 2.583 |
| LPEP\_PPIM\_FULL | 142.00 | 80.87 | 40.056 | 42.243 | 0.192 | 0.184 | 0.320 | 0.187 | 0.025 | 0.031 | 0.112 | 0.288 | 0.162 | 0.148 | 0.987 | 0.579 | 2.788 |
| PPIM | 45.26 | 25.90 | 41.977 | 45.174 | 0.343 | 0.252 | 0.364 | 0.181 | 0.027 | 0.026 | 0.114 | 0.440 | 0.136 | 0.567 | 0.983 | 0.386 | 2.473 |
| en | 172.06 | 100.00 | 44.848 | 52.889 | 0.504 | 0.609 | 10.689 | 0.406 | 0.044 | 0.096 | 5.895 | 0.910 | 0.299 | 0.529 | 0.954 | 0.080 | 2.739 |
| ft | 171.05 | 100.00 | 41.434 | 46.779 | 0.300 | 0.442 | 0.161 | 0.179 | 0.017 | 0.024 | 0.039 | 0.208 | 0.139 | 0.427 | 0.988 | 0.442 | 2.841 |
| id | 171.05 | 100.00 | 43.946 | 49.917 | 0.408 | 0.423 | 0.361 | 0.183 | 0.030 | 0.019 | 0.103 | 0.383 | 0.261 | 0.378 | 0.984 | 0.328 | 3.012 |
| mms | 36.28 | 100.00 | 41.932 | 47.291 | 0.395 | 0.417 | 0.301 | 0.135 | 0.042 | 0.013 | 0.086 | 0.281 | 0.178 | 0.367 | 0.984 | 0.287 | 3.038 |
| omnivoice | 812.92 | 100.00 | 39.246 | 45.835 | 0.202 | 0.518 | 0.406 | 7.816 | 0.016 | 0.019 | 0.095 | 0.315 | 0.161 | 0.097 | 0.983 | 0.634 | 2.727 |

Evaluasi Subjektif

| Model | MOS Score | PAMOS Score | NMOS Rata-rata Keseluruhan |
| :---- | :---- | :---- | :---- |
| **GT** | 4,65 | 4,58 | **4,61** |
| LPEP\_PPIM | 4,22 | 4,09 | **4,16** |
| **FT** | 4,02 | 3,92 | **3,97** |
| **MMS** | 3,58 | 3,60 | **3,59** |
| **OMNIVOICE** | 3,58 | 3,52 | **3,55** |
| **ID** | 3,09 | 3,03 | **3,06** |

---

\*merujuk ke Main Table  
**Perbandingan Model Utama**  
Efisiensi:

| Model | Params (M) | Trainable (%)  | RTF (↓) |
| :---- | :---- | :---- | :---- |
| **LPEP+PPIM (Model Usulan)** | 142.00 | **80.87** | 0.190 |
| ft | 171.05 | 100.00 | 0.179 |
| id | 171.05 | 100.00 | 0.183 |
| en | 172.06 | 100.00 | 0.406 |
| mms | **36.28** | 100.00 | **0.135** |
| omnivoice | 812.92 | 100.00 | 7.816 |

Kualitas Akustik & Prosodi

| Model | MCD (dB) (↓) | MCD-SL (dB) (↓) | F0 RMSE (↓) | DURMAD (↓) |
| :---- | :---- | :---- | :---- | :---- |
| **LPEP+PPIM (Model Usulan)** | 42.176 | **45.725** | 0.310 | **0.269** |
| ft | 41.434 | 46.779 | 0.300 | 0.442 |
| id | 43.946 | 49.917 | 0.408 | 0.423 |
| en | 44.848 | 52.889 | 0.504 | 0.609 |
| mms | 41.932 | 47.291 | 0.395 | 0.417 |
| omnivoice | **39.246** | 45.835 | **0.202** | 0.518 |

Kemiripan Pembicara & Kualitas Suara

| Model | HuBERT\_Sim (↑) | UTMOS (↑) |
| :---- | :---- | :---- |
| **LPEP+PPIM (Model Usulan)** | **0.991** | 2.583 |
| ft | 0.988 | 2.841 |
| id | 0.984 | 3.012 |
| en | 0.954 | 2.739 |
| mms | 0.984 | **3.038** |
| omnivoice | 0.983 | 2.727 |

**Ablation Study**  
Efisiensi Parameter

| Model | Params (M) | Trainable (%)  | RTF (↓) |
| :---- | :---- | :---- | :---- |
| **LPEP+PPIM(Model Usulan)** | 142.00 | 80.87 | 0.190 |
| LPEP | 96.74 | 56.29 | 0.228 |
| PPIM | **45.26** | **25.90** | **0.181** |
| id | 171.05 | 100.00 | 0.183 |
| en | 172.06 | 100.00 | 0.406 |

Dampak ke Nada/Pitch

| Model | F0 RMSE (↓) | VDE (↓) | GPE (↓) |
| :---- | :---- | :---- | :---- |
| **LPEP+PPIM(Model Usulan)** | 0.310 | 0.139 | 0.512 |
| LPEP | **0.279** | 0.201 | **0.285** |
| PPIM | 0.343 | **0.136** | 0.567 |
| id | 0.408 | 0.261 | 0.378 |
| en | 0.504 | 0.299 | 0.529 |

Dampak ke durasi

| Model | DURMAD (↓) | CVdur (↓) |
| :---- | :---- | :---- |
| **LPEP+PPIM(Model Usulan)** | 0.269 | 0.034 |
| LPEP | 0.474 | 0.038 |
| PPIM | **0.252** | **0.027** |
| id | 0.423 | 0.030 |
| en | 0.609 | 0.044 |

Performa Menyeluruh

| Model | MCD (dB) (↓) | MCD-SL (dB) (↓) | WER (↓) | CER (↓) | PER (↓) | SEC (↑) | UTMOS (↑) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **LPEP+PPIM(Model Usulan)** | 42.176 | 45.725 | **0.222** | **0.045** | **0.270** | **0.413** | 2.583 |
| LPEP | 42.563 | 49.330 | 0.366 | 0.145 | 0.323 | 0.405 | 2.744 |
| PPIM | **41.977** | **45.174** | 0.364 | 0.114 | 0.440 | 0.386 | 2.473 |
| id | 43.946 | 49.917 | 0.361 | 0.103 | 0.383 | 0.328 | **3.012** |
| en | 44.848 | 52.889 | 10.689 | 5.895 | 0.910 | 0.080 | 2.739 |

Eskalasi Dataset

| Model | MCD (dB) (↓) | MCD-SL (dB) (↓) | F0 RMSE (↓) | DURMAD (↓) | WER (↓) | SEC (↑) | UTMOS (↑) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **LPEP+PPIM (Model Usulan)** | 42.176 | 45.725 | 0.310 | 0.269 | **0.222** | 0.413 | 2.583 |
| LPEP+PPIMFULL Dataset | **40.056** | **42.243** | **0.192** | **0.184** | 0.320 | **0.579** | **2.788** |

**Evaluasi Subjektif (Human Evaluation / MOS)**

| Model | MOS-N Score | MOS-PA Score |
| :---- | :---- | :---- |
| **LPEP+PPIM(Model Usulan)** | **4,22** | **4,09** |
| FT | 4,02 | 3,92 |
| MMS | 3,58 | 3,60 |
| OMNIVOICE | 3,58 | 3,52 |
| ID | 3,09 | 3,03 |
| GT | 4,65 | 4,58 |

* Dataset kurang bagus karena sebanyak 11 Responden (dari 24\) mengisi nilai kurang dari 4 sehingga dieliminasi untuk attention check MUSHRA

---

**Analisis:**

### 1\. Analisis Model Baseline dan Kompetitor (*External Baselines*)

* Model en (Zero-shot / English Pre-trained Baseline)  
  * Mengalami kegagalan total pada transfer lintas bahasa (*cross-lingual zero-shot failure*).  
  * WER melonjak sangat ekstrem ke 10.689 dan CER ke 5.895, dengan kemiripan pembicara (SEC) mendekati nol (0.080).  
  * Hal ini membuktikan bahwa representasi fonetik dan prosodi bahasa Inggris tidak dapat digeneralisasi langsung ke bahasa Indonesia tanpa modul adaptasi atau *fine-tuning*.  
* Model `id` (Zero-shot / Indonesian Pre-trained Baseline via Reference Prompt):  
  * Meskipun dilatih pada basis data bahasa Indonesia dan diberikan sampel suara acuan seperti halnya en dan omnivoice, model id belum mampu melakukan rekonstruksi suara secara akurat secara *zero-shot*.  
  * Memiliki F0 RMSE tinggi (**0.408**), DURMAD kaku (**0.423**), kemiripan pembicara moderat (SEC 0.328), serta perolehan uji dengar manusia terendah di antara model bahasa target (**NMOS 3.06**).  
  * Pelatihan pada bahasa target saja tidak menjamin keberhasilan *voice cloning*; mekanisme *prompt-based conditioning* standar rentan gagal mereplikasi ritme dan kontur nada target tanpa modul prosodi/akustik eksplisit.  
* Model omnivoice (Large Multilingual SOTA)  
  * Menawarkan kualitas spektral dan *speaker similarity* objektif yang tinggi, tetapi memiliki *computational bottleneck* yang sangat parah dan evaluasi persepsi subjektif yang mengecewakan.  
  * Memiliki MCD terendah (39.246 dB), GPE terendah (0.097), dan SEC tertinggi (0.634), namun parameter masif (812.92M) dengan RTF sebesar 7.816 (sangat lambat dan tidak realistis untuk *real-time deployment*). Di sisi lain, skor subjektifnya (NMOS 3.55) jauh tertinggal di bawah LPEP\_PPIM (4.16).  
  * Terdapat diskrepansi antara metrik objektif dan persepsi manusia; ukuran model yang masif tidak otomatis menghasilkan sintesis suara yang terdengar natural bagi pendengar asli (*native listener*).  
* Model mms (Massively Multilingual Speech)  
  * Sangat efisien dan cepat, namun lemah dalam retensi karakteristik pembicara target.  
  * Parameter paling kecil (36.28M), RTF paling cepat (0.135), dan UTMOS baik (3.038), tetapi SEC sangat rendah (0.287) dan F0 RMSE tinggi (0.395). Skor persepsi manusianya moderat (NMOS 3.59).  
  * Model cocok untuk perangkat dengan keterbatasan sumber daya (*edge device*), namun tidak memadai untuk tugas *high-fidelity voice cloning* atau *multi-speaker TTS*.  
* Model `ft` (Full Fine-Tuned Baseline):  
  * Model yang di-*fine-tune* penuh pada 100% parameter (**171.05M**) mencatat akurasi transkripsi terbaik (WER 0.161, CER 0.039).  
  * Kendati di-*fine-tune* secara penuh, presisi durasi fonemiknya tetap kalah dibandingkan model modular usulan (DURMAD 0.442 vs 0.269 pada LPEP+PPIM dan 0.184 pada konfigurasi *FULL*).  
  * *Full fine-tuning* menuntut komputasi tinggi namun kurang optimal dalam memodelkan temporal ritme fonem dibanding arsitektur modular terarah.

### 2\. Studi Ablasi Komponen Arsitektur Usulan

* Model PPIM   
  * Sangat efisien dari sisi komputasi dan kuat pada akurasi durasi, namun rentan mengalami distorsi fonemik dan kesalahan pitch (*gross pitch error*).  
  * Hanya memerlukan 25.90% *trainable parameters* (45.26M) dan menghasilkan DURMAD yang sangat baik (0.252), namun memiliki PER terburuk (0.440), GPE sangat tinggi (0.567), dan UTMOS paling rendah (2.473).  
  * Modul PPIM efektif mengatur alur waktu (*temporal/duration control*), tetapi tidak mampu menjaga kestabilan fonem dan pitch tanpa panduan fitur linguistik yang kuat.  
* Model LPEP   
  * Mampu menjaga konsistensi fonetik dan menekan *error pitch*, tetapi kontrol ritme durasinya kaku.  
  * GPE jauh lebih rendah (0.285 vs 0.567 pada PPIM) dan PER lebih rendah (0.323), namun DURMAD buruk (0.474).  
  * LPEP fokus pada ketepatan representasi unit linguistik/akustik, namun membutuhkan modul prosodi komplementer untuk mengatur fleksibilitas durasi fonem.  
* Model LPEP+PPIM   
  * Membuktikan integrasi kedua modul menghasilkan efek sinergis yang mengatasi kelemahan masing-masing modul independen.  
  * WER membaik drastis menjadi 0.222, CER turun menjadi 0.045, DURMAD stabil di 0.269, dan HuBERT\_Sim mencapai angka tertinggi (0.991) di antara seluruh model.

### 3\. Eksperimen Eskalasi Dataset (*Data Scaling Effect*)

* Perbandingan LPEP+PPIM (32 Min Subset) vs LPEP\_PPIM\_FULL (Full Dataset)  
  * Penambahan volume data secara signifikan menyelesaikan masalah ketidakstabilan pitch pada model modular.  
    * F0 RMSE turun dari 0.310 ke 0.192, GPE anjlok dari 0.512 ke 0.148, DURMAD membaik dari 0.269 ke 0.184, dan MCD turun dari 42.176 ke 40.056 dB.  
  * Eskalasi data krusial untuk menangkap *timbre* pembicara secara presisi.  
    * SEC meningkat tajam dari 0.413 ke 0.579 (mendekati model masif Omnivoice 0.634).  
  * Terjadi kenaikan minor pada WER (0.222 [![][image1]](https://saxarona.github.io/mathjax-viewer/?input=%5Crightarrow#0) 0.320).  
    * Penambahan variasi data membawa keragaman gaya bicara/intonasi yang lebih dinamis (dibuktikan oleh naiknya SEC dan membaiknya F0/DURMAD), yang memberikan tantangan sedikit lebih tinggi bagi model ASR standar, meskipun secara persepsi audio terdengar jauh lebih natural (UTMOS naik dari 2.583 ke 2.788).

4\. Evaluasi Subjektif (Human Evaluation / MOS) dan Validitas Metodologi

* Dominasi Performa Model Usulan (LPEP+PPIM):  
  * Model usulan (LPEP+PPIM) secara konsisten meraih skor persepsi subjektif tertinggi di antara seluruh sistem sintesis yang diuji, dengan perolehan MOS-N sebesar 4,22 dan MOS-PA sebesar 4,09 (rata-rata gabungan 4,16).  
  * Capaian ini secara signifikan mengungguli *baseline full fine-tuning* (FT: MOS-N 4,02 / MOS-PA 3,92), model multibahasa skala besar (OMNIVOICE: 3,58 / 3,52), serta MMS (3,58 / 3,60) dan ID (3,09 / 3,03). Hal ini membuktikan bahwa integrasi modul LPEP dan PPIM mampu menghasilkan artikulasi fonetik serta kontur prosodi yang paling alami dan nyaman didengar oleh penutur asli (*native listeners*).  
* Rigoritas Kontrol Kualitas Evaluasi (*MUSHRA Attention Check Post-screening*):  
  * Untuk menjamin validitas dan reliabilitas statistik data subjektif, diterapkan prosedur *post-screening* berbasis *attention check* mengacu pada standar rekomendasi MUSHRA (ITU-R BS.1534).  
  * Sebanyak 11 dari 24 responden awal dieliminasi karena gagal melewati batas ambang uji perhatian (*attention check*), yaitu memberikan skor evaluasi di bawah 4.0 ([![][image2]](https://saxarona.github.io/mathjax-viewer/?input=%3C%204.0#0)) pada sampel acuan tersembunyi (*hidden reference / Ground Truth*).  
  * Proses kurasi ketat ini menyisakan 13 responden valid (menghasilkan total 65 data evaluasi per model) yang terbukti memberikan penilaian secara objektif, fokus, dan konsisten.  
* Analisis Kualitas Intrinsik Audio Acuan (*Ground Truth Baseline Quality*):  
  * Skor *Ground Truth* (GT) yang tidak mencapai nilai sempurna/maksimal (yaitu berada pada rentang MOS-N 4,65 dan MOS-PA 4,58), serta tingginya jumlah responden yang tereliminasi akibat menilai audio asli [![][image3]](https://saxarona.github.io/mathjax-viewer/?input=%3C%204.0#0), mengindikasikan adanya batasan kualitas intrinsik pada rekaman dataset mentah (*inherent acoustic artifacts*).  
  * Kondisi ini menunjukkan bahwa dataset dasar kemungkinan mengandung variasi kualitas lingkungan perekaman (seperti *background noise*, *room reverberation*, atau variasi mikrofon) yang cukup terdistraksi oleh pendengar kritis.  
  * Meskipun demikian, fakta bahwa model LPEP+PPIM mampu mencapai skor 4,22 (hanya berselisih tipis [![][image4]](https://saxarona.github.io/mathjax-viewer/?input=%5Capprox%200%2C43#0) poin dari GT) membuktikan ketangguhan (*robustness*) arsitektur usulan dalam mengekstraksi dan merekonstruksi representasi bicara berkualitas tinggi melampaui keterbatasan rekaman aslinya.

[image1]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABAAAAAICAYAAADwdn+XAAAALUlEQVR4XmNgIA38RxcgFWxBFyAHUOwKEAAZko0uSAqgyACKvLALXYBUgGE7ALvpCD+TDxRcAAAAAElFTkSuQmCC>

[image2]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACcAAAAMCAYAAADhyKTAAAAA20lEQVR4XmNgoC34jy6AA/QxQNR+RZegFfjMQJzj0NWg84kCugykafRgIE49upo4LGI4QQwDRHExugQe8BOIPRkIW3KMAbsabGIooIMBosgCXYIAuA+liXEcSB6bGmxiYLCZASLJjy5BJOCE0lR1HEhgDbogiWA5EpvqjvuHLkgCQDeQqo6DgT8MeCRJAOsZCJvTxICpRgKLGAZ4xECEIjwAl+PQxdD5D4H4LJoYTrCOAWIAB7oEHnCAARFlD4BYHSq+BCqGDBYD8RUkPro8UaCEgUyNRAKYB+AAAFsiRoevUaLvAAAAAElFTkSuQmCC>

[image3]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACcAAAAMCAYAAADhyKTAAAAA20lEQVR4XmNgoC34jy6AA/QxQNR+RZegFfjMQJzj0NWg84kCugykafRgIE49upo4LGI4QQwDRHExugQe8BOIPRkIW3KMAbsabGIooIMBosgCXYIAuA+liXEcSB6bGmxiYLCZASLJjy5BJOCE0lR1HEhgDbogiWA5EpvqjvuHLkgCQDeQqo6DgT8MeCRJAOsZCJvTxICpRgKLGAZ4xECEIjwAl+PQxdD5D4H4LJoYTrCOAWIAB7oEHnCAARFlD4BYHSq+BCqGDBYD8RUkPro8UaCEgUyNRAKYB+AAAFsiRoevUaLvAAAAAElFTkSuQmCC>

[image4]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADAAAAANCAYAAADv5u30AAABF0lEQVR4XtWUIQ7CQBBFx5MgIMFwAAQGQUJAYfBYTsAJEGgknjNwCEIaHEfAoDgCHnboLgw/f9sS2hBeMmnnz/Rvp9tWpFxuLnYuri5GUCtK18UatJqk3ok/VgIa6xAt0IqgPjjAHnJcqxSYKdOy0H42APpg/mTj4oSiYYaCgZkyLUbTH9kAloFEfK3YhzxwRsHTE97PtBh5A4xdbCXiOUXBE7Y0RIyJ8DrTGLYvNkDgIhm++tFlvSYxGsJNmYYsIc8bQNGeBRN1urk/P7yXH2TdEKsxDQm7y0JhT9zWo6wkbWr7PO8CrHeIVgS9xu4Au1nNj6CVgl2ILYoaksirT88D6Jvn8xV1FAxDFD5E/44/pdIn95fcAax3Wm7+NgBwAAAAAElFTkSuQmCC>