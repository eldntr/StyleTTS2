# Evaluation Summary Table (All Models)

| Model | Dataset | Params (M) | MCD (dB) (↓) | MCD-SL (dB) (↓) | F0 RMSE (↓) | DURMAD (↓) | WER (↓) | RTF (↓) | CVdur (↓) | MOS-PA (↑) | MOS-N (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth (GT)** | Original | - | - | - | - | - | - | - | - | 4.657 | 4.619 |
| **LPEP_PPIM (Full Dataset)** | Full (24h) | 142.00 | 7.655 | 8.103 | 0.157 | 0.194 | 0.393 | 0.210 | 0.018 | - | - |
| **LPEP_PPIM (Proposed)** | Subset (32m) | 142.00 | 8.669 | 9.245 | 0.294 | 0.213 | 0.253 | 0.205 | 0.021 | 4.171 | 4.019 |
| **ft (Full Fine-Tune)** | Subset (32m) | 171.05 | 8.563 | 9.662 | 0.276 | 0.452 | 0.161 | 0.197 | 0.018 | 3.895 | 3.733 |
| **PPIM (Ablation)** | Subset (32m) | 45.26 | 9.242 | 10.072 | 0.312 | 0.297 | 0.453 | 0.201 | 0.025 | - | - |
| **LPEP (Ablation)** | Subset (32m) | 96.74 | 9.468 | 10.349 | 0.295 | 0.298 | 0.300 | 0.230 | 0.027 | - | - |
| **mms (Multilingual)** | Subset (32m) | 36.28 | 12.751 | 14.114 | 0.403 | 0.341 | 0.291 | 0.150 | 0.042 | 3.571 | 3.443 |
| **omnivoice (Large SOTA)** | Subset (32m) | 812.92 | 8.902 | 10.200 | 0.201 | 0.484 | 0.383 | 9.037 | 0.016 | 3.462 | 3.281 |
| **id (Indonesian)** | Subset (32m) | 171.05 | 10.414 | 11.958 | 0.417 | 0.443 | 0.399 | 0.211 | 0.029 | 2.886 | 2.719 |
| **en (English)** | Subset (32m) | 172.06 | 10.358 | 12.188 | 0.444 | 0.602 | 4.525 | 0.404 | 0.072 | - | - |

*Note: MOS-PA and MOS-N scores are based on the filtered subjective evaluation of 21 valid native Javanese respondents (excluding failed attention checks). Hyphens (-) indicate metrics that are not applicable or were not evaluated for that configuration.*
