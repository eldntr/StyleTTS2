import re

def main():
    filepath = "/home/flow/Code/StyleTTS2/Paper_Revised_English.md"
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # 1. Replace Table 1
    table1_old_pattern = r"#### Table 1: Complete Objective Metrics Comparison.*?(?=\n\n|\n\*Note:)"
    table1_new = """#### Table 1: Complete Objective Metrics Comparison
| Model | Params (M) | Trainable (%) | MCD (dB) (↓) | MCD-SL (dB) (↓) | F0 RMSE (↓) | DURMAD (↓) | WER (↓) | CER (↓) | PER (↓) | RTF (↓) | CVdur (↓) | CVF0 (↓) | VDE (↓) | GPE (↓) | HuBERT\\_Sim (↑) | SEC (↑) | UTMOS (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **en** (English Pretrained) | 172.06 | 100.00 | 10.358 | 12.188 | 0.444 | 0.602 | 4.525 | 3.833 | 0.897 | 0.404 | 0.072 | 0.065 | 0.299 | 0.363 | 0.959 | 0.106 | 2.713 |
| **id** (Indonesian Pretrained) | 171.05 | 100.00 | 10.414 | 11.958 | 0.417 | 0.443 | 0.399 | 0.124 | 0.424 | 0.211 | 0.029 | 0.023 | 0.265 | 0.365 | 0.985 | 0.310 | **3.084** |
| **mms** (Multilingual) | **36.28** | 100.00 | 12.751 | 14.114 | 0.403 | 0.341 | 0.291 | 0.093 | **0.274** | **0.150** | 0.042 | **0.013** | 0.169 | 0.415 | 0.984 | 0.282 | 2.981 |
| **omnivoice** (Large) | 812.92 | 100.00 | 8.902 | 10.200 | 0.201 | 0.484 | 0.383 | 0.105 | 0.330 | 9.037 | **0.016** | 0.019 | 0.141 | 0.133 | 0.979 | **0.601** | 2.875 |
| **ft** (Full Fine-Tune) | 171.05 | 100.00 | 8.563 | 9.662 | 0.276 | 0.452 | **0.161** | **0.048** | 0.256 | 0.197 | 0.018 | 0.019 | 0.153 | 0.427 | 0.985 | 0.471 | 2.858 |
| **PPIM** (Ablation) | 45.26 | **25.90** | 9.242 | 10.072 | 0.312 | 0.297 | 0.453 | 0.134 | 0.380 | 0.201 | 0.025 | 0.024 | 0.151 | 0.499 | 0.987 | 0.379 | 2.521 |
| **LPEP** (Ablation) | 96.74 | 56.29 | 9.468 | 10.349 | 0.295 | 0.298 | 0.300 | 0.106 | 0.304 | 0.230 | 0.027 | 0.040 | 0.213 | 0.338 | 0.985 | 0.397 | 2.780 |
| **LPEP\\_PPIM** (Proposed) | 142.00 | 80.87 | 8.669 | 9.245 | 0.294 | 0.213 | 0.253 | 0.058 | 0.301 | 0.205 | 0.021 | 0.032 | **0.135** | 0.488 | **0.991** | 0.451 | 2.566 |
| **LPEP\\_PPIM\\_FULL** | 142.00 | 80.87 | **7.655** | **8.103** | **0.157** | **0.194** | 0.393 | 0.121 | 0.285 | 0.210 | 0.018 | 0.033 | 0.150 | **0.097** | 0.989 | 0.586 | 2.714 |"""
    content, count = re.subn(table1_old_pattern, table1_new, content, flags=re.DOTALL)
    print(f"Table 1 replaced: {count}")

    # 2. Replace Table 2a
    table2a_old_pattern = r"#### Table 2a: Inference and Parameter Efficiency.*?(?=\n\n|\n####)"
    table2a_new = """#### Table 2a: Inference and Parameter Efficiency
| Model | Params (M) | Trainable (%) | RTF (↓) |
| :--- | :---: | :---: | :---: |
| **LPEP+PPIM (Proposed)** | 142.00 | **80.87** | 0.205 |
| **ft** (Full Fine-Tune) | 171.05 | 100.00 | 0.197 |
| **id** (Indonesian Pretrained) | 171.05 | 100.00 | 0.211 |
| **en** (English Pretrained) | 172.06 | 100.00 | 0.404 |
| **mms** (Multilingual) | **36.28** | 100.00 | **0.150** |
| **omnivoice** (Large) | 812.92 | 100.00 | 9.037 |"""
    content, count = re.subn(table2a_old_pattern, table2a_new, content, flags=re.DOTALL)
    print(f"Table 2a replaced: {count}")

    # 3. Replace Table 2b
    table2b_old_pattern = r"#### Table 2b: Acoustic, Spectral, and Prosodic Quality.*?(?=\n\n|\n####)"
    table2b_new = """#### Table 2b: Acoustic, Spectral, and Prosodic Quality
| Model | MCD (dB) (↓) | MCD-SL (dB) (↓) | F0 RMSE (↓) | DURMAD (↓) |
| :--- | :---: | :---: | :---: | :---: |
| **LPEP+PPIM (Proposed)** | 8.669 | **9.245** | 0.294 | **0.213** |
| **ft** (Full Fine-Tune) | **8.563** | 9.662 | 0.276 | 0.452 |
| **id** (Indonesian Pretrained) | 10.414 | 11.958 | 0.417 | 0.443 |
| **en** (English Pretrained) | 10.358 | 12.188 | 0.444 | 0.602 |
| **mms** (Multilingual) | 12.751 | 14.114 | 0.403 | 0.341 |
| **omnivoice** (Large) | 8.902 | 10.200 | **0.201** | 0.484 |"""
    content, count = re.subn(table2b_old_pattern, table2b_new, content, flags=re.DOTALL)
    print(f"Table 2b replaced: {count}")

    # 4. Replace Table 2c
    table2c_old_pattern = r"#### Table 2c: Speaker Similarity and Predicted MOS Quality.*?(?=\n\n|\n###)"
    table2c_new = """#### Table 2c: Speaker Similarity and Predicted MOS Quality
| Model | HuBERT\\_Sim (↑) | UTMOS (↑) |
| :--- | :---: | :---: |
| **LPEP+PPIM (Proposed)** | **0.991** | 2.566 |
| **ft** (Full Fine-Tune) | 0.985 | 2.858 |
| **id** (Indonesian Pretrained) | 0.985 | **3.084** |
| **en** (English Pretrained) | 0.959 | 2.713 |
| **mms** (Multilingual) | 0.984 | 2.981 |
| **omnivoice** (Large) | 0.979 | 2.875 |"""
    content, count = re.subn(table2c_old_pattern, table2c_new, content, flags=re.DOTALL)
    print(f"Table 2c replaced: {count}")

    # 5. Replace Table 3a
    table3a_old_pattern = r"#### Table 3a: Parameter Efficiency in Ablation Models.*?(?=\n\n|\n####)"
    table3a_new = """#### Table 3a: Parameter Efficiency in Ablation Models
| Model | Params (M) | Trainable (%) | RTF (↓) |
| :--- | :---: | :---: | :---: |
| **LPEP+PPIM (Proposed)** | 142.00 | **80.87** | 0.205 |
| **LPEP** | 96.74 | 56.29 | 0.230 |
| **PPIM** | **45.26** | **25.90** | **0.201** |
| **id** (Indonesian Pretrained) | 171.05 | 100.00 | 0.211 |
| **en** (English Pretrained) | 172.06 | 100.00 | 0.404 |"""
    content, count = re.subn(table3a_old_pattern, table3a_new, content, flags=re.DOTALL)
    print(f"Table 3a replaced: {count}")

    # 6. Replace Table 3b
    table3b_old_pattern = r"#### Table 3b: Impact on Pitch Tracking and Intonation.*?(?=\n\n|\n####)"
    table3b_new = """#### Table 3b: Impact on Pitch Tracking and Intonation
| Model | F0 RMSE (↓) | VDE (↓) | GPE (↓) |
| :--- | :---: | :---: | :---: |
| **LPEP+PPIM (Proposed)** | **0.294** | **0.135** | 0.488 |
| **LPEP** | 0.295 | 0.213 | **0.338** |
| **PPIM** | 0.312 | 0.151 | 0.499 |
| **id** (Indonesian Pretrained) | 0.417 | 0.265 | 0.365 |
| **en** (English Pretrained) | 0.444 | 0.299 | 0.363 |"""
    content, count = re.subn(table3b_old_pattern, table3b_new, content, flags=re.DOTALL)
    print(f"Table 3b replaced: {count}")

    # 7. Replace Table 3c
    table3c_old_pattern = r"#### Table 3c: Impact on Phoneme Duration Alignment.*?(?=\n\n|\n####)"
    table3c_new = """#### Table 3c: Impact on Phoneme Duration Alignment
| Model | DURMAD (↓) | CVdur (↓) |
| :--- | :---: | :---: |
| **LPEP+PPIM (Proposed)** | **0.213** | **0.021** |
| **LPEP** | 0.298 | 0.027 |
| **PPIM** | 0.297 | 0.025 |
| **id** (Indonesian Pretrained) | 0.443 | 0.029 |
| **en** (English Pretrained) | 0.602 | 0.072 |"""
    content, count = re.subn(table3c_old_pattern, table3c_new, content, flags=re.DOTALL)
    print(f"Table 3c replaced: {count}")

    # 8. Replace Table 3d
    table3d_old_pattern = r"#### Table 3d: Overall Phoneme and Transcription Quality.*?(?=\n\n|\n####)"
    table3d_new = """#### Table 3d: Overall Phoneme and Transcription Quality
| Model | MCD (dB) (↓) | MCD-SL (dB) (↓) | WER (↓) | CER (↓) | PER (↓) | SEC (↑) | UTMOS (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LPEP+PPIM (Proposed)** | 8.669 | 9.245 | **0.253** | **0.058** | **0.301** | 0.451 | 2.566 |
| **LPEP** | 9.468 | 10.349 | 0.300 | 0.106 | 0.304 | 0.397 | 2.780 |
| **PPIM** | 9.242 | 10.072 | 0.453 | 0.134 | 0.380 | 0.379 | 2.521 |
| **id** (Indonesian Pretrained) | 10.414 | 11.958 | 0.399 | 0.124 | 0.424 | 0.310 | **3.084** |
| **en** (English Pretrained) | 10.358 | 12.188 | 4.525 | 3.833 | 0.897 | 0.106 | 2.713 |"""
    content, count = re.subn(table3d_old_pattern, table3d_new, content, flags=re.DOTALL)
    print(f"Table 3d replaced: {count}")

    # 9. Replace Table 3e
    table3e_old_pattern = r"#### Table 3e: Impact of Data Scaling.*?(?=\n\n|\n#)"
    table3e_new = """#### Table 3e: Impact of Data Scaling (Subset vs. Full Javanese Dataset)
| Model | MCD (dB) (↓) | MCD-SL (dB) (↓) | F0 RMSE (↓) | DURMAD (↓) | WER (↓) | SEC (↑) | UTMOS (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LPEP+PPIM (Proposed)** | 8.669 | 9.245 | 0.294 | 0.213 | **0.253** | 0.451 | 2.566 |
| **LPEP+PPIM (Full Dataset)** | **7.655** | **8.103** | **0.157** | **0.194** | 0.393 | **0.586** | **2.714** |"""
    content, count = re.subn(table3e_old_pattern, table3e_new, content, flags=re.DOTALL)
    print(f"Table 3e replaced: {count}")

    # 10. Replace Table 4 (Subjective MOS)
    table4_old_pattern = r"#### Table 4: Subjective MOS Evaluation Results.*?(?=\n\n|\n---)"
    table4_new = """#### Table 4: Subjective MOS Evaluation Results
| Model | Naturalness (MOS-N) | Pronunciation Accuracy (MOS-PA) | Overall Mean (NMOS) |
| :--- | :---: | :---: | :---: |
| **Ground Truth (GT)** | 4.619 | 4.657 | **4.638** |
| **LPEP+PPIM (Proposed)** | **4.019** | **4.171** | **4.095** |
| **Full Fine-Tuning (ft)** | 3.733 | 3.895 | **3.814** |
| **MMS (Multilingual)** | 3.443 | 3.571 | **3.507** |
| **Omnivoice (Large SOTA)** | 3.281 | 3.462 | **3.371** |
| **Indonesian Pretrained (id)** | 2.719 | 2.886 | **2.802** |"""
    content, count = re.subn(table4_old_pattern, table4_new, content, flags=re.DOTALL)
    print(f"Table 4 replaced: {count}")

    # 11. Text replacements
    # 5.1 id
    content = content.replace(
        "pitch contours (F0 RMSE = 0.408) and duration patterns (DURMAD = 0.423), resulting in a low subjective MOS score (3.06)",
        "pitch contours (F0 RMSE = 0.417) and duration patterns (DURMAD = 0.443), resulting in a low subjective MOS score (2.802)"
    )
    # 5.2 Omnivoice
    content = content.replace(
        "MCD = 8.896 dB) and speaker similarity (SEC = 0.634), its parameter scale (812.92M) leads to an RTF of 7.816. This makes it completely unusable for real-time applications, requiring almost 8 seconds of computation to generate 1 second of audio. Furthermore, it suffered a disappointing subjective MOS (3.55)",
        "MCD = 8.902 dB) and speaker similarity (SEC = 0.601), its parameter scale (812.92M) leads to an RTF of 9.037. This makes it completely unusable for real-time applications, requiring over 9 seconds of computation to generate 1 second of audio. Furthermore, it suffered a disappointing subjective MOS (3.371)"
    )
    # 5.2 MMS
    content = content.replace(
        "Extremely fast (RTF = 0.135) and lightweight (36.28M parameters), but achieves poor speaker similarity (SEC = 0.287) and pitch accuracy (F0 RMSE = 0.395).",
        "Extremely fast (RTF = 0.150) and lightweight (36.28M parameters), but achieves poor speaker similarity (SEC = 0.282) and pitch accuracy (F0 RMSE = 0.403)."
    )
    # 5.2 Proposed
    content = content.replace(
        "subjective MOS of 4.16, outperforming the full fine-tuning baseline (3.97), while maintaining an RTF of 0.190. By training only 80.87% of its parameters (142M trainable parameters), it matches the speed of the full baseline (RTF = 0.179)",
        "subjective MOS of 4.095, outperforming the full fine-tuning baseline (3.814), while maintaining an RTF of 0.205. By training only 80.87% of its parameters (142M trainable parameters), it matches the speed of the full baseline (RTF = 0.197)"
    )
    # 5.3 Discussion LPEP+PPIM
    content = content.replace(
        "dominates all synthetic models in both Naturalness (4.22) and Pronunciation Accuracy (4.09). It bridges the gap to the Ground Truth (4.61) by a margin of only ~0.43 points.",
        "dominates all synthetic models in both Naturalness (4.019) and Pronunciation Accuracy (4.171). It bridges the gap to the Ground Truth (4.638) by a margin of only ~0.600 points (and a mere ~0.543 points overall)."
    )
    # 5.4 LPEP+PPIM Integration
    content = content.replace(
        "WER to 0.222, CER to 0.045, and DURMAD to 0.269s, while achieving a high HuBERT speaker similarity of 0.991.",
        "WER to 0.253, CER to 0.058, and DURMAD to 0.213s, while achieving a high HuBERT speaker similarity of 0.991."
    )
    # 5.4 ft vs proposed
    content = content.replace(
        "updates all 171.05M parameters, which degrades its duration structure (DURMAD = 0.442s vs 0.269s for LPEP+PPIM)",
        "updates all 171.05M parameters, which degrades its duration structure (DURMAD = 0.452s vs 0.213s for LPEP+PPIM)"
    )
    # 5.5 Scaling
    content = content.replace(
        "The $F_0$ RMSE drops from 0.310 to 0.192, and the GPE falls from 0.512 to 0.148. The MCD decreases to 7.755 dB, and the speaker similarity (SEC) rises from 0.413 to 0.579, closely matching the speaker replication capability of the massive Omnivoice model.",
        "The $F_0$ RMSE drops from 0.294 to 0.157, and the GPE falls from 0.488 to 0.097. The MCD decreases to 7.655 dB, and the speaker similarity (SEC) rises from 0.451 to 0.586, closely matching the speaker replication capability of the massive Omnivoice model."
    )
    # 5.5 WER Paradox
    content = content.replace(
        "Word Error Rate (WER) increases from 0.222 to 0.320 when scaled to the full dataset. ... UTMOS score increasing from 2.583 to 2.788",
        "Word Error Rate (WER) increases from 0.253 to 0.393 when scaled to the full dataset. ... UTMOS score increasing from 2.566 to 2.714"
    )
    # Double check if the multi-line replacement works, let's also do a simple replace:
    content = content.replace(
        'Word Error Rate (WER) increases from 0.222 to 0.320 when scaled to the full dataset. This counterintuitive trend is caused by increased stylistic expressiveness. In the 32-minute subset, the model synthesizes speech in a flat, predictable, read-style manner, which is easily transcribed by standard ASR models. In contrast, the model trained on the full dataset captures rich prosodic variations, emotional fluctuations, and natural speaking styles. While this makes the speech sound significantly more natural and human-like to listeners (indicated by the UTMOS score increasing from 2.583 to 2.788), these dynamic variations present a greater challenge for standard ASR transcription systems.',
        'Word Error Rate (WER) increases from 0.253 to 0.393 when scaled to the full dataset. This counterintuitive trend is caused by increased stylistic expressiveness. In the 32-minute subset, the model synthesizes speech in a flat, predictable, read-style manner, which is easily transcribed by standard ASR models. In contrast, the model trained on the full dataset captures rich prosodic variations, emotional fluctuations, and natural speaking styles. While this makes the speech sound significantly more natural and human-like to listeners (indicated by the UTMOS score increasing from 2.566 to 2.714), these dynamic variations present a greater challenge for standard ASR transcription systems.'
    )
    
    # 6. Conclusion
    content = content.replace(
        "achieved a naturalness score of 4.22, only 0.43 points behind the Ground Truth.",
        "achieved a naturalness score of 4.019, only 0.600 points behind the Ground Truth (and an overall score of 4.095, just 0.543 points behind the Ground Truth)."
    )

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    print("Successfully updated Paper_Revised_English.md")

if __name__ == '__main__':
    main()
