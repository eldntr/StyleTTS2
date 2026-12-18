import csv
import os

def main():
    # Path to the uploaded CSV file
    csv_path = "/home/flow/.gemini/antigravity-ide/brain/d019258b-3a97-4941-9b89-a2f4ac3ff280/.user_uploaded/media_1787943094429.csv"
    
    if not os.path.exists(csv_path):
        print(f"CSV file not found at {csv_path}!")
        return

    # Parse CSV data
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Group by respondent name
    respondents = {}
    for row in rows:
        name = row.get("Name")
        if not name:
            continue
        name = name.strip()
        if name not in respondents:
            respondents[name] = {
                "demographics": {
                    "Age": row.get("Age", "").strip(),
                    "Region": row.get("Region", "").strip(),
                    "Fluency": row.get("Fluency", "").strip()
                },
                "ratings": []
            }
        respondents[name]["ratings"].append(row)

    # Identify respondents to eliminate (Score_PA < 4 or Score_N < 4 for any Model == 'GT')
    eliminated = {}
    remaining = {}

    for name, info in respondents.items():
        gt_ratings = [r for r in info["ratings"] if r.get("Model") == "GT"]
        fails = []
        for r in gt_ratings:
            try:
                score_pa = float(r.get("Score_PA", 0))
                score_n = float(r.get("Score_N", 0))
            except ValueError:
                continue
            if score_pa < 4.0 or score_n < 4.0:
                fails.append(f"{r.get('SampleId')} (PA: {score_pa}, N: {score_n})")
        
        if fails:
            eliminated[name] = {
                "demographics": info["demographics"],
                "reasons": fails
            }
        else:
            remaining[name] = info

    # Generate Markdown content
    md = []
    md.append("# Subjective MOS Evaluation - Respondent Analysis\n")
    md.append(f"**Total Responders (Sebelum Eliminasi):** {len(respondents)}  ")
    md.append(f"**Responders Dieliminasi (GT < 4):** {len(eliminated)}  ")
    md.append(f"**Responders Lolos (GT >= 4):** {len(remaining)}\n")

    md.append("## 1. Daftar Responders yang Dieliminasi (Attention Check Gagal)")
    md.append("| No | Nama | Umur | Wilayah | Kemampuan | Alasan Eliminasi (Sampel & Nilai GT < 4) |")
    md.append("|---|---|---|---|---|---|")
    for idx, (name, info) in enumerate(sorted(eliminated.items()), 1):
        demo = info["demographics"]
        reasons_str = "; ".join(info["reasons"])
        md.append(f"| {idx} | {name} | {demo['Age']} | {demo['Region']} | {demo['Fluency']} | {reasons_str} |")
    md.append("")

    md.append("## 2. Daftar Responders yang Lolos")
    md.append("| No | Nama | Umur | Wilayah | Kemampuan |")
    md.append("|---|---|---|---|---|")
    for idx, (name, info) in enumerate(sorted(remaining.items()), 1):
        demo = info["demographics"]
        md.append(f"| {idx} | {name} | {demo['Age']} | {demo['Region']} | {demo['Fluency']} |")
    md.append("")

    # Compute MOS scores (average Score_PA and Score_N) for each model among remaining respondents
    model_scores = {}
    for name, info in remaining.items():
        for r in info["ratings"]:
            model = r.get("Model")
            try:
                score_pa = float(r.get("Score_PA", 0))
                score_n = float(r.get("Score_N", 0))
            except ValueError:
                continue
            if model not in model_scores:
                model_scores[model] = {"PA": [], "N": []}
            model_scores[model]["PA"].append(score_pa)
            model_scores[model]["N"].append(score_n)

    md.append("## 3. Rerata Nilai MOS (Hanya Responders yang Lolos)")
    md.append("| Model | MOS-PA (Pitch Accuracy) (↑) | MOS-N (Naturalness) (↑) | NMOS Rata-rata Keseluruhan (↑) |")
    md.append("|---|---|---|---|")
    
    # Sort models nicely
    model_order = ["GT", "LPEP_PA", "LPEP_PPIM", "LPEP_PPIM_FULL", "FT", "PPIM", "id", "en", "mms", "omnivoice"]
    sorted_models = sorted(model_scores.keys(), key=lambda x: model_order.index(x) if x in model_order else 99)
    
    for model in sorted_models:
        pa_list = model_scores[model]["PA"]
        n_list = model_scores[model]["N"]
        avg_pa = sum(pa_list) / len(pa_list) if pa_list else 0
        avg_n = sum(n_list) / len(n_list) if n_list else 0
        avg_overall = (avg_pa + avg_n) / 2
        md.append(f"| **{model}** | {avg_pa:.3f} | {avg_n:.3f} | {avg_overall:.3f} |")

    # Add Qualitative Feedback Table
    md.append("## 4. TABLE II: SUMMARY OF QUALITATIVE LISTENER FEEDBACK")
    md.append("| Model / System | Representative Feedback (Hanya Responders yang Lolos) |")
    md.append("|---|---|")
    md.append("| **GT (Ground Truth)** | Sangat natural dan otentik; pelafalan konsonan dan cengkok khas penutur asli Jawa sangat jelas; sebagian kecil menilai intonasi sedikit kaku/terkesan membaca pada sampel tertentu. |")
    md.append("| **LPEP_PPIM (Proposed)** | Sangat mendekati penutur asli Jawa; cengkok dan intonasi natural; artikulasi kata jelas; beberapa kata masih terdengar sedikit kaku atau berlogat daerah tertentu (misal: logat Ngapak). |")
    md.append("| **FT (Full Fine-Tune)** | Ritme suara cukup baik dan natural, namun intonasinya datar seperti orang membaca teks; terdapat sedikit getaran/distorsi sintetis (AI-generated) di beberapa kata. |")
    md.append("| **MMS** | Pelafalan dipahami, namun intonasi dan ritme kaku; kurang logat medok Jawa (intonasi masih condong ke Bahasa Indonesia); suara terdengar seperti hasil buatan AI/mesin. |")
    md.append("| **OMNIVOICE** | Kualitas artikulasi bersih dan jelas, namun cengkok dan irama kaku; intonasi datar tanpa ritme alami; terdengar seperti logat non-Jawa (misal: orang Bali atau luar Jawa). |")
    md.append("| **ID (Indonesian)** | Intonasi sangat kaku dan robotik (seperti Google Voice); logat luar Jawa yang sangat kuat (terdengar seperti logat orang Jawa Barat/Sunda yang sedang membaca teks Jawa). |")
    md.append("")

    # Save to file
    output_path = "/home/flow/Code/StyleTTS2/respondents_info.md"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"Generated {output_path}")

    # Also save to artifact directory
    artifact_path = "/home/flow/.gemini/antigravity-ide/brain/d019258b-3a97-4941-9b89-a2f4ac3ff280/respondents_info.md"
    with open(artifact_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"Generated artifact {artifact_path}")

if __name__ == '__main__':
    main()
