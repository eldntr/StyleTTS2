import os
import json
import time
import soundfile as sf
import torch
import librosa
import numpy as np
from omnivoice import OmniVoice

def main():
    print("Loading OmniVoice model...")
    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice", 
        device_map="cuda:0", 
        dtype=torch.float16, 
        load_asr=True
    )
    
    test_list_path = "../local/jv/phonemized_lists/test_list_phon.txt"
    metadata_path = "../local/jv/metadata.csv"
    temp_dir = "temp"
    os.makedirs(temp_dir, exist_ok=True)
    
    basenames = []
    with open(test_list_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split('|')
            if len(parts) >= 2:
                basenames.append(parts[0].replace(".wav", ""))
    
    raw_texts = {}
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split('|')
            if len(parts) >= 2:
                bname = parts[0].replace(".wav", "")
                if bname in basenames:
                    raw_texts[bname] = parts[1]
                    
    results = {}
    
    print("Synthesizing with OmniVoice...")
    wav_dir = "../local/jv/wavs"
    for bname in basenames:
        text = raw_texts.get(bname, "")
        if not text: continue
        
        gt_wav = os.path.join(wav_dir, f"{bname}.wav")
        if not os.path.exists(gt_wav): continue

        durs, f0s, rtfs = [], [], []
        best_wav = None
        sr = 24000
        
        for i in range(3):
            start_t = time.time()
            audio = model.generate(text=text, ref_text=text, ref_audio=gt_wav)
            end_t = time.time()
            
            if isinstance(audio, torch.Tensor):
                wav = audio.squeeze().cpu().numpy()
            elif isinstance(audio, tuple) or isinstance(audio, list):
                wav = audio[0]
                if isinstance(wav, torch.Tensor): wav = wav.squeeze().cpu().numpy()
            else:
                wav = audio.squeeze()
                
            if i == 0: best_wav = wav
            
            dur = len(wav) / sr
            f0_seq, _, _ = librosa.pyin(wav, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr, hop_length=512)
            f0_mean = np.nanmean(f0_seq) if np.any(~np.isnan(f0_seq)) else 0.0
            rtf = (end_t - start_t) / (dur + 1e-8)
            
            durs.append(dur)
            f0s.append(f0_mean)
            rtfs.append(rtf)

        out_path = os.path.join(temp_dir, f"omnivoice_{bname}.wav")
        sf.write(out_path, best_wav, sr)
        
        cv_dur = np.std(durs) / np.mean(durs) if np.mean(durs) > 0 else 0
        cv_f0 = np.std(f0s) / np.mean(f0s) if np.mean(f0s) > 0 else 0
        avg_rtf = np.mean(rtfs)
        
        results[bname] = {
            "rtf": avg_rtf, "path": out_path, 
            "cv_dur": cv_dur, "cv_f0": cv_f0
        }
        
    with open("temp/omnivoice_results.json", "w") as f:
        json.dump(results, f)
    print("OmniVoice batch completed.")

if __name__ == "__main__":
    main()
