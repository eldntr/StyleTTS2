import os
import torch
import librosa
import numpy as np
import soundfile as sf
from transformers import VitsModel, VitsTokenizer

def main():
    # Force CPU for MMS TTS to prevent CUDA OOM
    device = 'cpu'
    print(f"Using device: {device} for MMS TTS")

    # 5 test sentences definition
    test_sentences = {
        "jvm_00027_01760922907": "eno netral ceguken gara gara durung ngombe banyu putih",
        "jvm_01519_00491410097": "tivine ora murup murup wis selawe menit tak panjer",
        "jvm_04588_01437662624": "mbiyen akeh prajurit sing dipateni ning tuban",
        "jvm_05970_00069378936": "uni emirat arab saiki isih padu karo tanggane",
        "jvm_07765_01373214577": "iki krupuke selak mlempem wis sangalas menit ora dinyuk"
    }

    # Create directories
    os.makedirs("local/mos_test/mms", exist_ok=True)
    os.makedirs("inference/mms", exist_ok=True)

    print("\n==================================================")
    print("Loading Meta MMS Javanese TTS Model (on CPU)...")
    print("==================================================")
    
    tokenizer = VitsTokenizer.from_pretrained("facebook/mms-tts-jav")
    mms_model = VitsModel.from_pretrained("facebook/mms-tts-jav").to(device)
    
    print("\n[+] Synthesizing with MMS TTS...")
    for filename, text in test_sentences.items():
        print(f"  Processing {filename}...")
        
        inputs = tokenizer(text=text, return_tensors="pt").to(device)
        with torch.no_grad():
            output = mms_model(**inputs).waveform
            
        wav = output.squeeze().cpu().numpy()
        
        # MMS VITS outputs at 16000Hz. We resample to 24000Hz to match other models.
        wav_24k = librosa.resample(wav, orig_sr=16000, target_sr=24000)
        
        # Save MMS outputs
        out_paths = [
            os.path.join("local/mos_test/mms", f"{filename}.wav"),
            os.path.join("inference/mms", f"{filename}.wav")
        ]
        for path in out_paths:
            sf.write(path, wav_24k, 24000)
        print(f"    -> Saved {filename}.wav")
        
    print("[+] Finished MMS TTS generation on CPU successfully!")

if __name__ == '__main__':
    main()
