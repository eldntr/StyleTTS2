import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import time
import torch
import librosa
import numpy as np
import soundfile as sf
from transformers import VitsModel, VitsTokenizer

def main():
    device = 'cpu'
    print(f"Using device: {device}")

    # 5 test sentences definition
    test_sentences = {
        "jvm_00027_01760922907": "eno netral ceguken gara gara durung ngombe banyu putih",
        "jvm_01519_00491410097": "tivine ora murup murup wis selawe menit tak panjer",
        "jvm_04588_01437662624": "mbiyen akeh prajurit sing dipateni ning tuban",
        "jvm_05970_00069378936": "uni emirat arab saiki isih padu karo tanggane",
        "jvm_07765_01373214577": "iki krupuke selak mlempem wis sangalas menit ora dinyuk"
    }

    # Create directories
    os.makedirs("local/mos_test/omnivoice", exist_ok=True)
    os.makedirs("inference/omnivoice", exist_ok=True)
    os.makedirs("local/mos_test/mms", exist_ok=True)
    os.makedirs("inference/mms", exist_ok=True)

    # ==========================================
    # 1. RUN OMNIVOICE GENERATION
    # ==========================================
    try:
        from omnivoice import OmniVoice
        print("\n==================================================")
        print("Loading OmniVoice Model...")
        print("==================================================")
        
        # Load OmniVoice on GPU (if available) or CPU
        dtype = torch.float16 if device == 'cuda' else torch.float32
        omni_model = OmniVoice.from_pretrained(
            "k2-fsa/OmniVoice", 
            device_map="cuda:0" if device == 'cuda' else "cpu", 
            dtype=dtype, 
            load_asr=True
        )
        
        # Load all metadata for looking up reference transcripts
        import glob
        metadata_dict = {}
        if os.path.exists("local/jv/metadata.csv"):
            with open("local/jv/metadata.csv", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split('|')
                    if len(parts) >= 2:
                        metadata_dict[parts[0].replace(".wav", "")] = parts[1]

        print("\n[+] Synthesizing with OmniVoice...")
        for filename, text in test_sentences.items():
            spk_id = filename.split('_')[1] # e.g. "00027"
            
            # Find a DIFFERENT audio of the same speaker as reference
            spk_wavs = sorted(glob.glob(os.path.join("local/jv/wavs", f"*{spk_id}*.wav")))
            ref_wav = None
            ref_text = None
            for p in spk_wavs:
                bname = os.path.splitext(os.path.basename(p))[0]
                if bname != filename and bname in metadata_dict:
                    ref_wav = p
                    ref_text = metadata_dict[bname]
                    break
                    
            if not ref_wav:
                raise ValueError(f"No suitable different reference audio/transcript found for speaker {spk_id} (file: {filename}) in metadata!")

            print(f"  Processing {filename} (Reference: {os.path.basename(ref_wav)})...")
            # Generate audio using cross-utterance reference voice cloning
            audio = omni_model.generate(text=text, ref_text=ref_text, ref_audio=ref_wav)
            
            if isinstance(audio, torch.Tensor):
                wav = audio.squeeze().cpu().numpy()
            elif isinstance(audio, tuple) or isinstance(audio, list):
                wav = audio[0]
                if isinstance(wav, torch.Tensor): wav = wav.squeeze().cpu().numpy()
            else:
                wav = audio.squeeze()

            # Save OmniVoice outputs (sample rate is 24000Hz)
            out_paths = [
                os.path.join("local/mos_test/omnivoice", f"{filename}.wav"),
                os.path.join("inference/omnivoice", f"{filename}.wav")
            ]
            for path in out_paths:
                sf.write(path, wav, 24000)
            print(f"    -> Saved {filename}.wav")
            
        print("[+] Finished OmniVoice generation!")
        
        # Free up GPU memory
        del omni_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    except Exception as e:
        print(f"[-] OmniVoice generation failed: {e}")

    # ==========================================
    # 2. RUN MMS TTS GENERATION
    # ==========================================
    try:
        print("\n==================================================")
        print("Loading Meta MMS Javanese TTS Model...")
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
            
        print("[+] Finished MMS TTS generation!")
        
        # Free up memory
        del mms_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    except Exception as e:
        print(f"[-] MMS TTS generation failed: {e}")

    print("\n[+] All comparison audio generations completed!")

if __name__ == '__main__':
    main()
