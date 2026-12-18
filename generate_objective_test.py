import os
import time
import json
import shutil
import yaml
import torch
import librosa
import numpy as np
import torchaudio
import soundfile as sf
import nltk
import glob
from nltk.tokenize import word_tokenize

from transformers import VitsModel, AutoTokenizer
from omnivoice import OmniVoice

from models import build_model, load_ASR_models, load_F0_models
from utils import recursive_munch
from Utils.PLBERT.util import load_plbert
from text_utils import TextCleaner
from Modules.diffusion.sampler import DiffusionSampler, ADPM2Sampler, KarrasSchedule

# Ensure nltk packages are present
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')

def find_first_by_ext(directory, ext):
    files = sorted(glob.glob(os.path.join(directory, ext)))
    return files[0] if files else None

def find_model_config(model_path):
    """Find main config file, preferring config.yml/config.yaml over other yml files."""
    for name in ("config.yml", "config.yaml"):
        p = os.path.join(model_path, name)
        if os.path.exists(p):
            return p
    # Fallback: first sorted yml that is not asr_config or similar
    for f in sorted(glob.glob(os.path.join(model_path, "*.yml"))):
        if os.path.basename(f) not in ("asr_config.yml",):
            return f
    return find_first_by_ext(model_path, "*.yml") or find_first_by_ext(model_path, "*.yaml")

def find_model_checkpoint(model_path):
    """Find main checkpoint file, preferring epoch_2nd or similar over ASR checkpoints."""
    for pattern in ["*2nd*.pth", "*1st*.pth"]:
        files = sorted(glob.glob(os.path.join(model_path, pattern)))
        if files: return files[-1]
    
    files = sorted(glob.glob(os.path.join(model_path, "*.pth")))
    valid_files = [f for f in files if not os.path.basename(f).startswith("epoch_000")]
    return valid_files[-1] if valid_files else (files[-1] if files else None)

def main():
    device = 'cpu'
    print(f"Using device: {device} (forced for fair RTF comparison)")

    # 5 test sentences definition
    test_sentences = {
        "jvm_00027_01760922907": {
            "speaker": "00027",
            "text": "eno netral ceguken gara gara durung ngombe banyu putih"
        },
        "jvm_01519_00491410097": {
            "speaker": "01519",
            "text": "tivine ora murup murup wis selawe menit tak panjer"
        },
        "jvm_04588_01437662624": {
            "speaker": "04588",
            "text": "mbiyen akeh prajurit sing dipateni ning tuban"
        },
        "jvm_05970_00069378936": {
            "speaker": "05970",
            "text": "uni emirat arab saiki isih padu karo tanggane"
        },
        "jvm_07765_01373214577": {
            "speaker": "07765",
            "text": "iki krupuke selak mlempem wis sangalas menit ora dinyuk"
        }
    }

    # Step 1: Copy ground truth files to inference/ground_truth
    gt_dir = "inference/ground_truth"
    os.makedirs(gt_dir, exist_ok=True)
    print("\n[+] Copying ground truth files to inference/ground_truth...")
    for filename in test_sentences.keys():
        src_path = os.path.join("local/jv/wavs", f"{filename}.wav")
        dst_path = os.path.join(gt_dir, f"{filename}.wav")
        if os.path.exists(src_path):
            shutil.copy(src_path, dst_path)
            print(f"  Copied {filename}.wav")
        else:
            print(f"  Warning: Ground truth file {src_path} not found!")

    # Models list
    models_dir = "models"
    model_folders = sorted([d for d in os.listdir(models_dir) if os.path.isdir(os.path.join(models_dir, d))])
    # Append non-StyleTTS2 models
    model_folders.extend(["mms", "omnivoice"])
    
    # Clean up previous mos_test runs
    mos_test_dir = "local/mos_test"
    if os.path.exists(mos_test_dir):
        print(f"\n[+] Cleaning up previous mos_test files in {mos_test_dir}...")
        shutil.rmtree(mos_test_dir)
    os.makedirs(mos_test_dir, exist_ok=True)

    to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
    mean, std = -4, 4

    def preprocess(wave):
        wave_tensor = torch.from_numpy(wave).float()
        mel_tensor = to_mel(wave_tensor)
        mel_tensor = (torch.log(1e-5 + mel_tensor.unsqueeze(0)) - mean) / std
        return mel_tensor

    def length_to_mask(lengths):
        mask = torch.arange(lengths.max()).unsqueeze(0).expand(lengths.shape[0], -1).type_as(lengths)
        mask = torch.gt(mask+1, lengths.unsqueeze(1))
        return mask

    global_metrics = {}
    
    for model_name in model_folders:
        if model_name == "StyleTTS2":
            print(f"\n[-] Skipping {model_name}: Incompatible base model (English).")
            continue

        print(f"\n==================================================")
        print(f"Processing model: {model_name}")
        print(f"==================================================")
        
        is_styletts = model_name not in ["mms", "omnivoice"]
        model = None
        
        if is_styletts:
            # Determine language/phonemizer per model
            if model_name == "en":
                phonemizer_lang = "en-us"
            elif model_name == "id":
                phonemizer_lang = "id"
            else:
                phonemizer_lang = "id"  # default for Javanese models (uses id espeak backend)
    
            model_path = os.path.join(models_dir, model_name)
            config_file = find_model_config(model_path)
            checkpoint_file = find_model_checkpoint(model_path)
    
            if not config_file or not checkpoint_file:
                print(f"[-] Skipping {model_name}: missing config or checkpoint.")
                continue
    
            print(f"Config: {config_file}")
            print(f"Checkpoint: {checkpoint_file}")
            
            print("Loading StyleTTS2 models...")
            config = yaml.safe_load(open(config_file))
    
            ASR_config = config.get('ASR_config', False)
            ASR_path = config.get('ASR_path', False)
            text_aligner = load_ASR_models(ASR_path, ASR_config)
    
            F0_path = config.get('F0_path', False)
            pitch_extractor = load_F0_models(F0_path)
    
            BERT_path = config.get('PLBERT_dir', False)
            plbert = load_plbert(BERT_path)
    
            model_params = recursive_munch(config['model_params'])
            model = build_model(model_params, text_aligner, pitch_extractor, plbert)
            _ = [model[key].eval() for key in model]
            _ = [model[key].to(device) for key in model]
    
            # Load Checkpoint
            print(f"Loading checkpoint {checkpoint_file}...")
            params_whole = torch.load(checkpoint_file, map_location='cpu', weights_only=False)
            params = params_whole['net']
            
            for key in model:
                if key in params:
                    try:
                        model[key].load_state_dict(params[key])
                    except:
                        from collections import OrderedDict
                        state_dict = params[key]
                        new_state_dict = OrderedDict()
                        for k, v in state_dict.items():
                            name = k[7:] # remove `module.`
                            new_state_dict[name] = v
                        model[key].load_state_dict(new_state_dict, strict=False)
            _ = [model[key].eval() for key in model]
    
            sampler = DiffusionSampler(
                model.diffusion.diffusion,
                sampler=ADPM2Sampler(),
                sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0),
                clamp=False
            )
            
            textcleaner = TextCleaner()
        
        elif model_name == "mms":
            print("Loading MMS-TTS Javanese...")
            mms_model = VitsModel.from_pretrained("facebook/mms-tts-jav").to(device)
            mms_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-jav")
            mms_model.eval()
            
        elif model_name == "omnivoice":
            print("Loading OmniVoice model...")
            ov_model = OmniVoice.from_pretrained(
                "k2-fsa/OmniVoice", 
                device_map="cpu", 
                dtype=torch.float32, 
                load_asr=True
            )
            ov_model.eval()
            
            metadata_dict = {}
            if os.path.exists("local/jv/metadata.csv"):
                with open("local/jv/metadata.csv", "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split('|')
                        if len(parts) >= 2:
                            metadata_dict[parts[0].replace(".wav", "")] = parts[1]
            
        # Define targets to save to
        model_name_lower = model_name.lower()
        save_dirs = [
            os.path.join("local/mos_test", f"styletts2_{model_name_lower}" if is_styletts else model_name_lower),
            os.path.join("inference", model_name)
        ]
        
        for d in save_dirs:
            os.makedirs(d, exist_ok=True)
            
        if is_styletts:
            def compute_style(path):
                wave, sr = librosa.load(path, sr=24000)
                audio, index = librosa.effects.trim(wave, top_db=30)
                if sr != 24000:
                    audio = librosa.resample(audio, sr, 24000)
                mel_tensor = preprocess(audio).to(device)

                with torch.no_grad():
                    ref_s = model.style_encoder(mel_tensor.unsqueeze(1))
                    ref_p = model.predictor_encoder(mel_tensor.unsqueeze(1))

                return torch.cat([ref_s, ref_p], dim=1)

            # Step 2: Compute average style vectors for each of the 5 speakers
            print("Computing style vectors for speakers...")
            avg_styles = {}

            use_jvm_fallback = model_name in ("en", "id")

            if use_jvm_fallback:
                # Use first available jvm audio as a fixed cross-lingual style reference
                fallback_wav = None
                for filename in test_sentences.keys():
                    p = os.path.join("local/jv/wavs", f"{filename}.wav")
                    if os.path.exists(p):
                        fallback_wav = p
                        break
                if fallback_wav:
                    print(f"  Using fixed jvm reference: {os.path.basename(fallback_wav)}")
                    try:
                        fallback_style = compute_style(fallback_wav)
                        for _, info in test_sentences.items():
                            avg_styles[info["speaker"]] = fallback_style
                    except Exception as e:
                        print(f"  ERROR: Could not compute style from fallback audio: {e}")
                else:
                    print(f"  WARNING: No jvm fallback audio found for {model_name}!")
            else:
                for filename, info in test_sentences.items():
                    spk_id = info["speaker"]
                    if spk_id in avg_styles:
                        continue
    
                    spk_wavs = glob.glob(os.path.join("local/jv/wavs", f"*{spk_id}*.wav"))
                    if not spk_wavs:
                        print(f"  Warning: No audio files found for speaker {spk_id}!")
                        continue
    
                    style_vectors = []
                    for path in spk_wavs:
                        try:
                            style_vectors.append(compute_style(path))
                        except Exception as e:
                            pass
    
                    if style_vectors:
                        style_stack = torch.stack(style_vectors, dim=0)
                        avg_styles[spk_id] = torch.mean(style_stack, dim=0)
                        print(f"  Speaker {spk_id}: averaged {len(style_vectors)} files")
                    else:
                        print(f"  Warning: Could not compute any style vector for speaker {spk_id}!")

        # Step 3: Synthesize sentences
        print("Synthesizing audio samples...")
        for filename, info in test_sentences.items():
            spk_id = info["speaker"]
            text_raw = info["text"]
            
            durs, f0s, rtfs = [], [], []
            best_wav = None
            
            if is_styletts:
                if spk_id not in avg_styles:
                    print(f"  Skipping {filename}: no style vector computed for speaker {spk_id}")
                    continue
    
                ref_s = avg_styles[spk_id]
                text = text_raw.strip()
    
                # Phonemize using language-appropriate backend
                try:
                    import phonemizer
                    global_phonemizer = phonemizer.backend.EspeakBackend(language=phonemizer_lang, preserve_punctuation=True, with_stress=True)
                    text = global_phonemizer.phonemize([text])[0]
                except Exception as e:
                    print(f"  WARNING: Phonemization failed! Using raw text instead. Error: {e}")
    
                ps = word_tokenize(text)
                ps = ' '.join(ps)
                tokens = textcleaner(ps)
                tokens.insert(0, 0)
                tokens = torch.LongTensor(tokens).to(device).unsqueeze(0)
    
                for i in range(3):
                    start_t = time.time()
                    with torch.no_grad():
                        input_lengths = torch.LongTensor([tokens.shape[-1]]).to(device)
                        text_mask = length_to_mask(input_lengths).to(device)
        
                        if getattr(model_params, 'use_lpep', False):
                            lang_id_val = config.get('lang_id', 1)
                            t_en = model.text_encoder(tokens, input_lengths, text_mask, lang_id=lang_id_val)
                        else:
                            t_en = model.text_encoder(tokens, input_lengths, text_mask)
                        
                        bert_dur = model.bert(tokens, attention_mask=(~text_mask).int())
                        d_en = model.bert_encoder(bert_dur).transpose(-1, -2) 
        
                        s_pred = sampler(noise = torch.randn((1, 256)).unsqueeze(1).to(device), 
                                          embedding=bert_dur,
                                          embedding_scale=1,
                                          features=ref_s,
                                          num_steps=5).squeeze(1)
        
                        s = s_pred[:, 128:]
                        ref = s_pred[:, :128]
        
                        ref = 0.3 * ref + 0.7 * ref_s[:, :128]
                        s = 0.7 * s + 0.3 * ref_s[:, 128:]
        
                        if getattr(model_params, 'use_ppim', False) and hasattr(model, 'ppim'):
                            t_en = model.ppim(t_en, s, text_mask)
        
                        d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        
                        x, _ = model.predictor.lstm(d)
                        duration = model.predictor.duration_proj(x)
                        duration = torch.sigmoid(duration).sum(axis=-1)
                        pred_dur = torch.round(duration.squeeze()).clamp(min=1)
        
                        pred_aln_trg = torch.zeros(input_lengths, int(pred_dur.sum().data))
                        c_frame = 0
                        for k_idx in range(pred_aln_trg.size(0)):
                            pred_aln_trg[k_idx, c_frame:c_frame + int(pred_dur[k_idx].data)] = 1
                            c_frame += int(pred_dur[k_idx].data)
        
                        en = (d.transpose(-1, -2) @ pred_aln_trg.unsqueeze(0).to(device))
                        if model_params.decoder.type == "hifigan":
                            asr_new = torch.zeros_like(en)
                            asr_new[:, :, 0] = en[:, :, 0]
                            asr_new[:, :, 1:] = en[:, :, 0:-1]
                            en = asr_new
        
                        F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
        
                        asr = (t_en @ pred_aln_trg.unsqueeze(0).to(device))
                        if model_params.decoder.type == "hifigan":
                            asr_new = torch.zeros_like(asr)
                            asr_new[:, :, 0] = asr[:, :, 0]
                            asr_new[:, :, 1:] = asr[:, :, 0:-1]
                            asr = asr_new
        
                        out = model.decoder(asr, F0_pred, N_pred, ref.squeeze().unsqueeze(0))
        
                    end_t = time.time()
                    wav_tmp = out.squeeze().cpu().numpy()[..., :-50]
                    rtf = (end_t - start_t) / (len(wav_tmp) / 24000)
                    pred_dur_sum = pred_dur.sum().item()
                    f0_mean = F0_pred.mean().item()
                    
                    durs.append(pred_dur_sum)
                    f0s.append(f0_mean)
                    rtfs.append(rtf)
                    if i == 0:
                        best_wav = wav_tmp
            elif model_name == "mms":
                for i in range(3):
                    start_t = time.time()
                    inputs = mms_tokenizer(text_raw, return_tensors="pt").to(device)
                    with torch.no_grad():
                        output = mms_model(**inputs).waveform
                    end_t = time.time()
                    wav_tmp = output.squeeze().cpu().numpy()
                    rtf = (end_t - start_t) / (len(wav_tmp) / mms_model.config.sampling_rate)
                    
                    # Convert to 24000 if needed so output format is same
                    if mms_model.config.sampling_rate != 24000:
                        wav_tmp = librosa.resample(wav_tmp, orig_sr=mms_model.config.sampling_rate, target_sr=24000)
                        
                    rtfs.append(rtf)
                    durs.append(len(wav_tmp) / 24000)
                    try:
                        f0_vals, _, _ = librosa.pyin(wav_tmp, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=24000)
                        f0_voiced = f0_vals[~np.isnan(f0_vals)]
                        f0_mean = float(np.mean(f0_voiced)) if len(f0_voiced) > 0 else 0.0
                    except Exception as e:
                        print(f"  Warning: F0 extraction failed for MMS: {e}")
                        f0_mean = 0.0
                    f0s.append(f0_mean)
                    if i == 0:
                        best_wav = wav_tmp
            elif model_name == "omnivoice":
                spk_wavs = sorted(glob.glob(os.path.join("local/jv/wavs", f"*{spk_id}*.wav")))
                ref_audio = None
                ref_text = None
                for p in spk_wavs:
                    bname = os.path.splitext(os.path.basename(p))[0]
                    if bname != filename and bname in metadata_dict:
                        ref_audio = p
                        ref_text = metadata_dict[bname]
                        break
                
                if not ref_audio:
                    raise ValueError(f"No suitable different reference audio/transcript found for speaker {spk_id} (file: {filename}) in metadata!")
                
                for i in range(3):
                    start_t = time.time()
                    audio = ov_model.generate(text=text_raw, ref_text=ref_text, ref_audio=ref_audio)
                    end_t = time.time()
                    
                    if isinstance(audio, torch.Tensor):
                        wav_tmp = audio.squeeze().cpu().numpy()
                    elif isinstance(audio, tuple) or isinstance(audio, list):
                        wav_tmp = audio[0]
                        if isinstance(wav_tmp, torch.Tensor): wav_tmp = wav_tmp.squeeze().cpu().numpy()
                    else:
                        wav_tmp = audio.squeeze()
                        
                    rtf = (end_t - start_t) / (len(wav_tmp) / 24000)
                    
                    rtfs.append(rtf)
                    durs.append(len(wav_tmp) / 24000)
                    try:
                        f0_vals, _, _ = librosa.pyin(wav_tmp, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=24000)
                        f0_voiced = f0_vals[~np.isnan(f0_vals)]
                        f0_mean = float(np.mean(f0_voiced)) if len(f0_voiced) > 0 else 0.0
                    except Exception as e:
                        print(f"  Warning: F0 extraction failed for OmniVoice: {e}")
                        f0_mean = 0.0
                    f0s.append(f0_mean)
                    if i == 0:
                        best_wav = wav_tmp
            
            # Calculate CV metrics
            cv_dur = np.std(durs) / np.mean(durs) if np.mean(durs) > 0 else 0
            cv_f0 = np.std(f0s) / np.mean(f0s) if np.mean(f0s) > 0 else 0
            avg_rtf = np.mean(rtfs)
            
            if model_name not in global_metrics:
                global_metrics[model_name] = {}
            global_metrics[model_name][filename] = {
                "RTF": float(avg_rtf),
                "CVdur": float(cv_dur),
                "CVf0": float(cv_f0)
            }
            
            # Save to all target folders using best_wav (first iteration)
            for d in save_dirs:
                output_path = os.path.join(d, f"{filename}.wav")
                sf.write(output_path, best_wav, 24000)
                
            print(f"  -> Saved {filename}.wav (RTF: {avg_rtf:.3f}, CVdur: {cv_dur:.3f}, CVf0: {cv_f0:.3f})")

        print(f"[+] Finished processing for {model_name}!")
        
        # Clean up memory
        if is_styletts:
            del model, text_aligner, pitch_extractor, plbert
        elif model_name == "mms":
            del mms_model, mms_tokenizer
        elif model_name == "omnivoice":
            del ov_model
            
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open("local/mos_test/inference_metadata.json", "w") as f:
        json.dump(global_metrics, f, indent=4)
        
    print("\n[+] Batch synthesis completed successfully for all models!")

if __name__ == '__main__':
    main()
