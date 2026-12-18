import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

try:
    import librosa
except ImportError:
    print("Error: 'librosa' tidak ditemukan. Jalankan: pip install librosa")
    exit(1)

try:
    import jiwer
    HAS_JIWER = True
except ImportError:
    print("Warning: 'jiwer' tidak ditemukan. (pip install jiwer)")
    HAS_JIWER = False

try:
    from transformers import pipeline, Wav2Vec2Processor, HubertModel
    import torch
    import torchaudio
    HAS_TRANSFORMERS = True
    device = "cpu"
    
    print("Loading Javanese Whisper Model (for WER/CER)...")
    asr_model = pipeline("automatic-speech-recognition", model="bagasshw/whisper-tiny-javanese-openslr-v5", device=device)
    
    print("Loading Phoneme Recognizer (for PER)...")
    phoneme_model = pipeline("automatic-speech-recognition", model="facebook/wav2vec2-xlsr-53-espeak-cv-ft", device=device)
    
    print("Loading HuBERT model (for Cosine Similarity)...")
    hubert_processor = Wav2Vec2Processor.from_pretrained("facebook/hubert-large-ls960-ft")
    hubert_model = HubertModel.from_pretrained("facebook/hubert-large-ls960-ft").to(device)
    hubert_model.eval()

except ImportError:
    print("Warning: 'transformers' / 'torch' / 'torchaudio' tidak ditemukan. Metrik berbasis ML akan dilewati.")
    HAS_TRANSFORMERS = False

try:
    from speechbrain.inference.speaker import EncoderClassifier
    print("Loading ECAPA-TDNN Speaker Model (for SEC)...")
    device_opts = {"device": "cpu"}
    speaker_model = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir="tmp_speechbrain", run_opts=device_opts)
    HAS_SPEECHBRAIN = True
except ImportError:
    print("Warning: 'speechbrain' tidak ditemukan. SEC akan dilewati.")
    HAS_SPEECHBRAIN = False

try:
    print("Loading UTMOS Model (for MOS prediction)...")
    # Load UTMOS model via torch hub (fairseq-free, extremely lightweight SpeechMOS implementation)
    utmos_model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device)
    utmos_model.eval()
    HAS_UTMOS = True
except Exception as e:
    print(f"Warning: Gagal memuat UTMOS model ({e}). Metrik UTMOS akan dilewati.")
    HAS_UTMOS = False

class MockConfig:
    hidden_size = 768
    max_position_embeddings = 512

class MockBert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = MockConfig()

def count_params(model_name):
    if model_name == "mms":
        return 36.28, 100.0
    if model_name == "omnivoice":
        return 812.92, 100.0
        
    model_dir = os.path.join("models", model_name)
    if not os.path.exists(model_dir):
        return np.nan, np.nan
        
    configs = [c for c in glob.glob(os.path.join(model_dir, "*.yml")) if "asr" not in os.path.basename(c).lower()]
    if not configs:
        return np.nan, np.nan
    config_path = configs[0]
        
    try:
        import yaml
        from models import build_model
        from styletts2_low_resource_modules import configure_peft_stage
        from utils import recursive_munch
        
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
            
        model_params = recursive_munch(config['model_params'])
        
        # Build model using MockBert
        bert = MockBert()
        model = build_model(model_params, None, None, bert)
        
        # Total params (always the same for a model architecture)
        total_params = 0
        for key in model:
            if model[key] is not None:
                total_params += sum(p.numel() for p in model[key].parameters())
                
        # Determine peft stage
        peft_stage = config.get('peft_stage', 0)
        use_lpep = model_params.get('use_lpep', False)
        use_ppim = model_params.get('use_ppim', False)
        
        if peft_stage == 2 and use_lpep and use_ppim:
            # 2-stage PEFT model: parameters from Stage 1 AND Stage 2 are trained sequentially.
            # We calculate the union (sum) of Stage 1 and Stage 2 parameters since they are disjoint.
            configure_peft_stage(model, stage=1)
            stage1_params = 0
            for key in model:
                if model[key] is not None:
                    stage1_params += sum(p.numel() for p in model[key].parameters() if p.requires_grad)
                    
            configure_peft_stage(model, stage=2)
            stage2_params = 0
            for key in model:
                if model[key] is not None:
                    stage2_params += sum(p.numel() for p in model[key].parameters() if p.requires_grad)
                    
            trainable_params = stage1_params + stage2_params
        elif peft_stage in [1, 2]:
            configure_peft_stage(model, stage=peft_stage)
            trainable_params = 0
            for key in model:
                if model[key] is not None:
                    trainable_params += sum(p.numel() for p in model[key].parameters() if p.requires_grad)
        else:
            # Full training: all parameters are trainable
            trainable_params = total_params
                
        percent = (trainable_params / total_params) * 100 if total_params > 0 else np.nan
        return trainable_params / 1e6, percent
    except Exception as e:
        print(f"Error counting parameters for {model_name}: {e}")
        return np.nan, np.nan

def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700.0)

def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)

def get_hz_points(fmin, fmax, M):
    mel_low = hz_to_mel(fmin)
    mel_high = hz_to_mel(fmax)
    mel_points = np.linspace(mel_low, mel_high, M + 2)
    return np.array([mel_to_hz(mel_point) for mel_point in mel_points])

def get_w_n_m(sample_rate, n_fft, M, fmin, fmax):
    hz_points = get_hz_points(fmin, fmax, M)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    w_n_m = np.zeros((M, n_fft // 2 + 1))
    for n in range(1, M + 1):
        left = bins[n - 1]
        center = bins[n]
        right = bins[n + 1]
        w_n_m[n - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        w_n_m[n - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return w_n_m

def compute_mcd(ref_wav, synth_wav):
    try:
        import scipy.io.wavfile as wavfile
        
        n_fft_ms = 32
        win_len_ms = 32
        hop_len_ms = 8
        M = 20
        s = 1
        D = 16
        
        sr1, signalA = wavfile.read(ref_wav)
        sr2, signalB = wavfile.read(synth_wav)
        
        sample_rate = min(sr1, sr2)
        
        if sr1 != sample_rate:
            signalA = librosa.resample(signalA.astype(float), orig_sr=sr1, target_sr=sample_rate)
        if sr2 != sample_rate:
            signalB = librosa.resample(signalB.astype(float), orig_sr=sr2, target_sr=sample_rate)
            
        signalA = signalA.astype(float) / (np.max(np.abs(signalA)) + 1e-8)
        signalB = signalB.astype(float) / (np.max(np.abs(signalB)) + 1e-8)
        
        dur_ref = len(signalA) / sample_rate
        dur_syn = len(signalB) / sample_rate
        
        n_fft = int(n_fft_ms / 1000 * sample_rate)
        win_len = int(win_len_ms / 1000 * sample_rate)
        hop_length = int(hop_len_ms / 1000 * sample_rate)
        
        K_A = len(signalA)
        windowed_A = np.array([signalA[k : k + win_len] for k in np.arange(0, K_A - win_len, hop_length, int)])
        if win_len < n_fft:
            windowed_A = np.pad(windowed_A, ((0, 0), (0, n_fft - win_len)), mode="constant")
            adjusted_win_len = n_fft
        else:
            windowed_A = windowed_A[:, :n_fft]
            adjusted_win_len = n_fft
        
        win = np.hanning(adjusted_win_len)
        X_km_A = np.fft.rfft(windowed_A * win, n=n_fft)
        
        K_B = len(signalB)
        windowed_B = np.array([signalB[k : k + win_len] for k in np.arange(0, K_B - win_len, hop_length, int)])
        if win_len < n_fft:
            windowed_B = np.pad(windowed_B, ((0, 0), (0, n_fft - win_len)), mode="constant")
        else:
            windowed_B = windowed_B[:, :n_fft]
            
        X_km_B = np.fft.rfft(windowed_B * win, n=n_fft)
        
        w_n_m = get_w_n_m(sample_rate, n_fft, M, 0, sample_rate // 2)
        
        X_kn_A = np.log10(np.abs(X_km_A)**2 @ w_n_m.T + 1e-16)
        X_kn_B = np.log10(np.abs(X_km_B)**2 @ w_n_m.T + 1e-16)
        
        n_idx = np.arange(1, M + 1)
        i_idx = n_idx.reshape(-1, 1)
        cos_terms = np.cos(i_idx * (n_idx - 0.5) * np.pi / M)
        
        MC_X_ik = cos_terms @ X_kn_A.T
        MC_Y_ik = cos_terms @ X_kn_B.T
        
        _, wp = librosa.sequence.dtw(MC_X_ik[s:D, :], MC_Y_ik[s:D, :], metric='euclidean')
        
        dist = 0
        for i, j in wp:
            diff = MC_X_ik[s:D, i] - MC_Y_ik[s:D, j]
            dist += np.sqrt(np.sum(diff**2))
            
        mcd_db = dist / len(wp)
        
        dur_penalty = max(dur_ref, dur_syn) / (min(dur_ref, dur_syn) + 1e-8)
        mcd_sl_db = mcd_db * dur_penalty
        
        return mcd_db, mcd_sl_db
    except Exception as e:
        return np.nan, np.nan

def compute_f0_rmse(ref_wav, synth_wav):
    try:
        y_ref, sr = librosa.load(ref_wav, sr=24000)
        y_syn, _ = librosa.load(synth_wav, sr=24000)
        
        y_ref, _ = librosa.effects.trim(y_ref, top_db=30)
        y_syn, _ = librosa.effects.trim(y_syn, top_db=30)
        
        f0_ref, _, _ = librosa.pyin(y_ref, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr)
        f0_syn, _, _ = librosa.pyin(y_syn, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr)
        
        f0_ref = np.nan_to_num(f0_ref)
        f0_syn = np.nan_to_num(f0_syn)
        
        mfcc_ref = librosa.feature.mfcc(y=y_ref, sr=sr, n_mfcc=13, hop_length=512)
        mfcc_syn = librosa.feature.mfcc(y=y_syn, sr=sr, n_mfcc=13, hop_length=512)
        
        mfcc_ref = (mfcc_ref - np.mean(mfcc_ref, axis=1, keepdims=True)) / (np.std(mfcc_ref, axis=1, keepdims=True) + 1e-8)
        mfcc_syn = (mfcc_syn - np.mean(mfcc_syn, axis=1, keepdims=True)) / (np.std(mfcc_syn, axis=1, keepdims=True) + 1e-8)
        
        _, wp = librosa.sequence.dtw(mfcc_ref, mfcc_syn, metric='euclidean')
        
        sq_err = 0
        valid_frames = 0
        for i, j in wp:
            if f0_ref[i] > 0 and f0_syn[j] > 0:
                sq_err += (np.log2(f0_ref[i]) - np.log2(f0_syn[j]))**2
                valid_frames += 1
                
        if valid_frames == 0:
            return np.nan
            
        return np.sqrt(sq_err / valid_frames)
    except Exception as e:
        return np.nan

def compute_gpe_vde(ref_wav, synth_wav):
    try:
        y_ref, sr = librosa.load(ref_wav, sr=24000)
        y_syn, _ = librosa.load(synth_wav, sr=24000)
        
        y_ref, _ = librosa.effects.trim(y_ref, top_db=30)
        y_syn, _ = librosa.effects.trim(y_syn, top_db=30)
        
        f0_ref, voiced_ref, _ = librosa.pyin(y_ref, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr)
        f0_syn, voiced_syn, _ = librosa.pyin(y_syn, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr)
        
        mfcc_ref = librosa.feature.mfcc(y=y_ref, sr=sr, n_mfcc=13, hop_length=512)
        mfcc_syn = librosa.feature.mfcc(y=y_syn, sr=sr, n_mfcc=13, hop_length=512)
        
        mfcc_ref = (mfcc_ref - np.mean(mfcc_ref, axis=1, keepdims=True)) / (np.std(mfcc_ref, axis=1, keepdims=True) + 1e-8)
        mfcc_syn = (mfcc_syn - np.mean(mfcc_syn, axis=1, keepdims=True)) / (np.std(mfcc_syn, axis=1, keepdims=True) + 1e-8)
        
        _, wp = librosa.sequence.dtw(mfcc_ref, mfcc_syn, metric='euclidean')
        
        vde_errors = 0
        gpe_errors = 0
        voiced_frames_total = 0
        total_frames = len(wp)
        
        for i, j in wp:
            v_ref = voiced_ref[i]
            v_syn = voiced_syn[j]
            
            if v_ref != v_syn:
                vde_errors += 1
                
            if v_ref and v_syn:
                voiced_frames_total += 1
                f0_r = f0_ref[i]
                f0_s = f0_syn[j]
                if abs(f0_r - f0_s) / f0_r > 0.2:
                    gpe_errors += 1
                    
        vde = vde_errors / total_frames if total_frames > 0 else 0
        gpe = gpe_errors / voiced_frames_total if voiced_frames_total > 0 else 0
        
        return vde, gpe
    except Exception as e:
        return np.nan, np.nan

def compute_dur_diff(ref_wav, synth_wav):
    try:
        dur_ref = librosa.get_duration(path=ref_wav)
        dur_syn = librosa.get_duration(path=synth_wav)
        return abs(dur_ref - dur_syn)
    except Exception as e:
        return np.nan

def compute_wer_cer(ground_truth_text, synth_wav):
    if not HAS_TRANSFORMERS or not HAS_JIWER:
        return np.nan, np.nan, "", ""
    try:
        y, sr = librosa.load(synth_wav, sr=16000)
        transcription = asr_model({"raw": y, "sampling_rate": 16000})["text"].lower()
        gt = jiwer.RemovePunctuation()(ground_truth_text.lower())
        pred = jiwer.RemovePunctuation()(transcription)
        wer = jiwer.wer(gt, pred)
        cer = jiwer.cer(gt, pred)
        return wer, cer, gt, pred
    except Exception as e:
        return np.nan, np.nan, "", ""

def compute_per(gt_wav, synth_wav):
    if not HAS_TRANSFORMERS or not HAS_JIWER:
        return np.nan, "", ""
    try:
        y_gt, sr_gt = librosa.load(gt_wav, sr=16000)
        y_syn, sr_syn = librosa.load(synth_wav, sr=16000)
        gt_phonemes = phoneme_model({"raw": y_gt, "sampling_rate": 16000})["text"]
        syn_phonemes = phoneme_model({"raw": y_syn, "sampling_rate": 16000})["text"]
        
        gt_phonemes_clean = gt_phonemes.replace(" ", "")
        syn_phonemes_clean = syn_phonemes.replace(" ", "")
        
        if len(gt_phonemes_clean) == 0:
            return np.nan, gt_phonemes_clean, syn_phonemes_clean
            
        gt_phonemes_spaced = " ".join(list(gt_phonemes_clean))
        syn_phonemes_spaced = " ".join(list(syn_phonemes_clean))
        
        per = jiwer.wer(gt_phonemes_spaced, syn_phonemes_spaced)
        return per, gt_phonemes_clean, syn_phonemes_clean
    except Exception as e:
        return np.nan, "", ""

def compute_hubert_similarity(ref_wav, synth_wav):
    if not HAS_TRANSFORMERS:
        return np.nan
    try:
        import torch.nn.functional as F
        
        y_ref, _ = librosa.load(ref_wav, sr=16000)
        y_syn, _ = librosa.load(synth_wav, sr=16000)
        
        inputs_ref = hubert_processor(y_ref, sampling_rate=16000, return_tensors="pt").to(device)
        inputs_syn = hubert_processor(y_syn, sampling_rate=16000, return_tensors="pt").to(device)
        
        with torch.no_grad():
            emb_ref = hubert_model(**inputs_ref).last_hidden_state.mean(dim=1)
            emb_syn = hubert_model(**inputs_syn).last_hidden_state.mean(dim=1)
            
        sim = F.cosine_similarity(emb_ref, emb_syn, dim=1).item()
        return sim
    except Exception as e:
        print(f"HuBERT Error: {e}")
        return np.nan

def compute_sec(ref_wav, synth_wav):
    if not HAS_SPEECHBRAIN:
        return np.nan
    try:
        import torch.nn.functional as F
        import librosa
        import torch
        
        y_ref, _ = librosa.load(ref_wav, sr=16000)
        y_syn, _ = librosa.load(synth_wav, sr=16000)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        signal_ref = torch.from_numpy(y_ref).to(device)
        signal_syn = torch.from_numpy(y_syn).to(device)
        
        emb_ref = speaker_model.encode_batch(signal_ref)
        emb_syn = speaker_model.encode_batch(signal_syn)
        
        sim = F.cosine_similarity(emb_ref.squeeze(), emb_syn.squeeze(), dim=0).item()
        return sim
    except Exception as e:
        print(f"SEC Error: {e}")
        return np.nan

def compute_utmos(synth_wav):
    if not HAS_TRANSFORMERS or not HAS_UTMOS:
        return np.nan
    try:
        import torch
        import librosa
        y, sr = librosa.load(synth_wav, sr=16000, mono=True)
        wav_tensor = torch.from_numpy(y).unsqueeze(0).to(device)
        with torch.no_grad():
            score = utmos_model(wav_tensor, 16000)
        return score.item()
    except Exception as e:
        print(f"UTMOS Error: {e}")
        return np.nan

def main():
    base_dir = "inference"
    gt_dir = os.path.join(base_dir, "ground_truth")
    
    # Load inference metadata if available (for RTF, CVdur, CVf0)
    inference_meta_path = "local/mos_test/inference_metadata.json"
    inference_meta = {}
    if os.path.exists(inference_meta_path):
        import json
        with open(inference_meta_path, "r") as f:
            inference_meta = json.load(f)
    
    val_basenames = set()
    val_list_path = "local/jv/phonemized_lists/val_list_phon.txt"
    if os.path.exists(val_list_path):
        with open(val_list_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split('|')
                if len(parts) >= 1:
                    basename = parts[0].replace(".wav", "")
                    val_basenames.add(basename)
                    
    metadata_path = "local/jv/metadata.csv"
    raw_texts = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split('|')
                if len(parts) >= 2:
                    basename = parts[0].replace(".wav", "")
                    if basename in val_basenames:
                        raw_texts[basename] = parts[1]

    # Tambahkan 5 kalimat uji baru untuk evaluasi objektif
    additional_texts = {
        "jvm_00027_01760922907": "eno netral ceguken gara gara durung ngombe banyu putih",
        "jvm_01519_00491410097": "tivine ora murup murup wis selawe menit tak panjer",
        "jvm_04588_01437662624": "mbiyen akeh prajurit sing dipateni ning tuban",
        "jvm_05970_00069378936": "uni emirat arab saiki isih padu karo tanggane",
        "jvm_07765_01373214577": "iki krupuke selak mlempem wis sangalas menit ora dinyuk"
    }
    for k, v in additional_texts.items():
        raw_texts[k] = v
        val_basenames.add(k)
    
    models = ["LPEP", "LPEP_PPIM", "LPEP_PPIM_FULL", "PPIM", "ft", "en", "id", "omnivoice", "mms"]
    
    if not os.path.exists(gt_dir):
        print(f"Folder Ground Truth tidak ditemukan: {gt_dir}")
        return

    results = []
    
    print("\nMemulai evaluasi metrik objektif ekstensif (MCD, F0 RMSE, WER, CER, PER, HuBERT Sim)...")
    
    gt_files = glob.glob(os.path.join(gt_dir, "*.wav"))
    
    for gt_wav in tqdm(gt_files, desc="Evaluasi File Audio"):
        basename = os.path.splitext(os.path.basename(gt_wav))[0]
        gt_text = raw_texts.get(basename, "")
        
        for model in models:
            synth_wav = os.path.join(base_dir, model, f"{basename}.wav")
            if not os.path.exists(synth_wav):
                continue
                
            mcd_db, mcd_sl_db = compute_mcd(gt_wav, synth_wav)
            f0_rmse = compute_f0_rmse(gt_wav, synth_wav)
            vde, gpe = compute_gpe_vde(gt_wav, synth_wav)
            dur_mad = compute_dur_diff(gt_wav, synth_wav)
            wer, cer, gt_str, pred_str = compute_wer_cer(gt_text, synth_wav) if gt_text else (np.nan, np.nan, "", "")
            per, gt_phon, pred_phon = compute_per(gt_wav, synth_wav)
            hubert_sim = compute_hubert_similarity(gt_wav, synth_wav)
            sec = compute_sec(gt_wav, synth_wav)
            utmos = compute_utmos(synth_wav)
            
            # Fetch meta metrics
            meta = inference_meta.get(model, {}).get(basename, {})
            rtf = meta.get("RTF", np.nan)
            
            cv_dur = meta.get("CVdur", np.nan)
            cv_f0 = meta.get("CVf0", np.nan)
            
            results.append({
                "File": basename,
                "Model": model,
                "GT_Text": gt_str,
                "Pred_Text": pred_str,
                "GT_Phonemes": gt_phon,
                "Pred_Phonemes": pred_phon,
                "MCD (dB)": round(mcd_db, 3) if not np.isnan(mcd_db) else np.nan,
                "MCD-SL (dB)": round(mcd_sl_db, 3) if not np.isnan(mcd_sl_db) else np.nan,
                "F0 RMSE": round(f0_rmse, 3) if not np.isnan(f0_rmse) else np.nan,
                "DURMAD": round(dur_mad, 3),
                "WER": round(wer, 3),
                "CER": round(cer, 3),
                "PER": round(per, 3),
                "RTF": round(rtf, 3) if not np.isnan(rtf) else np.nan,
                "CVdur": round(cv_dur, 3) if not np.isnan(cv_dur) else np.nan,
                "CVF0": round(cv_f0, 3) if not np.isnan(cv_f0) else np.nan,
                "VDE": round(vde, 3),
                "GPE": round(gpe, 3),
                "HuBERT_Sim": round(hubert_sim, 3) if not np.isnan(hubert_sim) else np.nan,
                "SEC": round(sec, 3) if not np.isnan(sec) else np.nan,
                "UTMOS": round(utmos, 3) if not np.isnan(utmos) else np.nan
            })

    if len(results) == 0:
        print("Tidak ada audio yang dievaluasi.")
        return
        
    df = pd.DataFrame(results)
    
    print("\n================ HASIL EVALUASI RATA-RATA ================")
    summary_df = df.groupby("Model").mean(numeric_only=True).round(3)
    
    print("Menghitung jumlah parameter aktual dari checkpoint...")
    param_counts_M = {}
    param_pcts = {}
    for m in models:
        param_counts_M[m], param_pcts[m] = count_params(m)
    
    summary_df["Params (M)"] = summary_df.index.map(lambda x: round(param_counts_M.get(x, np.nan), 2))
    summary_df["Trainable (%)"] = summary_df.index.map(lambda x: round(param_pcts.get(x, np.nan), 2))
    
    # Ensure requested columns appear first for visibility
    requested_cols = ["Params (M)", "Trainable (%)", "MCD (dB)", "MCD-SL (dB)", "F0 RMSE", "DURMAD", "WER", "RTF", "CVdur", "CVF0"]
    available_cols = [c for c in requested_cols if c in summary_df.columns]
    other_cols = [c for c in summary_df.columns if c not in requested_cols]
    summary_df = summary_df[available_cols + other_cols]
    
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(summary_df)
    print("===========================================================\n")
    
    out_csv = "evaluation_metrics_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"Hasil perhitungan detail per-file berhasil disimpan ke '{out_csv}'")
    print("Tips: \n- CER & PER yang lebih rendah = Cacat pelafalan (artifak di ujung kata) lebih sedikit.")
    print("- HuBERT_Sim yang lebih tinggi = Karakteristik suara dan logat lebih identik dengan aslinya.")

if __name__ == "__main__":
    main()
