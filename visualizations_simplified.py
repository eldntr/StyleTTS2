import os
import glob
import yaml
import torch
import torchaudio
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, silhouette_samples
import soundfile as sf
import warnings
warnings.filterwarnings('ignore')

from models import build_model, load_ASR_models, load_F0_models
from Utils.PLBERT.util import load_plbert
from text_utils import TextCleaner
from utils import recursive_munch
from Modules.diffusion.sampler import DiffusionSampler, ADPM2Sampler, KarrasSchedule

# Set style for high-quality figures using matplotlib built-in style
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    try:
        plt.style.use('ggplot')
    except:
        pass

plt.rcParams.update({
    'font.size': 18,
    'axes.labelsize': 20,
    'axes.titlesize': 22,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'figure.titlesize': 24,
    'legend.fontsize': 18
})

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Target paths
WAV_DIR = "./local/jv/wavs"
TEST_LIST_PATH = "./local/jv/phonemized_lists/test_list_phon.txt"
METADATA_PATH = "./local/jv/metadata.csv"
OUTPUT_DIR = "./visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Define models configuration
MODELS_INFO = {
    "id": {"name": "id", "path": "models/id"},
    "ft": {"name": "ft", "path": "models/ft"},
    "LPEP_PPIM": {"name": "LPEP_PPIM", "path": "models/LPEP_PPIM"}
}

# Phoneme categories for LPEP coloring
PHONEME_CATEGORIES = {
    # Vowels
    'a': 'Vowel', 'i': 'Vowel', 'u': 'Vowel', 'e': 'Vowel', 'o': 'Vowel',
    'ə': 'Vowel', 'ɛ': 'Vowel', 'ɔ': 'Vowel',
    # Plosives
    'p': 'Plosive', 'b': 'Plosive', 't': 'Plosive', 'd': 'Plosive', 'k': 'Plosive', 'g': 'Plosive',
    # Nasals
    'm': 'Nasal', 'n': 'Nasal', 'ɲ': 'Nasal', 'ŋ': 'Nasal',
    # Fricatives
    's': 'Fricative', 'h': 'Fricative', 'ʃ': 'Fricative', 'ʒ': 'Fricative',
    # Liquids / Glides
    'l': 'Liquid/Glide', 'r': 'Liquid/Glide', 'j': 'Liquid/Glide', 'w': 'Liquid/Glide',
}

# Vowels and retroflex constituents for shift visualization
TARGET_SHIFTS = ['d', 't', 'h', 'ɛ', 'ɔ', 'ə']

def load_single_model(model_name):
    """Loads a single StyleTTS2 model and clears previous GPU cache to prevent OOM."""
    torch.cuda.empty_cache()
    info = MODELS_INFO[model_name]
    
    # Get config (excluding asr_config)
    configs = [c for c in glob.glob(os.path.join(info["path"], "*.yml")) if "asr" not in os.path.basename(c).lower()]
    config_path = configs[0] if configs else None
    
    pths = glob.glob(os.path.join(info["path"], "*2nd*.pth"))
    
    if not config_path or not pths:
        # Fallback for models that might not have 2nd in their checkpoint name
        pths = [p for p in glob.glob(os.path.join(info["path"], "*.pth")) if "asr" not in p.lower() and "epoch_0" not in p.lower()]
        if not pths:
            pths = glob.glob(os.path.join(info["path"], "*.pth"))
    
    if not config_path or not pths:
        raise FileNotFoundError(f"Missing config.yml or pth file in {info['path']}")
        
    checkpoint_path = sorted(pths)[-1]
    
    print(f"--> Loading model [{model_name}] from {checkpoint_path}...")
    config = yaml.safe_load(open(config_path))
    
    # Load support models
    text_aligner = load_ASR_models(config.get('ASR_path', False), config.get('ASR_config', False))
    pitch_extractor = load_F0_models(config.get('F0_path', False))
    plbert = load_plbert(config.get('PLBERT_dir', False))
    model_params = recursive_munch(config['model_params'])
    model = build_model(model_params, text_aligner, pitch_extractor, plbert)
    
    for key in model:
        model[key].eval()
        model[key].to(device)
        
    params_whole = torch.load(checkpoint_path, map_location='cpu')
    params = params_whole['net']
    for key in model:
        if key in params:
            try: 
                model[key].load_state_dict(params[key])
            except Exception:
                from collections import OrderedDict
                new_state_dict = OrderedDict()
                for k, v in params[key].items(): 
                    new_state_dict[k[7:]] = v
                model[key].load_state_dict(new_state_dict, strict=False)
                
    sampler = DiffusionSampler(
        model.diffusion.diffusion,
        sampler=ADPM2Sampler(),
        sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0),
        clamp=False
    )
    return model, model_params, sampler

def length_to_mask(lengths):
    mask = torch.arange(lengths.max()).unsqueeze(0).expand(lengths.shape[0], -1).type_as(lengths)
    mask = torch.gt(mask+1, lengths.unsqueeze(1))
    return mask

def compute_style(model, path, to_mel):
    mean, std = -4, 4
    wave, sr = librosa.load(path, sr=24000)
    audio, _ = librosa.effects.trim(wave, top_db=30)
    if sr != 24000: 
        audio = librosa.resample(audio, orig_sr=sr, target_sr=24000)
    wave_tensor = torch.from_numpy(audio).float()
    mel_tensor = to_mel(wave_tensor)
    mel_tensor = (torch.log(1e-5 + mel_tensor.unsqueeze(0)) - mean) / std
    mel_tensor = mel_tensor.to(device)
    with torch.no_grad():
        ref_s = model.style_encoder(mel_tensor.unsqueeze(1))
        ref_p = model.predictor_encoder(mel_tensor.unsqueeze(1))
    return torch.cat([ref_s, ref_p], dim=1)

def synthesize_styletts2(model, model_params, sampler, text, ref_audio, to_mel, textcleaner):
    ref_s = compute_style(model, ref_audio, to_mel)
    
    tokens = textcleaner(text)
    tokens.insert(0, 0)
    tokens = torch.LongTensor(tokens).to(device).unsqueeze(0)
    
    with torch.no_grad():
        input_lengths = torch.LongTensor([tokens.shape[-1]]).to(device)
        text_mask = length_to_mask(input_lengths).to(device)
        
        if getattr(model_params, 'use_lpep', False):
            t_en = model.text_encoder(tokens, input_lengths, text_mask, lang_id=1)
        else:
            t_en = model.text_encoder(tokens, input_lengths, text_mask)
            
        bert_dur = model.bert(tokens, attention_mask=(~text_mask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2) 
        
        s_pred = sampler(noise=torch.randn((1, 256)).unsqueeze(1).to(device), 
                         embedding=bert_dur, embedding_scale=1, features=ref_s, num_steps=5).squeeze(1)
        
        s = s_pred[:, 128:]
        ref = s_pred[:, :128]
        ref = 0.3 * ref + (1 - 0.3) * ref_s[:, :128]
        s = 0.7 * s + (1 - 0.7) * ref_s[:, 128:]
        
        if getattr(model_params, 'use_ppim', False) and hasattr(model, 'ppim'):
            t_en = model.ppim(t_en, s, text_mask)
            
        d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = model.predictor.lstm(d)
        duration = model.predictor.duration_proj(x)
        duration = torch.sigmoid(duration).sum(axis=-1)
        pred_dur = torch.round(duration.squeeze()).clamp(min=1)
        
        pred_aln_trg = torch.zeros(input_lengths, int(pred_dur.sum().data))
        c_frame = 0
        for i in range(pred_aln_trg.size(0)):
            pred_aln_trg[i, c_frame:c_frame + int(pred_dur[i].data)] = 1
            c_frame += int(pred_dur[i].data)
            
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
        
    wav = out.squeeze().cpu().numpy()[..., :-50]
    return wav

# =====================================================================
# VISUALIZATION 1: Phoneme Embedding Shift Space (Top 10 Phonemes)
# =====================================================================
def run_visualization_combined():
    print("\n--- Visualization 1: Phoneme Embedding Shift Analysis ---")
    
    # 1. Load ID model for Indonesian source embeddings
    model, _, _ = load_single_model("id")
    id_emb = model.text_encoder.embedding.weight.data.cpu().numpy()
    del model
    torch.cuda.empty_cache()
    
    # 2. Load FT model for Javanese fine-tuning baseline embeddings
    model, _, _ = load_single_model("ft")
    ft_emb = model.text_encoder.embedding.weight.data.cpu().numpy()
    del model
    torch.cuda.empty_cache()
    
    # 3. Load LPEP_PPIM model for adapted Javanese embeddings
    model, model_params, _ = load_single_model("LPEP_PPIM")
    
    # Get cleaner dict
    cleaner = TextCleaner()
    vocab_dict = cleaner.word_index_dictionary
    
    # Select tokens that exist in PHONEME_CATEGORIES and are present in vocab_dict
    selected_chars = [c for c in PHONEME_CATEGORIES.keys() if c in vocab_dict]
    selected_indices = [vocab_dict[c] for c in selected_chars]
    
    # Prepare batch of tokens to forward through LPEP
    tokens_tensor = torch.LongTensor(selected_indices).to(device).unsqueeze(0) # [1, N]
    
    with torch.no_grad():
        emb_lpep_id = model.text_encoder.embedding(tokens_tensor, lang_id=0).squeeze(0).cpu().numpy() # [N, 512]
        emb_jv = model.text_encoder.embedding(tokens_tensor, lang_id=1).squeeze(0).cpu().numpy() # [N, 512]
        
    del model
    torch.cuda.empty_cache()
    
    # Calculate LPEP displacement magnitude metrics (between LPEP Javanese and LPEP Indonesian)
    displacements = np.linalg.norm(emb_jv - emb_lpep_id, axis=-1)
    displacement_df = pd.DataFrame({
        "Phoneme": selected_chars,
        "Category": [PHONEME_CATEGORIES[c] for c in selected_chars],
        "L2_Displacement": displacements
    }).sort_values(by="L2_Displacement", ascending=False)
    
    # Save displacement metrics to CSV
    metrics_path = os.path.join(OUTPUT_DIR, "lpep_displacement_metrics.csv")
    displacement_df.to_csv(metrics_path, index=False)
    print(f"--> Saved LPEP displacement metrics to {metrics_path}")
    
    # Prepare combined data for t-SNE: id_emb, ft_emb, and LPEP_PPIM (Javanese) emb_jv
    id_filtered = id_emb[selected_indices] # [N, 512]
    ft_filtered = ft_emb[selected_indices] # [N, 512]
    
    all_embeddings = np.concatenate([id_filtered, ft_filtered, emb_jv], axis=0) # [3N, 512]
    
    # PCA to 50 dimensions
    pca = PCA(n_components=min(50, len(all_embeddings)))
    embeddings_50d = pca.fit_transform(all_embeddings)
    
    # t-SNE to 2D
    tsne = TSNE(n_components=2, perplexity=10, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings_50d)
    
    N = len(selected_chars)
    coords_id = embeddings_2d[:N]
    coords_ft = embeddings_2d[N:2*N]
    coords_jv = embeddings_2d[2*N:]
    
    # Select top 15 phonemes
    top_15_df = displacement_df.head(15).copy()
    top_15_chars = top_15_df['Phoneme'].tolist()
    
    # Set up category colors
    category_colors = {
        "Vowel": "#3498db",        # Blue
        "Nasal": "#2ecc71",        # Green
        "Fricative": "#e74c3c",    # Red
        "Plosive": "#f1c40f",      # Yellow
        "Liquid/Glide": "#9b59b6"  # Purple
    }
    default_color = "#95a5a6"
    
    # Setup Figure (1 col)
    fig, ax = plt.subplots(figsize=(16, 13))
    ax.grid(True, linestyle='--', alpha=0.5)
    
    # Model colors (consistent with other plots)
    id_color = '#1f77b4'  # Blue
    ft_color = '#ff7f0e'  # Orange
    jv_color = '#9467bd'  # Purple
    
    # Plot points colored by category
    for i, char in enumerate(selected_chars):
        if char in top_15_chars:
            category = PHONEME_CATEGORIES.get(char, "Unknown")
            color = category_colors.get(category, default_color)
            
            # Plot the three model positions
            ax.scatter(coords_id[i, 0], coords_id[i, 1], marker='o', s=150, alpha=0.6, color=id_color, edgecolors='black', linewidths=0.5)
            ax.scatter(coords_ft[i, 0], coords_ft[i, 1], marker='^', s=170, alpha=0.7, color=ft_color, edgecolors='black', linewidths=0.5)
            ax.scatter(coords_jv[i, 0], coords_jv[i, 1], marker='*', s=350, alpha=0.9, color=jv_color, edgecolors='black', linewidths=0.8)
            
            # Draw shift arrows
            ax.annotate('', xy=(coords_jv[i, 0], coords_jv[i, 1]), xytext=(coords_id[i, 0], coords_id[i, 1]),
                         arrowprops=dict(arrowstyle="->", color="red", lw=2.2, alpha=0.8, ls="--"))
            ax.annotate('', xy=(coords_jv[i, 0], coords_jv[i, 1]), xytext=(coords_ft[i, 0], coords_ft[i, 1]),
                         arrowprops=dict(arrowstyle="->", color="blue", lw=1.5, alpha=0.4, ls=":"))
            
            # Annotate phoneme label (box colored by category)
            disp_val = displacements[i]
            ax.annotate(f"/{char}/\n({disp_val:.2f})", 
                         xy=(coords_jv[i, 0], coords_jv[i, 1]), 
                         xytext=(14, 14), textcoords='offset points', 
                         fontsize=18, weight='bold', 
                         bbox=dict(facecolor=color, alpha=0.5, boxstyle='round,pad=0.2', edgecolor='black', linewidth=0.5))
                         
    ax.tick_params(axis='both', which='major', labelsize=16)
    
    # Legend: Phonetic Categories & Model Markers
    import matplotlib.lines as mlines
    from matplotlib.patches import Patch
    
    legend_elements = [
        Patch(facecolor=color, alpha=0.5, label=cat, edgecolor='black', linewidth=0.5) for cat, color in category_colors.items() if cat in top_15_df["Category"].values
    ]
    legend_elements.extend([
        mlines.Line2D([0], [0], marker='o', color='w', label='Indonesian Base (id)', markerfacecolor=id_color, markersize=11, markeredgecolor='black'),
        mlines.Line2D([0], [0], marker='^', color='w', label='Full Fine-Tuning (ft)', markerfacecolor=ft_color, markersize=12, markeredgecolor='black'),
        mlines.Line2D([0], [0], marker='*', color='w', label='Proposed (LPEP+PPIM)', markerfacecolor=jv_color, markersize=16, markeredgecolor='black')
    ])
    ax.legend(handles=legend_elements, loc='best', fontsize=16, frameon=True, facecolor='white', framealpha=0.9)
    
    plt.tight_layout()
    
    out_path = os.path.join(OUTPUT_DIR, "lpep_phoneme_tsne.png")
    out_path_svg = os.path.join(OUTPUT_DIR, "lpep_phoneme_tsne.svg")
    out_path_docs_svg = os.path.join("docs", "lpep_phoneme_tsne.svg")
    os.makedirs("docs", exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.savefig(out_path_svg, format='svg')
    plt.savefig(out_path_docs_svg, format='svg')
    plt.close()
    print(f"--> Saved Combined Phoneme Shift Space to {out_path}")


# =====================================================================
# VISUALIZATION 2: Global Ablation Space Clustering
# =====================================================================
def run_visualization_4():
    print("\n--- Visualization 2: Global Ablation Space ---")
    
    sentences = []
    with open(TEST_LIST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split('|')
            if len(parts) >= 2:
                sentences.append((parts[0].replace(".wav", ""), parts[1]))
                
    selected = sentences[:40]
    cleaner = TextCleaner()
    to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
    
    all_model_embeddings = {m: [] for m in MODELS_INFO.keys()}
    
    for m_name in MODELS_INFO.keys():
        try:
            model, model_params, _ = load_single_model(m_name)
        except Exception as e:
            print(f"Skipping model {m_name}: {e}")
            continue
            
        ppim_mod = None
        if hasattr(model, 'ppim') and getattr(model_params, 'use_ppim', False):
            ppim_mod = model.ppim
            
        for bname, text in selected:
            ref_wav = os.path.join(WAV_DIR, f"{bname}.wav")
            if not os.path.exists(ref_wav):
                continue
                
            ref_s = compute_style(model, ref_wav, to_mel)
            s = ref_s[:, 128:]
            
            tokens = cleaner(text)
            tokens.insert(0, 0)
            tokens_tensor = torch.LongTensor(tokens).to(device).unsqueeze(0)
            
            with torch.no_grad():
                input_lengths = torch.LongTensor([tokens_tensor.shape[-1]]).to(device)
                text_mask = length_to_mask(input_lengths).to(device)
                
                if getattr(model_params, 'use_lpep', False):
                    t_en = model.text_encoder(tokens_tensor, input_lengths, text_mask, lang_id=1)
                else:
                    t_en = model.text_encoder(tokens_tensor, input_lengths, text_mask)
                    
                if ppim_mod is not None:
                    t_en = ppim_mod(t_en, s, text_mask)
                    
                mean_t_en = t_en.mean(dim=-1).squeeze(0).cpu().numpy()
                
            all_model_embeddings[m_name].append(mean_t_en)
            
        del model
        torch.cuda.empty_cache()
        
    flat_embeddings = []
    labels = []
    
    model_colors = {
        "id": "#1f77b4",      
        "ft": "#ff7f0e",              
        "LPEP_PPIM": "#9467bd"        
    }
    
    model_markers = {
        "id": "o",
        "ft": "^",
        "LPEP_PPIM": "*"
    }
    
    model_friendly_names = {
        "id": "StyleTTS2 Indonesian",
        "ft": "StyleTTS2 Full Finetuning",
        "LPEP_PPIM": "Proposed Model"
    }
    
    for m_name, embeds in all_model_embeddings.items():
        if len(embeds) > 0:
            flat_embeddings.extend(embeds)
            labels.extend([m_name] * len(embeds))
            
    flat_embeddings = np.array(flat_embeddings)
    
    pca = PCA(n_components=min(30, len(flat_embeddings)))
    embeds_30d = pca.fit_transform(flat_embeddings)
    
    tsne = TSNE(n_components=2, perplexity=15, random_state=42)
    coords_2d = tsne.fit_transform(embeds_30d)
    
    # Calculate Silhouette and Davies-Bouldin scores for clustering quality assessment
    sil_2d = silhouette_score(coords_2d, labels)
    db_2d = davies_bouldin_score(coords_2d, labels)
    sil_30d = silhouette_score(embeds_30d, labels)
    db_30d = davies_bouldin_score(embeds_30d, labels)
    
    # Calculate per-method silhouette score
    sil_samples = silhouette_samples(coords_2d, labels)
    method_sil_scores = {}
    for m_name in MODELS_INFO.keys():
        idx = [i for i, l in enumerate(labels) if l == m_name]
        if len(idx) > 0:
            method_sil_scores[m_name] = np.mean(sil_samples[idx])
    
    ablation_df = pd.DataFrame({
        "Metric": ["Silhouette Score (2D)", "Davies-Bouldin Index (2D)", "Silhouette Score (30D)", "Davies-Bouldin Index (30D)"],
        "Value": [sil_2d, db_2d, sil_30d, db_30d]
    })
    
    ablation_metrics_path = os.path.join(OUTPUT_DIR, "ablation_clustering_metrics.csv")
    ablation_df.to_csv(ablation_metrics_path, index=False)
    print(f"--> Saved global ablation metrics to {ablation_metrics_path}")
    print("\nAblation Space Clustering Metrics:")
    print(ablation_df.to_string(index=False))
    print("-" * 50)
    
    plt.figure(figsize=(16, 12))
    for m_name in MODELS_INFO.keys():
        idx = [i for i, l in enumerate(labels) if l == m_name]
        if len(idx) > 0:
            # Use marker, color, and append silhouette score to the label
            label_with_score = f"{model_friendly_names[m_name]} (Silhouette: {method_sil_scores[m_name]:.3f})"
            plt.scatter(coords_2d[idx, 0], coords_2d[idx, 1], 
                        color=model_colors[m_name], 
                        marker=model_markers[m_name],
                        label=label_with_score,
                        s=150 if m_name != "LPEP_PPIM" else 300, 
                        edgecolors=model_colors[m_name], alpha=0.7 if m_name != "LPEP_PPIM" else 0.9)
            
    plt.tick_params(axis='both', which='major', labelsize=18)
    plt.legend(loc='lower right', fontsize=22)
    plt.tight_layout()
    
    out_path_png = os.path.join(OUTPUT_DIR, "global_ablation_tsne.png")
    out_path_svg = os.path.join(OUTPUT_DIR, "global_ablation_tsne.svg")
    out_path_docs_svg = os.path.join("docs", "global_ablation_tsne.svg")
    os.makedirs("docs", exist_ok=True)
    plt.savefig(out_path_png, dpi=300)
    plt.savefig(out_path_svg, format='svg')
    plt.savefig(out_path_docs_svg, format='svg')
    plt.close()
    print(f"--> Saved Visualization 2 to {out_path_png} and {out_path_svg}")

def run_visualization_3():
    print("\n--- Visualization 3: Style Space Clustering ---")
    
    basenames = [
        "jvm_00027_01760922907",
        "jvm_01519_00491410097",
        "jvm_04588_01437662624",
        "jvm_05970_00069378936",
        "jvm_07765_01373214577"
    ]
    
    to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
    
    # We load the LPEP_PPIM model to extract the style representations from the generated audio files
    try:
        model, model_params, _ = load_single_model("LPEP_PPIM")
    except Exception as e:
        print(f"Error loading LPEP_PPIM model: {e}")
        return
        
    style_vectors = {
        "gt": [],
        "id": [],
        "ft": [],
        "LPEP_PPIM": []
    }
    
    # Check paths
    paths_map = {
        "gt": "inference/ground_truth",
        "id": "inference/id",
        "ft": "inference/ft",
        "LPEP_PPIM": "inference/LPEP_PPIM"
    }
    
    for key, folder in paths_map.items():
        for bname in basenames:
            wav_path = os.path.join(folder, f"{bname}.wav")
            if not os.path.exists(wav_path):
                print(f"Warning: {wav_path} not found.")
                continue
            try:
                # Compute style vector
                v = compute_style(model, wav_path, to_mel) # [1, 256]
                style_vectors[key].append(v.squeeze().cpu().numpy())
            except Exception as e:
                print(f"Error computing style for {wav_path}: {e}")
                
    # Free memory
    del model
    torch.cuda.empty_cache()
    
    # Check if we have all vectors
    for k, v in style_vectors.items():
        if len(v) != len(basenames):
            print(f"Error: Incomplete style vectors for {k}. Got {len(v)}/{len(basenames)}")
            return
            
    # Calculate cosine similarity stats
    def cosine_sim(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
        
    sims = {
        "id": [],
        "ft": [],
        "LPEP_PPIM": []
    }
    
    for i in range(len(basenames)):
        gt_v = style_vectors["gt"][i]
        sims["id"].append(cosine_sim(style_vectors["id"][i], gt_v))
        sims["ft"].append(cosine_sim(style_vectors["ft"][i], gt_v))
        sims["LPEP_PPIM"].append(cosine_sim(style_vectors["LPEP_PPIM"][i], gt_v))
        
    sim_id = np.mean(sims["id"])
    sim_ft = np.mean(sims["ft"])
    sim_prop = np.mean(sims["LPEP_PPIM"])
    
    print(f"Average Style Cosine Similarity to Ground Truth:")
    print(f"  Indonesian (id): {sim_id:.4f}")
    print(f"  Full Finetuning (ft): {sim_ft:.4f}")
    print(f"  Proposed (LPEP_PPIM): {sim_prop:.4f}")
    
    # Plotting Grouped Bar Chart
    x = np.arange(len(basenames))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(14, 9))
    
    rects1 = ax.bar(x - width, sims["id"], width, label=f"StyleTTS2 Indonesian (Mean: {sim_id:.3f})", color="#1f77b4", alpha=0.85)
    rects2 = ax.bar(x, sims["ft"], width, label=f"StyleTTS2 Full Finetuning (Mean: {sim_ft:.3f})", color="#ff7f0e", alpha=0.85)
    rects3 = ax.bar(x + width, sims["LPEP_PPIM"], width, label=f"Proposed Model (Mean: {sim_prop:.3f})", color="#9467bd", alpha=0.9)
    
    ax.set_title("Style Cosine Similarity to Javanese Ground Truth per Sentence", fontsize=22, weight='bold', pad=15)
    ax.set_xlabel("Test Sentences", fontsize=18)
    ax.set_ylabel("Cosine Similarity", fontsize=18)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Sentence {i+1}" for i in range(len(basenames))], fontsize=16)
    ax.tick_params(axis='both', which='major', labelsize=16)
    
    # Set y limit to zoom in on the differences
    all_vals = sims["id"] + sims["ft"] + sims["LPEP_PPIM"]
    min_sim = min(all_vals)
    max_sim = max(all_vals)
    ax.set_ylim(max(0.0, min_sim - 0.05), min(1.0, max_sim + 0.05))
    
    ax.legend(loc='lower right', fontsize=16)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add values on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=12, weight='bold')
                        
    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    
    plt.tight_layout()
    
    out_path_png = os.path.join(OUTPUT_DIR, "style_space_clustering.png")
    out_path_svg = os.path.join(OUTPUT_DIR, "style_space_clustering.svg")
    out_path_docs_svg = os.path.join("docs", "style_space_clustering.svg")
    os.makedirs("docs", exist_ok=True)
    plt.savefig(out_path_png, dpi=300)
    plt.savefig(out_path_svg, format='svg')
    plt.savefig(out_path_docs_svg, format='svg')
    plt.close()
    print(f"--> Saved Visualization 3 to {out_path_png} and {out_path_svg}")

# Removed run_visualization_5 (integrated into combined visualization)

def main():
    print("=== StyleTTS2 Visualization Pipeline ===")
    
    # Run Combined Visualization (Phoneme Embedding Shift Space & Displacement magnitude)
    run_visualization_combined()
    
    # Run Visualization 2 (Global Ablation Space)
    run_visualization_4()
    
    # Run Visualization 3 (Style Space Clustering)
    run_visualization_3()
    
    print("\n=== Pipeline Complete! All visualizations are saved in ./visualizations ===")

if __name__ == "__main__":
    main()
