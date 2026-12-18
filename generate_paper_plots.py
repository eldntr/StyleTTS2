import os
import numpy as np
import matplotlib.pyplot as plt

# Set style manually
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.titlesize': 16,
    'savefig.bbox': 'tight',
    'savefig.dpi': 300
})

# Create visualizations folder if not exists
os.makedirs("visualizations", exist_ok=True)
os.makedirs("docs", exist_ok=True)

# Data definition from Paper.md
models_data = {
    "LPEP": {"params": 96.74, "trainable_pct": 56.29, "mcd": 42.563, "mcd_sl": 49.330, "f0_rmse": 0.279, "durmad": 0.474, "wer": 0.366, "rtf": 0.228, "cv_dur": 0.038, "cv_f0": 0.034, "cer": 0.145, "per": 0.323, "vde": 0.201, "gpe": 0.285, "hubert_sim": 0.979, "sec": 0.405, "utmos": 2.744, "mos_n": np.nan, "mos_pa": np.nan, "mos_overall": np.nan},
    "LPEP_PPIM": {"params": 142.00, "trainable_pct": 80.87, "mcd": 42.176, "mcd_sl": 45.725, "f0_rmse": 0.310, "durmad": 0.269, "wer": 0.222, "rtf": 0.190, "cv_dur": 0.034, "cv_f0": 0.023, "cer": 0.045, "per": 0.270, "vde": 0.139, "gpe": 0.512, "hubert_sim": 0.991, "sec": 0.413, "utmos": 2.583, "mos_n": 4.22, "mos_pa": 4.09, "mos_overall": 4.16},
    "LPEP_PPIM_FULL": {"params": 142.00, "trainable_pct": 80.87, "mcd": 40.056, "mcd_sl": 42.243, "f0_rmse": 0.192, "durmad": 0.184, "wer": 0.320, "rtf": 0.187, "cv_dur": 0.025, "cv_f0": 0.031, "cer": 0.112, "per": 0.288, "vde": 0.162, "gpe": 0.148, "hubert_sim": 0.987, "sec": 0.579, "utmos": 2.788, "mos_n": np.nan, "mos_pa": np.nan, "mos_overall": np.nan},
    "PPIM": {"params": 45.26, "trainable_pct": 25.90, "mcd": 41.977, "mcd_sl": 45.174, "f0_rmse": 0.343, "durmad": 0.252, "wer": 0.364, "rtf": 0.181, "cv_dur": 0.027, "cv_f0": 0.026, "cer": 0.114, "per": 0.440, "vde": 0.136, "gpe": 0.567, "hubert_sim": 0.983, "sec": 0.386, "utmos": 2.473, "mos_n": np.nan, "mos_pa": np.nan, "mos_overall": np.nan},
    "en": {"params": 172.06, "trainable_pct": 100.00, "mcd": 44.848, "mcd_sl": 52.889, "f0_rmse": 0.504, "durmad": 0.609, "wer": 10.689, "rtf": 0.406, "cv_dur": 0.044, "cv_f0": 0.096, "cer": 5.895, "per": 0.910, "vde": 0.299, "gpe": 0.529, "hubert_sim": 0.954, "sec": 0.080, "utmos": 2.739, "mos_n": np.nan, "mos_pa": np.nan, "mos_overall": np.nan},
    "ft": {"params": 171.05, "trainable_pct": 100.00, "mcd": 41.434, "mcd_sl": 46.779, "f0_rmse": 0.300, "durmad": 0.442, "wer": 0.161, "rtf": 0.179, "cv_dur": 0.017, "cv_f0": 0.024, "cer": 0.039, "per": 0.208, "vde": 0.139, "gpe": 0.427, "hubert_sim": 0.988, "sec": 0.442, "utmos": 2.841, "mos_n": 4.02, "mos_pa": 3.92, "mos_overall": 3.97},
    "id": {"params": 171.05, "trainable_pct": 100.00, "mcd": 43.946, "mcd_sl": 49.917, "f0_rmse": 0.408, "durmad": 0.423, "wer": 0.361, "rtf": 0.183, "cv_dur": 0.030, "cv_f0": 0.019, "cer": 0.103, "per": 0.383, "vde": 0.261, "gpe": 0.378, "hubert_sim": 0.984, "sec": 0.328, "utmos": 3.012, "mos_n": 3.09, "mos_pa": 3.03, "mos_overall": 3.06},
    "mms": {"params": 36.28, "trainable_pct": 100.00, "mcd": 41.932, "mcd_sl": 47.291, "f0_rmse": 0.395, "durmad": 0.417, "wer": 0.301, "rtf": 0.135, "cv_dur": 0.042, "cv_f0": 0.013, "cer": 0.086, "per": 0.281, "vde": 0.178, "gpe": 0.367, "hubert_sim": 0.984, "sec": 0.287, "utmos": 3.038, "mos_n": 3.58, "mos_pa": 3.60, "mos_overall": 3.59},
    "omnivoice": {"params": 812.92, "trainable_pct": 100.00, "mcd": 39.246, "mcd_sl": 45.835, "f0_rmse": 0.202, "durmad": 0.518, "wer": 0.406, "rtf": 7.816, "cv_dur": 0.016, "cv_f0": 0.019, "cer": 0.095, "per": 0.315, "vde": 0.161, "gpe": 0.097, "hubert_sim": 0.983, "sec": 0.634, "utmos": 2.727, "mos_n": 3.58, "mos_pa": 3.52, "mos_overall": 3.55}
}

# -------------------------------------------------------------
# PLOT 1: Subjective MOS (Human Evaluation) Comparison
# -------------------------------------------------------------
def plot_subjective_mos():
    models = ["LPEP_PPIM", "ft", "mms", "omnivoice", "id"]
    labels = ["LPEP+PPIM\n(Proposed)", "Full FT (ft)", "MMS", "Omnivoice", "Indonesian\nPretrained (id)"]
    
    mos_n = [models_data[m]["mos_n"] for m in models]
    mos_pa = [models_data[m]["mos_pa"] for m in models]
    mos_overall = [models_data[m]["mos_overall"] for m in models]
    
    # Ground Truth Reference
    gt_overall = 4.61
    
    x = np.arange(len(models))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.grid(True, linestyle='--', alpha=0.6, zorder=0)
    
    # Custom color palette
    colors = ["#1f77b4", "#7ec0ee", "#ff7f0e"]
    
    rects1 = ax.bar(x - width, mos_n, width, label='MOS Naturalness (MOS-N)', color=colors[0], alpha=0.9, edgecolor='black', linewidth=0.7, zorder=3)
    rects2 = ax.bar(x, mos_pa, width, label='MOS Pronunciation Accuracy (MOS-PA)', color=colors[1], alpha=0.9, edgecolor='black', linewidth=0.7, zorder=3)
    rects3 = ax.bar(x + width, mos_overall, width, label='Overall NMOS Mean', color=colors[2], alpha=0.9, edgecolor='black', linewidth=0.7, zorder=3)
    
    # Plot Ground Truth lines
    ax.axhline(y=gt_overall, color='red', linestyle='--', linewidth=1.5, label='Ground Truth (Overall: 4.61)', zorder=4)
    
    ax.set_ylabel('Score (1-5 Scale)', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight='semibold')
    ax.set_ylim(0, 5.2)
    ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.9)
    
    # Label formatting
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='semibold', zorder=5)
                        
    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    
    plt.tight_layout()
    plt.savefig("visualizations/subjective_mos_comparison.png", dpi=300)
    plt.savefig("docs/subjective_mos_comparison.svg", format='svg')
    plt.close()
    print("Saved subjective_mos_comparison.png")

# -------------------------------------------------------------
# PLOT 2: Efficiency (RTF) vs Subjective Quality (MOS) with Parameter Size Bubbles
# -------------------------------------------------------------
def plot_rtf_vs_mos():
    models = ["LPEP_PPIM", "ft", "mms", "omnivoice", "id"]
    labels = ["LPEP+PPIM (Proposed)", "Full FT (ft)", "MMS", "Omnivoice", "Indonesian Pretrained (id)"]
    
    rtf = [models_data[m]["rtf"] for m in models]
    mos = [models_data[m]["mos_overall"] for m in models]
    params = [models_data[m]["params"] for m in models]
    
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.grid(True, linestyle='--', alpha=0.6, zorder=0)
    
    # Scale sizes for representation (bubble size)
    sizes = [p * 3.5 for p in params]
    # Add a custom offset or min size so smaller bubbles are visible
    sizes = [max(s, 200) for s in sizes]
    
    # Custom coloring for bubbles
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728", "#9467bd"]
    
    scatter = ax.scatter(rtf, mos, s=sizes, c=colors, alpha=0.7, edgecolors='black', linewidths=1.5, zorder=3)
    
    # Ground Truth baseline
    ax.axhline(y=4.61, color='gray', linestyle=':', label='Ground Truth MOS (4.61)', zorder=2)
    
    # Label bubbles
    for i, txt in enumerate(labels):
        # Shift label coordinates slightly for readability
        x_offset = rtf[i] * 0.05 if rtf[i] < 5 else -rtf[i] * 0.3
        y_offset = 0.08
        if txt == "MMS":
            y_offset = -0.18
        elif txt == "Full FT (ft)":
            y_offset = -0.15
        elif txt == "Indonesian Pretrained (id)":
            y_offset = 0.1
            
        ax.annotate(f"{txt}\n({params[i]:.1f}M params)", 
                    (rtf[i], mos[i]), 
                    xytext=(rtf[i] + x_offset, mos[i] + y_offset),
                    fontsize=10, 
                    fontweight='bold',
                    ha='center',
                    arrowprops=dict(arrowstyle="->", color='gray', lw=0.8, alpha=0.5), zorder=5)
    
    ax.set_xscale('log')
    ax.set_xlabel('Real-Time Factor (RTF, log-scale) [lower is faster]', fontsize=12, fontweight='bold')
    ax.set_ylabel('Overall NMOS Score (Human Evaluation)', fontsize=12, fontweight='bold')
    ax.set_xlim(0.08, 15.0)
    ax.set_ylim(2.5, 5.0)
    
    # Legend only for Ground Truth line
    ax.legend(loc='lower right', frameon=True)
    
    plt.tight_layout()
    plt.savefig("visualizations/mos_vs_rtf_params.png", dpi=300)
    plt.savefig("docs/mos_vs_rtf_params.svg", format='svg')
    plt.close()
    print("Saved mos_vs_rtf_params.png")

# -------------------------------------------------------------
# PLOT 3: Ablation Study Comparison (F0 RMSE, DURMAD, MCD)
# -------------------------------------------------------------
def plot_ablation_metrics():
    # We compare: PPIM, LPEP, LPEP_PPIM (proposed), and ft (full fine-tuned)
    ablation_models = ["PPIM", "LPEP", "LPEP_PPIM", "ft"]
    labels = ["PPIM-only", "LPEP-only", "Proposed", "Full FT"]
    
    f0_rmse = [models_data[m]["f0_rmse"] for m in ablation_models]
    durmad = [models_data[m]["durmad"] for m in ablation_models]
    mcd = [models_data[m]["mcd"] for m in ablation_models]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    
    # Palette
    color_palette = ["#bcbd22", "#17becf", "#2ca02c", "#1f77b4"]
    
    # Subplot 1: F0 RMSE (lower is better)
    axes[0].grid(True, linestyle='--', alpha=0.6, zorder=0)
    axes[0].bar(labels, f0_rmse, color=color_palette, edgecolor='black', linewidth=0.7, alpha=0.85, zorder=3)
    axes[0].set_ylabel('F0 RMSE (Log F0 Deviation) [↓]', fontsize=11, fontweight='bold')
    axes[0].set_title('Pitch Accuracy (F0 RMSE)', fontsize=12, fontweight='bold')
    for idx, val in enumerate(f0_rmse):
        axes[0].text(idx, val + 0.005, f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='semibold', zorder=5)
    axes[0].set_ylim(0, 0.42)
    
    # Subplot 2: DURMAD (lower is better)
    axes[1].grid(True, linestyle='--', alpha=0.6, zorder=0)
    axes[1].bar(labels, durmad, color=color_palette, edgecolor='black', linewidth=0.7, alpha=0.85, zorder=3)
    axes[1].set_ylabel('DURMAD (Seconds) [↓]', fontsize=11, fontweight='bold')
    axes[1].set_title('Duration Alignment (DURMAD)', fontsize=12, fontweight='bold')
    for idx, val in enumerate(durmad):
        axes[1].text(idx, val + 0.008, f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='semibold', zorder=5)
    axes[1].set_ylim(0, 0.55)
        
    # Subplot 3: MCD (lower is better)
    axes[2].grid(True, linestyle='--', alpha=0.6, zorder=0)
    axes[2].bar(labels, mcd, color=color_palette, edgecolor='black', linewidth=0.7, alpha=0.85, zorder=3)
    axes[2].set_ylabel('MCD (dB) [↓]', fontsize=11, fontweight='bold')
    axes[2].set_title('Mel-Cepstral Distortion (MCD)', fontsize=12, fontweight='bold')
    for idx, val in enumerate(mcd):
        axes[2].text(idx, val + 0.5, f'{val:.2f}', ha='center', va='bottom', fontsize=9, fontweight='semibold', zorder=5)
    axes[2].set_ylim(35, 45)
    
    # Rotate labels to prevent overlap
    plt.setp(axes[0].get_xticklabels(), rotation=15, ha='right')
    plt.setp(axes[1].get_xticklabels(), rotation=15, ha='right')
    plt.setp(axes[2].get_xticklabels(), rotation=15, ha='right')
    
    plt.tight_layout()
    plt.savefig("visualizations/ablation_metrics.png", dpi=300)
    plt.savefig("docs/ablation_metrics.svg", format='svg')
    plt.close()
    print("Saved ablation_metrics.png")

# -------------------------------------------------------------
# PLOT 4: Data Scaling Impact (32 min subset vs Full dataset)
# -------------------------------------------------------------
def plot_data_scaling():
    datasets = ["LPEP_PPIM (32 Mins)", "LPEP_PPIM_FULL (Full Dataset)"]
    
    # Metrics to show
    mcd = [models_data["LPEP_PPIM"]["mcd"], models_data["LPEP_PPIM_FULL"]["mcd"]]
    f0_rmse = [models_data["LPEP_PPIM"]["f0_rmse"], models_data["LPEP_PPIM_FULL"]["f0_rmse"]]
    sec = [models_data["LPEP_PPIM"]["sec"], models_data["LPEP_PPIM_FULL"]["sec"]]
    wer = [models_data["LPEP_PPIM"]["wer"], models_data["LPEP_PPIM_FULL"]["wer"]]
    
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    
    colors = ["#ff7f0e", "#1f77b4"] # subset vs full colors
    
    # 1. MCD (↓)
    axes[0, 0].grid(True, linestyle='--', alpha=0.6, zorder=0)
    axes[0, 0].bar(datasets, mcd, color=colors, edgecolor='black', width=0.4, alpha=0.85, zorder=3)
    axes[0, 0].set_ylabel('MCD (dB) [↓]', fontweight='bold')
    axes[0, 0].set_title('Spectral Quality (MCD)', fontweight='bold')
    axes[0, 0].set_ylim(35, 44)
    for idx, val in enumerate(mcd):
        axes[0, 0].text(idx, val + 0.1, f'{val:.3f}', ha='center', va='bottom', fontweight='semibold', zorder=5)
        
    # 2. F0 RMSE (↓)
    axes[0, 1].grid(True, linestyle='--', alpha=0.6, zorder=0)
    axes[0, 1].bar(datasets, f0_rmse, color=colors, edgecolor='black', width=0.4, alpha=0.85, zorder=3)
    axes[0, 1].set_ylabel('F0 RMSE (Log Pitch Deviation) [↓]', fontweight='bold')
    axes[0, 1].set_title('Pitch Accuracy (F0 RMSE)', fontweight='bold')
    axes[0, 1].set_ylim(0, 0.35)
    for idx, val in enumerate(f0_rmse):
        axes[0, 1].text(idx, val + 0.005, f'{val:.3f}', ha='center', va='bottom', fontweight='semibold', zorder=5)
        
    # 3. Speaker Similarity SEC (↑)
    axes[1, 0].grid(True, linestyle='--', alpha=0.6, zorder=0)
    axes[1, 0].bar(datasets, sec, color=colors, edgecolor='black', width=0.4, alpha=0.85, zorder=3)
    axes[1, 0].set_ylabel('Speaker Embedding Cosine (SEC) [↑]', fontweight='bold')
    axes[1, 0].set_title('Speaker Similarity (SEC)', fontweight='bold')
    axes[1, 0].set_ylim(0, 0.7)
    for idx, val in enumerate(sec):
        axes[1, 0].text(idx, val + 0.01, f'{val:.3f}', ha='center', va='bottom', fontweight='semibold', zorder=5)
        
    # 4. WER (↓)
    axes[1, 1].grid(True, linestyle='--', alpha=0.6, zorder=0)
    axes[1, 1].bar(datasets, wer, color=colors, edgecolor='black', width=0.4, alpha=0.85, zorder=3)
    axes[1, 1].set_ylabel('Word Error Rate (WER) [↓]', fontweight='bold')
    axes[1, 1].set_title('Intelligibility (WER)', fontweight='bold')
    axes[1, 1].set_ylim(0, 0.4)
    for idx, val in enumerate(wer):
        axes[1, 1].text(idx, val + 0.01, f'{val:.3f}', ha='center', va='bottom', fontweight='semibold', zorder=5)
        
    plt.tight_layout()
    plt.savefig("visualizations/data_scaling_comparison.png", dpi=300)
    plt.savefig("docs/data_scaling_comparison.svg", format='svg')
    plt.close()
    print("Saved data_scaling_comparison.png")

if __name__ == "__main__":
    plot_subjective_mos()
    plot_rtf_vs_mos()
    plot_ablation_metrics()
    plot_data_scaling()
    print("All plots generated successfully!")
