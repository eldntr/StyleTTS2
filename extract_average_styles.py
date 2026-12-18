import os
import argparse
import torch
import yaml
import librosa
import numpy as np
import torchaudio
import glob
from tqdm import tqdm

from models import build_model, load_ASR_models, load_F0_models
from utils import recursive_munch
from Utils.PLBERT.util import load_plbert

def main():
    parser = argparse.ArgumentParser(description='Extract and average style vectors for StyleTTS2')
    parser.add_argument('--audio_dir', type=str, required=True, help='Directory containing audio samples of the speaker')
    parser.add_argument('--speaker_id', type=str, default=None, help='Speaker ID to filter files (e.g. 05522)')
    parser.add_argument('--output_path', type=str, required=True, help='Output path to save the averaged style vector (.pt)')
    parser.add_argument('--config', type=str, default='Models/jv30/config_ft.yml', help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default='Models/jv30/epoch_2nd_00024.pth', help='Path to checkpoint')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load Config and Models
    config = yaml.safe_load(open(args.config))
    
    print("Loading models...")
    ASR_config = config.get('ASR_config', False)
    ASR_path = config.get('ASR_path', False)
    text_aligner = load_ASR_models(ASR_path, ASR_config)

    F0_path = config.get('F0_path', False)
    pitch_extractor = load_F0_models(F0_path)

    BERT_path = config.get('PLBERT_dir', False)
    plbert = load_plbert(BERT_path)

    model_params = recursive_munch(config['model_params'])
    model = build_model(model_params, text_aligner, pitch_extractor, plbert)
    
    # Load Checkpoint
    print(f"Loading checkpoint {args.checkpoint}...")
    params_whole = torch.load(args.checkpoint, map_location='cpu')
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
    _ = [model[key].to(device) for key in model]

    to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
    mean, std = -4, 4

    def preprocess(wave):
        wave_tensor = torch.from_numpy(wave).float()
        mel_tensor = to_mel(wave_tensor)
        mel_tensor = (torch.log(1e-5 + mel_tensor.unsqueeze(0)) - mean) / std
        return mel_tensor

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

    # Find audio files
    pattern = f"*{args.speaker_id}*" if args.speaker_id else "*"
    audio_extensions = [f'{pattern}.wav', f'{pattern}.mp3', f'{pattern}.flac']
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(glob.glob(os.path.join(args.audio_dir, ext)))
        audio_files.extend(glob.glob(os.path.join(args.audio_dir, ext.upper())))

    if len(audio_files) == 0:
        print(f"Error: No audio files found in {args.audio_dir}")
        return

    print(f"Found {len(audio_files)} audio samples. Extracting style vectors...")
    
    style_vectors = []
    for path in tqdm(audio_files):
        try:
            style_vec = compute_style(path)
            style_vectors.append(style_vec)
        except Exception as e:
            print(f"Failed to process {path}: {e}")

    if len(style_vectors) == 0:
        print("Error: Could not compute style vector for any file.")
        return

    # Average the style vectors along batch dimension (dim=0)
    print("Averaging style vectors...")
    style_stack = torch.stack(style_vectors, dim=0) # [N, 1, 512]
    avg_style = torch.mean(style_stack, dim=0) # [1, 512]
    
    # Save the averaged style vector
    os.makedirs(os.path.dirname(args.output_path) if os.path.dirname(args.output_path) else '.', exist_ok=True)
    torch.save(avg_style, args.output_path)
    print(f"Successfully saved averaged style vector to {args.output_path}")

if __name__ == '__main__':
    main()
