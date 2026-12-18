import os
import argparse
import torch
import yaml
import librosa
import numpy as np
import torchaudio
import soundfile as sf
import nltk
from nltk.tokenize import word_tokenize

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

def main():
    parser = argparse.ArgumentParser(description='Batch synthesize Javanese MOS sentences using StyleTTS2')
    parser.add_argument('--config', type=str, default='models/ft/config_ft.yml', help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default='models/ft/epoch_2nd_00024.pth', help='Path to checkpoint')
    parser.add_argument('--output_dir', type=str, default='local/mos_test/styletts2', help='Directory to save output wavs')
    parser.add_argument('--alpha', type=float, default=0.3, help='Timbre preservation factor')
    parser.add_argument('--beta', type=float, default=0.7, help='Prosody preservation factor')
    parser.add_argument('--steps', type=int, default=5, help='Diffusion steps')
    parser.add_argument('--lang_id', type=int, default=None, help='Language ID (0 for Indo, 1 for Javanese)')
    parser.add_argument('--spk_05522', type=str, default='local/spk_05522_avg.pt', help='Path to speaker 05522 style vector')
    parser.add_argument('--spk_05219', type=str, default='local/spk_05219_avg.pt', help='Path to speaker 05219 style vector')
    parser.add_argument('--spk_09724', type=str, default='local/spk_09724_avg.pt', help='Path to speaker 09724 style vector')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load Config
    config = yaml.safe_load(open(args.config))
    
    # Load Models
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
    _ = [model[key].eval() for key in model]
    _ = [model[key].to(device) for key in model]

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

    sampler = DiffusionSampler(
        model.diffusion.diffusion,
        sampler=ADPM2Sampler(),
        sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0),
        clamp=False
    )

    to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
    mean, std = -4, 4

    def length_to_mask(lengths):
        mask = torch.arange(lengths.max()).unsqueeze(0).expand(lengths.shape[0], -1).type_as(lengths)
        mask = torch.gt(mask+1, lengths.unsqueeze(1))
        return mask

    def preprocess(wave):
        wave_tensor = torch.from_numpy(wave).float()
        mel_tensor = to_mel(wave_tensor)
        mel_tensor = (torch.log(1e-5 + mel_tensor.unsqueeze(0)) - mean) / std
        return mel_tensor

    def compute_style_from_audio(path):
        wave, sr = librosa.load(path, sr=24000)
        audio, index = librosa.effects.trim(wave, top_db=30)
        if sr != 24000:
            audio = librosa.resample(audio, sr, 24000)
        mel_tensor = preprocess(audio).to(device)

        with torch.no_grad():
            ref_s = model.style_encoder(mel_tensor.unsqueeze(1))
            ref_p = model.predictor_encoder(mel_tensor.unsqueeze(1))

        return torch.cat([ref_s, ref_p], dim=1)

    # 5 Sentences defined by the user
    sentences = {
        "1_ngoko": "Sesuk awan aja lali mampir tuku sega pecel ning prapatan wetan, ya.",
        "2_krama": "Nyuwun pangapunten, menawi panjenengan kersa rawuh ing adicara punika benjing sonten.",
        "3_tanya": "Lho, geneya kok kowe ora melu mangkat bareng kanca-kancamu mau esuk?",
        "4_fonetik": "Bocah cilik kuwi mangan gethuk karo ngombe wedang rondhe ning ngisor wit gedhe.",
        "5_naratif": "Wong urip iku kudu tansah eling lan waspada, aja mung nggugu karepe dhewe."
    }

    # Define 5 Voices (Speakers) for the MOS test
    # We will look for some clean files of our 3 speakers from the dataset as the reference audios.
    # We can define a dictionary of 5 voices.
    # Voice 1: Speaker 05522 (Average or Golden reference)
    # Voice 2: Speaker 05219 (Average or Golden reference)
    # Voice 3: Speaker 09724 (Average or Golden reference)
    # Voice 4: Speaker 05522 (Different reference sample to represent a different style/expression)
    # Voice 5: Speaker 05219 (Different reference sample to represent a different style/expression)
    
    # We will search for reference files dynamically if they are not pre-computed.
    print("Finding reference files for the 5 voices...")
    import glob
    
    # 3 Average Voices to compare
    voices = {
        "spk05522_avg": args.spk_05522,
        "spk05219_avg": args.spk_05219,
        "spk09724_avg": args.spk_09724
    }

    # Verify if all .pt files exist
    missing_files = [path for path in voices.values() if not os.path.exists(path)]
    if missing_files:
        print(f"Error: The following average style vector files are missing: {missing_files}")
        print("Please extract them first using extract_average_styles.py.")
        return

    print("\n--- Voices for MOS Test ---")
    for name, ref_path in voices.items():
        print(f"  {name}: {ref_path}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    textcleaner = TextCleaner()

    print("\nStarting generation...")
    for voice_name, ref_path in voices.items():
        print(f"\nProcessing {voice_name}...")
        
        # Load style
        # Check if it's a pre-computed .pt file or a wav file
        if ref_path.endswith('.pt'):
            ref_s = torch.load(ref_path, map_location=device)
        else:
            ref_s = compute_style_from_audio(ref_path)

        for key, text_raw in sentences.items():
            text = text_raw.strip()
            
            # Phonemize
            try:
                import phonemizer
                global_phonemizer = phonemizer.backend.EspeakBackend(language='id', preserve_punctuation=True, with_stress=True)
                text = global_phonemizer.phonemize([text])[0]
            except Exception as e:
                print(f"WARNING: Phonemization failed! Using raw text instead. Error: {e}")

            ps = word_tokenize(text)
            ps = ' '.join(ps)
            tokens = textcleaner(ps)
            tokens.insert(0, 0)
            tokens = torch.LongTensor(tokens).to(device).unsqueeze(0)

            with torch.no_grad():
                input_lengths = torch.LongTensor([tokens.shape[-1]]).to(device)
                text_mask = length_to_mask(input_lengths).to(device)

                if getattr(model_params, 'use_lpep', False):
                    lang_id_val = args.lang_id if args.lang_id is not None else config.get('lang_id', 1)
                    t_en = model.text_encoder(tokens, input_lengths, text_mask, lang_id=lang_id_val)
                else:
                    t_en = model.text_encoder(tokens, input_lengths, text_mask)
                
                bert_dur = model.bert(tokens, attention_mask=(~text_mask).int())
                d_en = model.bert_encoder(bert_dur).transpose(-1, -2) 

                s_pred = sampler(noise = torch.randn((1, 256)).unsqueeze(1).to(device), 
                                  embedding=bert_dur,
                                  embedding_scale=1,
                                  features=ref_s,
                                  num_steps=args.steps).squeeze(1)

                s = s_pred[:, 128:]
                ref = s_pred[:, :128]

                ref = args.alpha * ref + (1 - args.alpha) * ref_s[:, :128]
                s = args.beta * s + (1 - args.beta) * ref_s[:, 128:]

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
            
            # Save output
            output_filename = f"{voice_name}_{key}.wav"
            output_path = os.path.join(args.output_dir, output_filename)
            sf.write(output_path, wav, 24000)
            print(f"  -> Saved {output_filename}")

    print("\nSynthesis completed! Output files are in:", args.output_dir)

if __name__ == '__main__':
    main()
