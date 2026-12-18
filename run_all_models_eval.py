import os
import subprocess
import glob

def find_first_by_ext(directory, ext):
    files = glob.glob(os.path.join(directory, ext))
    return files[0] if files else None

def main():
    models_dir = "models"
    local_dir = "local"
    speakers = ["05522", "05219", "09724"]
    
    subdirs = sorted([d for d in os.listdir(models_dir) if os.path.isdir(os.path.join(models_dir, d))])
    
    print(f"Found {len(subdirs)} models to process: {subdirs}")
    
    # Clean up previous mos_test runs
    mos_test_dir = os.path.join(local_dir, "mos_test")
    if os.path.exists(mos_test_dir):
        print(f"[+] Cleaning up previous mos_test files in {mos_test_dir}...")
        import shutil
        shutil.rmtree(mos_test_dir)
        
    for model_name in subdirs:
        model_path = os.path.join(models_dir, model_name)
        
        # Find config and checkpoint
        config = find_first_by_ext(model_path, "*.yml") or find_first_by_ext(model_path, "*.yaml")
        checkpoint = find_first_by_ext(model_path, "*.pth")
        
        if not config or not checkpoint:
            print(f"[-] Skipping {model_name}: missing config or checkpoint.")
            continue
            
        print(f"\n==================================================")
        print(f"Processing model: {model_name}")
        print(f"Config: {config}")
        print(f"Checkpoint: {checkpoint}")
        print(f"==================================================")
        
        # Step 1: Extract style vectors for each speaker
        style_vector_paths = {}
        success = True
        for spk in speakers:
            output_pt = os.path.join(local_dir, f"temp_style_{model_name}_{spk}.pt")
            style_vector_paths[spk] = output_pt
            
            print(f"[+] Extracting average style for speaker {spk}...")
            cmd_extract = [
                ".venv/bin/python", "extract_average_styles.py",
                "--audio_dir", "local/jv/wavs/",
                "--speaker_id", spk,
                "--output_path", output_pt,
                "--config", config,
                "--checkpoint", checkpoint
            ]
            
            res = subprocess.run(cmd_extract, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"[-] Error extracting style for {spk}: {res.stderr or res.stdout}")
                success = False
                break
                
        if not success:
            # Clean up and skip to next model
            for path in style_vector_paths.values():
                if os.path.exists(path):
                    os.remove(path)
            continue
            
        # Step 2: Run generation for all 5 sentences
        output_wav_dir = os.path.join(local_dir, "mos_test", f"styletts2_{model_name.lower()}")
        print(f"[+] Generating sentences to {output_wav_dir}...")
        
        cmd_gen = [
            ".venv/bin/python", "generate_test_sentences.py",
            "--config", config,
            "--checkpoint", checkpoint,
            "--output_dir", output_wav_dir,
            "--spk_05522", style_vector_paths["05522"],
            "--spk_05219", style_vector_paths["05219"],
            "--spk_09724", style_vector_paths["09724"]
        ]
        
        res = subprocess.run(cmd_gen, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[-] Error generating sentences: {res.stderr or res.stdout}")
        else:
            print(f"[+] Finished generating for {model_name}!")
            
        # Step 3: Clean up temporary style files
        for path in style_vector_paths.values():
            if os.path.exists(path):
                os.remove(path)
                
    print("\n[+] All models processed successfully!")

if __name__ == '__main__':
    main()
