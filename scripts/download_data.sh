#!/bin/bash
set -e
export HF_TOKEN="${HF_TOKEN:-}"

echo "Membuat direktori..."
mkdir -p ../local/id
mkdir -p ../local/jv

cat << 'EOF' > download_temp_user.py
import os
import shutil
import zipfile
from huggingface_hub import hf_hub_download

# print("Mendownload final_dataset.zip (ID)...")
# id_zip = hf_hub_download(
#     repo_id="eldntr/final_dataset",
#     filename="final_dataset.zip",
#     repo_type="dataset"
# )

# print("Mengekstrak final_dataset.zip ke ../local/id...")
# with zipfile.ZipFile(id_zip, 'r') as zip_ref:
#     zip_ref.extractall('../local/id')

print("Mendownload final_dataset_jv.zip (JV)...")
jv_zip = hf_hub_download(
    repo_id="eldntr/final_dataset",
    filename="final_dataset_jv.zip",
    repo_type="dataset"
)

print("Mengekstrak final_dataset_jv.zip ke ../local/jv...")
with zipfile.ZipFile(jv_zip, 'r') as zip_ref:
    zip_ref.extractall('../local/jv')

print("Mendownload Model StyleTTS2-LibriTTS (epochs_2nd_00020.pth)...")
weights_path = hf_hub_download(
    repo_id="yl4579/StyleTTS2-LibriTTS", 
    filename="Models/LibriTTS/epochs_2nd_00020.pth"
)

print("Mendownload Config StyleTTS2-LibriTTS...")
config_path = hf_hub_download(
    repo_id="yl4579/StyleTTS2-LibriTTS", 
    filename="Models/LibriTTS/config.yml"
)

print("Menyalin model dan config ke ../local/...")
os.makedirs('../local', exist_ok=True)
shutil.copy(weights_path, '../local/epochs_2nd_00020.pth')
shutil.copy(config_path, '../local/config.yml')

print("Semua proses selesai!")
EOF

echo "Menjalankan skrip Python untuk download..."
.venv/bin/python download_temp_user.py

echo "Merapikan struktur folder..."
if [ -d "../local/id/final_dataset" ]; then
    mv ../local/id/final_dataset/* ../local/id/ 2>/dev/null || true
    rm -rf ../local/id/final_dataset
fi

if [ -d "../local/jv/create-dataset" ]; then
    mv ../local/jv/create-dataset/jv/final_dataset_jv/* ../local/jv/ 2>/dev/null || true
    rm -rf ../local/jv/create-dataset
fi

echo "Membersihkan file sementara..."
rm download_temp_user.py

echo "Selesai!"
