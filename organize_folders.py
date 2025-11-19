# Quick script to organize the /train folder with the dataset
import os
import shutil
from glob import glob
from tqdm import tqdm

# Path to extracter dataset
base_dir = "data/English/Img/GoodImg/Bmp"
output_dir = "train"

os.makedirs(output_dir, exist_ok=True)

# Since the files are organized in numbers, we can make a dictionary to map the folder/img name to the digit/letter
mapping = {}

# Digits 0-9 (Sample001-Sample010)
for i in range(1, 11):
    mapping[f"Sample{str(i).zfill(3)}"] = str(i - 1)

# Uppercase A-Z (Sample011-Sample036)
for i, ch in enumerate(range(ord('A'), ord('Z') + 1), start=11):
    mapping[f"Sample{str(i).zfill(3)}"] = chr(ch)

# Create class folders
for c in list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    os.makedirs(os.path.join(output_dir, c), exist_ok=True)

# Iterate through all samples and copy images
for sample_folder in tqdm(sorted(os.listdir(base_dir))):
    if sample_folder not in mapping:
        continue
    label = mapping[sample_folder]
    img_paths = glob(os.path.join(base_dir, sample_folder, "*.png"))

    for img_path in img_paths:
        shutil.copy(img_path, os.path.join(output_dir, label))