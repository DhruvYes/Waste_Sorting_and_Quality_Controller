import os
import glob
import json
import random
import pandas as pd
from collections import defaultdict

# --- CONFIGURATION ---
DATASET_1_DIR = r"C:\Users\dhruv\Downloads\archive (17)\images\images"
DATASET_2_DIR = r"C:\Users\dhruv\Projects\AI Waste Sorting Project\DATASET"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(OUTPUT_DIR, "dataset_manifest.csv")
MAPPING_PATH = os.path.join(OUTPUT_DIR, "class_mapping.json")

# Mapping Dataset 1's granular subcategories into Master Categories
D1_MAPPING = {
    "aerosol_cans": "metal",
    "aluminum_food_cans": "metal",
    "aluminum_soda_cans": "metal",
    "steel_food_cans": "metal",
    "cardboard_boxes": "cardboard",
    "cardboard_packaging": "cardboard",
    "clothing": "clothes",
    "coffee_grounds": "biological",
    "eggshells": "biological",
    "food_waste": "biological",
    "tea_bags": "biological",
    "glass_beverage_bottles": "glass",
    "glass_cosmetic_containers": "glass",
    "glass_food_jars": "glass",
    "magazines": "paper",
    "newspaper": "paper",
    "office_paper": "paper",
    "paper_cups": "paper",
    "disposable_plastic_cutlery": "plastic",
    "plastic_cup_lids": "plastic",
    "plastic_detergent_bottles": "plastic",
    "plastic_food_containers": "plastic",
    "plastic_shopping_bags": "plastic",
    "plastic_soda_bottles": "plastic",
    "plastic_straws": "plastic",
    "plastic_trash_bags": "plastic",
    "plastic_water_bottles": "plastic",
    "shoes": "shoes",
    "styrofoam_cups": "trash",
    "styrofoam_food_containers": "trash"
}

# Dataset 2's direct mapping
D2_MAPPING = {
    "battery": "battery",
    "biological": "biological",
    "cardboard": "cardboard",
    "clothes": "clothes",
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "shoes": "shoes",
    "trash": "trash"
}

MASTER_CLASSES = sorted(list(set(D2_MAPPING.values())))

def build_dataset_index(seed=42):
    random.seed(seed)
    records = []

    print(f"Scanning Dataset 1: {DATASET_1_DIR}...")
    # Dataset 1 has: <subcat>/<default|real_world>/<filename>
    for subcat, master in D1_MAPPING.items():
        subcat_path = os.path.join(DATASET_1_DIR, subcat)
        if not os.path.exists(subcat_path):
            continue
        for variant in ["default", "real_world"]:
            var_path = os.path.join(subcat_path, variant)
            if not os.path.exists(var_path):
                continue
            for f in os.listdir(var_path):
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    records.append({
                        "file_path": os.path.join(var_path, f),
                        "source_dataset": "Kaggle_Household_Recyclable",
                        "original_subcat": subcat,
                        "master_class": master,
                        "is_real_world": (variant == "real_world")
                    })

    print(f"Scanning Dataset 2: {DATASET_2_DIR}...")
    # Dataset 2 has: <master_class>/<filename>
    for cat, master in D2_MAPPING.items():
        cat_path = os.path.join(DATASET_2_DIR, cat)
        if not os.path.exists(cat_path):
            continue
        for f in os.listdir(cat_path):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                records.append({
                    "file_path": os.path.join(cat_path, f),
                    "source_dataset": "AI_Waste_Primary_Dataset",
                    "original_subcat": cat,
                    "master_class": master,
                    "is_real_world": True
                })

    df = pd.DataFrame(records)
    print(f"Total collected images: {len(df)}")

    # Stratified Train (70%) / Validation (15%) / Test (15%) split per master class
    split_col = []
    df_sorted = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    class_indices = defaultdict(list)
    for idx, row in df_sorted.iterrows():
        class_indices[row['master_class']].append(idx)

    split_map = {}
    for cls, indices in class_indices.items():
        n = len(indices)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        # n_test gets remainder

        for i in indices[:n_train]:
            split_map[i] = "train"
        for i in indices[n_train:n_train + n_val]:
            split_map[i] = "val"
        for i in indices[n_train + n_val:]:
            split_map[i] = "test"

    df_sorted['split'] = [split_map[i] for i in range(len(df_sorted))]

    # Save manifest CSV
    df_sorted.to_csv(MANIFEST_PATH, index=False)
    print(f"Saved dataset manifest to {MANIFEST_PATH}")

    # Save class mapping config
    with open(MAPPING_PATH, 'w') as f:
        json.dump({
            "master_classes": MASTER_CLASSES,
            "d1_subcategories": D1_MAPPING,
            "total_images": len(df_sorted),
            "split_ratio": {"train": 0.70, "val": 0.15, "test": 0.15}
        }, f, indent=2)

    # Print summary statistics
    print("\n" + "="*65)
    print("      UNIFIED DATASET STRATIFIED SPLIT REPORT")
    print("="*65)
    summary = df_sorted.groupby(['master_class', 'split']).size().unstack(fill_value=0)
    summary['Total'] = summary.sum(axis=1)
    print(summary)
    print("="*65)
    print(f"Total Master Categories: {len(MASTER_CLASSES)}")
    print(f"Train samples: {(df_sorted['split'] == 'train').sum()}")
    print(f"Val samples:   {(df_sorted['split'] == 'val').sum()}")
    print(f"Test samples:  {(df_sorted['split'] == 'test').sum()}")
    print("="*65)

if __name__ == '__main__':
    build_dataset_index()
