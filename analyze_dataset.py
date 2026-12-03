
from pathlib import Path
from collections import Counter
import pandas as pd

DATASET_PATH = Path("dataset/raw")
SPLITS = ["train", "valid", "test"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

results = []

for split in SPLITS:
    split_path = DATASET_PATH / split

    for class_folder in sorted(split_path.iterdir()):
        if not class_folder.is_dir():
            continue

        count = sum(
            1 for file in class_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        results.append({
            "Split": split,
            "Species": class_folder.name,
            "Images": count
        })

df = pd.DataFrame(results)

print("\nDATASET CLASS DISTRIBUTION")
print("=" * 55)

for split in SPLITS:
    subset = df[df["Split"] == split]

    print(f"\n{split.upper()}")
    print("Species:", len(subset))
    print("Total images:", subset["Images"].sum())
    print("Minimum images per species:", subset["Images"].min())
    print("Maximum images per species:", subset["Images"].max())
    print("Average images per species:", round(subset["Images"].mean(), 2))

print("\nTRAINING CLASS DISTRIBUTION")
print("=" * 55)

train_df = df[df["Split"] == "train"].sort_values("Images")

print("\n10 species with fewest images:")
print(train_df.head(10).to_string(index=False))

print("\n10 species with most images:")
print(train_df.tail(10).sort_values("Images", ascending=False).to_string(index=False))

df.to_csv("outputs_dataset_distribution.csv", index=False)

print("\nDistribution saved successfully!")
